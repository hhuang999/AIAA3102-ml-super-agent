import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

try:
    from superagent.training import remaining_train_seconds, save_torch, restore_torch
except Exception as e:
    print(f"superagent.training unavailable, using local fallbacks: {e}")

    def remaining_train_seconds():
        return 1800.0

    def restore_torch(model, optimizer, **kwargs):
        return 0, None

    def save_torch(model, optimizer, **kwargs):
        return None


FEATURE_NAMES = [
    "char_len",
    "word_count",
    "avg_word_len",
    "upper_ratio",
    "digit_ratio",
    "exclamation",
    "question",
    "comma",
    "punct_ratio",
    "pos_words",
    "neg_words",
    "clickbait",
    "pronouns",
    "caps_words",
    "has_quote",
    "is_question",
    "starts_number",
]

POS_WORDS = set(
    "good great amazing awesome love loved best win winning happy success successful "
    "fun funny incredible perfect beautiful heartwarming inspiring hope hopeful".split()
)
NEG_WORDS = set(
    "bad terrible awful hate hated worst lose losing sad tragedy tragic death dead "
    "kill killed war crisis problem wrong dangerous scary fear pain suffering".split()
)
CLICKBAIT_WORDS = set(
    "believe shocking amazing incredible unbelievable what this why how best worst "
    "cute adorable heartbreaking hilarious secret truth revealed".split()
)
PRONOUNS = set("he she they you we i it his her their your our my".split())


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_style_feats(texts):
    feats = []
    for text in texts:
        s = str(text)
        lower = s.lower()
        words = re.findall(r"[a-z0-9']+", lower)
        orig_words = re.findall(r"[A-Za-z0-9']+", s)
        wc = len(words)
        chars = len(s)
        avg_wl = sum(len(w) for w in words) / max(wc, 1)
        upper = sum(1 for c in s if c.isupper()) / max(chars, 1)
        digits = sum(1 for c in s if c.isdigit()) / max(chars, 1)
        excl = s.count("!") / 3.0
        quest = s.count("?") / 3.0
        commas = s.count(",") / 5.0
        punct = sum(1 for c in s if c in ".,;:!?-—–") / max(chars, 1)
        pos = sum(1 for w in words if w in POS_WORDS) / 3.0
        neg = sum(1 for w in words if w in NEG_WORDS) / 3.0
        click = sum(1 for w in words if w in CLICKBAIT_WORDS) / 3.0
        pron = sum(1 for w in words if w in PRONOUNS) / 5.0
        caps = sum(1 for w in orig_words if len(w) > 1 and w.isupper()) / 3.0
        has_quote = 1.0 if ('"' in s or "'" in s or "“" in s or "”" in s) else 0.0
        is_q = 1.0 if s.strip().endswith("?") else 0.0
        starts_num = 1.0 if s.strip() and s.strip()[0].isdigit() else 0.0
        feats.append(
            [
                chars / 100.0,
                wc / 20.0,
                avg_wl / 10.0,
                upper,
                digits * 10.0,
                excl,
                quest,
                commas,
                punct * 10.0,
                pos,
                neg,
                click,
                pron,
                caps,
                has_quote,
                is_q,
                starts_num,
            ]
        )
    return np.asarray(feats, dtype=np.float32)


class SkewBilinearHead(nn.Module):
    """Low-rank skew-symmetric bilinear interaction on pooled pair embeddings.

    score(a, b) = a^T (U V^T - V U^T) b = (U^T a).(V^T b) - (V^T a).(U^T b)

    Exactly antisymmetric: score(b, a) = -score(a, b).  V is zero-initialised so
    training starts exactly from the underlying additive model while gradients
    wrt V stay non-zero (U is random-normal).
    """

    def __init__(self, dim, rank=8):
        super().__init__()
        self.rank = int(rank)
        self.U = nn.Linear(dim, self.rank, bias=False)
        self.V = nn.Linear(dim, self.rank, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)
        nn.init.zeros_(self.V.weight)
        self.scale = 1.0 / math.sqrt(max(self.rank, 1))

    def forward(self, a, b):
        ua = self.U(a)
        va = self.V(a)
        ub = self.U(b)
        vb = self.V(b)
        h = (ua * vb).sum(dim=-1) - (va * ub).sum(dim=-1)
        return h * self.scale


class HeadlineScorer(nn.Module):
    def __init__(
        self,
        config,
        num_style_features,
        dropout=0.2,
        backbone=None,
        msd_k=4,
        bilinear_rank=8,
    ):
        super().__init__()
        self.config = config
        self.msd_k = int(msd_k)
        if backbone is None:
            self.backbone = AutoModel.from_config(config)
        else:
            self.backbone = backbone.float()

        hidden = config.hidden_size
        self.quality = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.style = nn.Sequential(
            nn.Linear(num_style_features, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Odd residual on pooled difference; last layer zero-init starts from pure additive model.
        self.residual = nn.Sequential(
            nn.Linear(hidden * 2, hidden, bias=False),
            nn.Tanh(),
            nn.Linear(hidden, 1, bias=False),
        )
        nn.init.zeros_(self.residual[-1].weight)

        # Pairwise skew-symmetric bilinear interaction (zero-init start).
        self.bilinear = SkewBilinearHead(hidden * 2, rank=bilinear_rank)

    def encode(self, input_ids, attention_mask, style_feats):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        last = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(last.dtype)
        mean = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        first = last[:, 0, :]
        pool = torch.cat([mean, first], dim=-1)
        if self.training and self.msd_k > 1:
            q = torch.stack(
                [self.quality(pool).squeeze(-1) for _ in range(self.msd_k)], dim=0
            ).mean(dim=0)
            st = torch.stack(
                [self.style(style_feats).squeeze(-1) for _ in range(self.msd_k)], dim=0
            ).mean(dim=0)
        else:
            q = self.quality(pool).squeeze(-1)
            st = self.style(style_feats).squeeze(-1)
        return q + st, pool

    def residual_score(self, p_a, p_b):
        # Exactly antisymmetric: res(B,A) = -res(A,B)
        f_ab = self.residual(p_a - p_b).squeeze(-1)
        f_ba = self.residual(p_b - p_a).squeeze(-1)
        return 0.5 * (f_ab - f_ba)

    def bilinear_score(self, p_a, p_b):
        return self.bilinear(p_a, p_b)

    def forward(self, ids_a, mask_a, style_a, ids_b, mask_b, style_b):
        bsz = ids_a.size(0)
        ids = torch.cat([ids_a, ids_b], dim=0)
        masks = torch.cat([mask_a, mask_b], dim=0)
        style = torch.cat([style_a, style_b], dim=0)
        scores, pools = self.encode(ids, masks, style)
        s_a, s_b = scores[:bsz], scores[bsz:]
        p_a, p_b = pools[:bsz], pools[bsz:]
        res = self.residual_score(p_a, p_b)
        bil = self.bilinear_score(p_a, p_b)
        return (s_a - s_b) + res + bil


class CrossEncoderScorer(nn.Module):
    def __init__(self, config, num_style_features, dropout=0.2, backbone=None):
        super().__init__()
        self.config = config
        if backbone is None:
            self.backbone = AutoModel.from_config(config)
        else:
            self.backbone = backbone.float()

        hidden = config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode_pair(self, ids, mask):
        out = self.backbone(
            input_ids=ids,
            attention_mask=mask,
            return_dict=True,
        )
        last = out.last_hidden_state
        m = mask.unsqueeze(-1).to(last.dtype)
        mean = (last * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        first = last[:, 0, :]
        pool = torch.cat([first, mean], dim=-1)
        return self.head(pool).squeeze(-1), pool

    def forward(self, ids_ab, mask_ab, ids_ba, mask_ba):
        z_ab, _ = self.encode_pair(ids_ab, mask_ab)
        z_ba, _ = self.encode_pair(ids_ba, mask_ba)
        return 0.5 * (z_ab - z_ba)


def prepare_cross_pairs(df, tokenizer, max_len):
    texts_a = df["headline_A"].astype(str).tolist()
    texts_b = df["headline_B"].astype(str).tolist()
    enc_ab = tokenizer(
        texts_a,
        texts_b,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc_ba = tokenizer(
        texts_b,
        texts_a,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    labels = None
    if "label_pairwise" in df.columns:
        labels = torch.tensor(df["label_pairwise"].astype(int).values, dtype=torch.float32)
    return enc_ab["input_ids"], enc_ab["attention_mask"], enc_ba["input_ids"], enc_ba["attention_mask"], labels


class CrossPairDataset(Dataset):
    def __init__(self, ids_ab, mask_ab, ids_ba, mask_ba, labels):
        self.ids_ab = ids_ab
        self.mask_ab = mask_ab
        self.ids_ba = ids_ba
        self.mask_ba = mask_ba
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (
            self.ids_ab[i],
            self.mask_ab[i],
            self.ids_ba[i],
            self.mask_ba[i],
            self.labels[i],
        )


class PairDataset(Dataset):
    def __init__(self, ids, masks, style, a_idx, b_idx, labels):
        self.ids = ids
        self.masks = masks
        self.style = style
        self.a_idx = a_idx
        self.b_idx = b_idx
        self.labels = labels

    def __len__(self):
        return len(self.a_idx)

    def __getitem__(self, i):
        ai = self.a_idx[i]
        bi = self.b_idx[i]
        return (
            self.ids[ai],
            self.masks[ai],
            self.style[ai],
            self.ids[bi],
            self.masks[bi],
            self.style[bi],
            self.labels[i],
        )


def prepare_pairs(df, tokenizer, max_len):
    texts_a = df["headline_A"].astype(str).tolist()
    texts_b = df["headline_B"].astype(str).tolist()
    unique_texts = list(dict.fromkeys(texts_a + texts_b))
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}

    enc = tokenizer(
        unique_texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    ids = enc["input_ids"]
    masks = enc["attention_mask"]
    style = torch.tensor(compute_style_feats(unique_texts), dtype=torch.float32)

    a_idx = torch.tensor([text_to_idx[t] for t in texts_a], dtype=torch.long)
    b_idx = torch.tensor([text_to_idx[t] for t in texts_b], dtype=torch.long)
    labels = None
    if "label_pairwise" in df.columns:
        labels = torch.tensor(df["label_pairwise"].astype(int).values, dtype=torch.float32)
    return ids, masks, style, a_idx, b_idx, labels


def build_optimizer(
    model,
    encoder_lr=1.5e-5,
    head_lr=1e-4,
    weight_decay=0.05,
    layer_decay=0.9,
    freeze_layers=2,
):
    backbone = model.backbone
    num_layers = backbone.config.num_hidden_layers
    freeze_layers = min(freeze_layers, max(0, num_layers - 1))

    emb_ids = set()
    if hasattr(backbone, "embeddings"):
        for p in backbone.embeddings.parameters():
            p.requires_grad = False
            emb_ids.add(id(p))

    layer_param_ids = set()
    param_groups = []

    def add_group(module, lr, wd):
        decay, no_decay = [], []
        for n, p in module.named_parameters():
            if not p.requires_grad:
                continue
            ln = n.lower()
            if any(k in ln for k in ["bias", "layernorm", "layer_norm", "norm"]):
                no_decay.append(p)
            else:
                decay.append(p)
        if decay:
            param_groups.append({"params": decay, "lr": lr, "weight_decay": wd})
        if no_decay:
            param_groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})

    layers = backbone.encoder.layer
    for i, layer in enumerate(layers):
        for p in layer.parameters():
            layer_param_ids.add(id(p))
        if i < freeze_layers:
            for p in layer.parameters():
                p.requires_grad = False
        else:
            lr = encoder_lr * (layer_decay ** (num_layers - 1 - i))
            add_group(layer, lr, weight_decay)

    rem_decay, rem_no_decay = [], []
    for n, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in layer_param_ids or id(p) in emb_ids:
            continue
        ln = n.lower()
        if any(k in ln for k in ["bias", "layernorm", "layer_norm", "norm"]):
            rem_no_decay.append(p)
        else:
            rem_decay.append(p)

    if rem_decay:
        param_groups.append(
            {"params": rem_decay, "lr": encoder_lr, "weight_decay": weight_decay}
        )
    if rem_no_decay:
        param_groups.append(
            {"params": rem_no_decay, "lr": encoder_lr, "weight_decay": 0.0}
        )

    head_prefixes = ("quality.", "style.", "residual.", "head.", "bilinear.")
    head_decay, head_no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(head_prefixes):
            ln = n.lower()
            if "bias" in ln or "norm" in ln:
                head_no_decay.append(p)
            else:
                head_decay.append(p)

    if head_decay:
        param_groups.append(
            {"params": head_decay, "lr": head_lr, "weight_decay": 0.01}
        )
    if head_no_decay:
        param_groups.append(
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0}
        )

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def bce_smooth(logits, targets, eps=0.05):
    targets = targets.float() * (1.0 - eps) + 0.5 * eps
    return F.binary_cross_entropy_with_logits(logits, targets)


def score_unique(model, ids, masks, style, device, batch_size=64):
    model.eval()
    all_scores = []
    all_pools = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            b_ids = ids[i : i + batch_size].to(device)
            b_masks = masks[i : i + batch_size].to(device)
            b_style = style[i : i + batch_size].to(device)
            s, p = model.encode(b_ids, b_masks, b_style)
            all_scores.append(s)
            all_pools.append(p)
    return torch.cat(all_scores, dim=0), torch.cat(all_pools, dim=0)


def predict_pairs(model, ids, masks, style, a_idx, b_idx, device, chunk=2048):
    scores, pools = score_unique(model, ids, masks, style, device)
    logits = []
    with torch.no_grad():
        for i in range(0, len(a_idx), chunk):
            ai = a_idx[i : i + chunk].to(device)
            bi = b_idx[i : i + chunk].to(device)
            p_a = pools[ai]
            p_b = pools[bi]
            res = model.residual_score(p_a, p_b)
            bil = model.bilinear_score(p_a, p_b)
            z = scores[ai] - scores[bi] + res + bil
            logits.append(z)
    logits = torch.cat(logits, dim=0)
    probs = torch.sigmoid(logits)
    return probs.detach().cpu().numpy(), logits.detach().cpu().numpy()


def predict_cross_pairs(model, ids_ab, mask_ab, ids_ba, mask_ba, device, batch_size=32):
    model.eval()
    all_z = []
    with torch.no_grad():
        for i in range(0, len(ids_ab), batch_size):
            a_ids = ids_ab[i : i + batch_size].to(device)
            a_m = mask_ab[i : i + batch_size].to(device)
            b_ids = ids_ba[i : i + batch_size].to(device)
            b_m = mask_ba[i : i + batch_size].to(device)
            z = model(a_ids, a_m, b_ids, b_m)
            all_z.append(z)
    z = torch.cat(all_z, dim=0)
    probs = torch.sigmoid(z)
    return probs.detach().cpu().numpy(), z.detach().cpu().numpy()


def save_state_dict(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)


def save_inference_package(
    models,
    tokenizer,
    configs,
    model_dir,
    max_len,
    cross_max_len=96,
    dropouts=None,
    model_types=None,
    backbones=None,
):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    if model_types is None:
        model_types = ["additive"] * len(models)
    if dropouts is None:
        dropouts = [0.2] * len(models)
    if backbones is None:
        backbones = [""] * len(models)

    weight_files = []
    member_meta = []
    for m, model in enumerate(models):
        mtype = model_types[m]
        wname = f"weights_{m}.pt"
        save_state_dict(model, model_dir / wname)
        weight_files.append(wname)

        cfg_dir = f"backbone_config_{m}"
        configs[m].save_pretrained(model_dir / cfg_dir)
        member_meta.append(
            {
                "file": wname,
                "model_type": mtype,
                "backbone_config_dir": cfg_dir,
                "dropout": float(dropouts[m]),
                "backbone": backbones[m],
            }
        )

    tokenizer.save_pretrained(model_dir)

    model_config = {
        "model_class": "HeadlineScorer",
        "num_style_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "max_len": int(max_len),
        "cross_max_len": int(cross_max_len),
        "dropout": 0.2,
        "pooling": "mean_plus_first",
        "bilinear_rank": 8,
        "label_mapping": {"0": 0, "1": 1},
        "num_members": len(models),
        "members": member_meta,
    }
    with open(model_dir / "model_config.json", "w") as f:
        json.dump(model_config, f)

    inference = {
        "version": 1,
        "weight_files": weight_files,
        "model_config": "model_config.json",
        "bird": "not_used",
        "tokenizer_dir": ".",
    }
    with open(model_dir / "inference.json", "w") as f:
        json.dump(inference, f)


def load_inference_package(model_dir, device):
    model_dir = Path(model_dir)
    with open(model_dir / "inference.json", "r") as f:
        inf = json.load(f)
    with open(model_dir / inf["model_config"], "r") as f:
        mc = json.load(f)

    members_meta = mc.get("members", None)
    model_types = mc.get("model_types", None)
    num_style_features = int(mc["num_style_features"])
    bilinear_rank = int(mc.get("bilinear_rank", 8))
    models = []

    for idx, wname in enumerate(inf["weight_files"]):
        member = {}
        if members_meta is not None and idx < len(members_meta):
            member = members_meta[idx]
            mtype = member.get("model_type", "additive")
        elif model_types is not None and idx < len(model_types):
            mtype = model_types[idx]
        else:
            mtype = "additive"

        cfg_dir = member.get("backbone_config_dir", "backbone_config")
        cfg_path = model_dir / cfg_dir
        if not cfg_path.exists():
            cfg_path = model_dir / "backbone_config"
        config = AutoConfig.from_pretrained(cfg_path)
        dropout = float(member.get("dropout", mc.get("dropout", 0.2)))

        if mtype == "cross":
            model = CrossEncoderScorer(
                config,
                num_style_features,
                dropout=dropout,
                backbone=None,
            )
        else:
            model = HeadlineScorer(
                config,
                num_style_features,
                dropout=dropout,
                backbone=None,
                bilinear_rank=bilinear_rank,
            )
        state = torch.load(model_dir / wname, map_location="cpu")
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models.append(model)

    tokenizer = AutoTokenizer.from_pretrained(model_dir / inf.get("tokenizer_dir", "."))
    return models, tokenizer, mc


def write_outputs(df, probs, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = (probs >= 0.5).astype(int)

    if name == "test":
        pred_path = out_dir / "predictions.csv"
        prob_path = out_dir / "test_probabilities.csv"
    else:
        pred_path = out_dir / "val_predictions.csv"
        prob_path = out_dir / "val_probabilities.csv"

    pd.DataFrame(
        {"id": df["id"].values, "label_pairwise": preds}
    ).to_csv(pred_path, index=False)

    pd.DataFrame(
        {"id": df["id"].values, "0": 1.0 - probs, "1": probs}
    ).to_csv(prob_path, index=False)


def _ensemble_probs(models, model_types, val_pack, test_pack, device):
    """Mean of per-member sigmoid probabilities (robust to logit-scale mismatch)."""
    val_prob_sum = None
    test_prob_sum = None
    n = 0
    for model, mtype in zip(models, model_types):
        if mtype == "cross":
            vprob, _ = predict_cross_pairs(model, *val_pack, device)
            tprob, _ = predict_cross_pairs(model, *test_pack, device)
        else:
            vprob, _ = predict_pairs(model, *val_pack, device)
            tprob, _ = predict_pairs(model, *test_pack, device)
        if val_prob_sum is None:
            val_prob_sum = vprob.copy()
            test_prob_sum = tprob.copy()
        else:
            val_prob_sum = val_prob_sum + vprob
            test_prob_sum = test_prob_sum + tprob
        n += 1
    val_probs = val_prob_sum / max(n, 1)
    test_probs = test_prob_sum / max(n, 1)
    return val_probs, test_probs


def run_predict_only(model_dir, data_dir, output_dir, smoke=False):
    set_seed(42)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_val = pd.read_csv(data_dir / "val.csv")
    df_test = pd.read_csv(data_dir / "test.csv")

    if smoke:
        df_val = df_val.head(200).reset_index(drop=True)
        df_test = df_test.head(200).reset_index(drop=True)

    models, tokenizer, mc = load_inference_package(Path(model_dir), device)
    max_len = int(mc["max_len"])
    cross_max_len = int(mc.get("cross_max_len", 96))

    members_meta = mc.get("members", None)
    model_types = []
    for idx in range(len(models)):
        if members_meta is not None and idx < len(members_meta):
            model_types.append(members_meta[idx].get("model_type", "additive"))
        else:
            model_types.append("additive")

    val_ids, val_masks, val_style, val_a, val_b, val_y = prepare_pairs(
        df_val, tokenizer, max_len
    )
    test_ids, test_masks, test_style, test_a, test_b, _ = prepare_pairs(
        df_test, tokenizer, max_len
    )
    cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba, _ = prepare_cross_pairs(
        df_val, tokenizer, cross_max_len
    )
    ct_ids_ab, ct_m_ab, ct_ids_ba, ct_m_ba, _ = prepare_cross_pairs(
        df_test, tokenizer, cross_max_len
    )

    val_pack = (val_ids, val_masks, val_style, val_a, val_b)
    test_pack = (test_ids, test_masks, test_style, test_a, test_b)
    cv_val_pack = (cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba)
    ct_val_pack = (ct_ids_ab, ct_m_ab, ct_ids_ba, ct_m_ba)

    val_prob_sum = None
    test_prob_sum = None
    n = 0
    for model, mtype in zip(models, model_types):
        if mtype == "cross":
            vprob, _ = predict_cross_pairs(model, *cv_val_pack, device)
            tprob, _ = predict_cross_pairs(model, *ct_val_pack, device)
        else:
            vprob, _ = predict_pairs(model, *val_pack, device)
            tprob, _ = predict_pairs(model, *test_pack, device)
        if val_prob_sum is None:
            val_prob_sum = vprob.copy()
            test_prob_sum = tprob.copy()
        else:
            val_prob_sum = val_prob_sum + vprob
            test_prob_sum = test_prob_sum + tprob
        n += 1
    val_probs = val_prob_sum / max(n, 1)
    test_probs = test_prob_sum / max(n, 1)

    write_outputs(df_val, val_probs, output_dir, "val")
    write_outputs(df_test, test_probs, output_dir, "test")

    pd.DataFrame(
        {
            "id": df_val["id"].values,
            "label_pairwise": df_val["label_pairwise"].astype(int).values,
        }
    ).to_csv(output_dir / "val_labels.csv", index=False)

    val_acc = float(
        (
            (val_probs >= 0.5).astype(int)
            == df_val["label_pairwise"].astype(int).values
        ).mean()
    )

    print("Validation split: dedicated ./data/val.csv (fixed, no re-split)")
    print("Metric: accuracy")
    print(f"VALIDATION_SCORE: {val_acc:.6f}")


def train_and_predict(data_dir, output_dir, smoke=False):
    set_seed(42)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    out_model = output_dir / "model"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_model.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_train = pd.read_csv(data_dir / "train.csv")
    df_val = pd.read_csv(data_dir / "val.csv")
    df_test = pd.read_csv(data_dir / "test.csv")

    if smoke:
        parts = []
        for _, g in df_train.groupby("label_pairwise"):
            parts.append(g.head(100))
        df_train = pd.concat(parts).head(200).reset_index(drop=True)
        df_val = df_val.head(200).reset_index(drop=True)
        df_test = df_test.head(200).reset_index(drop=True)

    base_model_name = "microsoft/deberta-v3-base"
    max_len = 32 if smoke else 64
    cross_max_len = 48 if smoke else 96
    batch_size = 8 if smoke else 16
    cross_batch_size = 4 if smoke else 8

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    if smoke:
        member_plan = [
            {
                "model_type": "additive",
                "seed": 42,
                "dropout": 0.20,
                "backbone": base_model_name,
                "epochs": 1,
                "encoder_lr": 1.5e-5,
                "batch_size": batch_size,
                "grad_accum": 1,
            },
            {
                "model_type": "cross",
                "seed": 142,
                "dropout": 0.20,
                "backbone": base_model_name,
                "epochs": 1,
                "encoder_lr": 1.5e-5,
                "batch_size": cross_batch_size,
                "grad_accum": 1,
            },
        ]
    else:
        # All members use the cached deberta-v3-base (the large checkpoint is not
        # available offline).  Diversity comes from architecture + seed + dropout.
        member_plan = [
            {
                "model_type": "additive",
                "seed": 42,
                "dropout": 0.20,
                "backbone": base_model_name,
                "epochs": 4,
                "encoder_lr": 1.5e-5,
                "batch_size": batch_size,
                "grad_accum": 1,
            },
            {
                "model_type": "additive",
                "seed": 43,
                "dropout": 0.25,
                "backbone": base_model_name,
                "epochs": 4,
                "encoder_lr": 1.5e-5,
                "batch_size": batch_size,
                "grad_accum": 1,
            },
            {
                "model_type": "cross",
                "seed": 142,
                "dropout": 0.20,
                "backbone": base_model_name,
                "epochs": 4,
                "encoder_lr": 1.5e-5,
                "batch_size": cross_batch_size,
                "grad_accum": 1,
            },
            {
                "model_type": "cross",
                "seed": 143,
                "dropout": 0.25,
                "backbone": base_model_name,
                "epochs": 4,
                "encoder_lr": 1.5e-5,
                "batch_size": cross_batch_size,
                "grad_accum": 1,
            },
            {
                "model_type": "additive",
                "seed": 44,
                "dropout": 0.20,
                "backbone": base_model_name,
                "epochs": 4,
                "encoder_lr": 1.2e-5,
                "batch_size": batch_size,
                "grad_accum": 1,
            },
        ]

    val_ids, val_masks, val_style, val_a, val_b, val_y = prepare_pairs(
        df_val, tokenizer, max_len
    )
    test_ids, test_masks, test_style, test_a, test_b, _ = prepare_pairs(
        df_test, tokenizer, max_len
    )
    cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba, _ = prepare_cross_pairs(
        df_val, tokenizer, cross_max_len
    )
    ct_ids_ab, ct_m_ab, ct_ids_ba, ct_m_ba, _ = prepare_cross_pairs(
        df_test, tokenizer, cross_max_len
    )

    val_labels = df_val["label_pairwise"].astype(int).values

    member_models = []
    member_configs = []
    member_types_list = []
    member_dropouts = []
    member_backbones = []

    patience = 1

    for m, member in enumerate(member_plan):
        rem_before = remaining_train_seconds()
        if rem_before < 420.0 and m > 0:
            print(f"[member {m}] skipping: time budget low ({rem_before:.0f}s)")
            break

        mtype = member["model_type"]
        member_seed = int(member["seed"])
        dropout = float(member["dropout"])
        member_epochs = int(member["epochs"])
        member_encoder_lr = float(member["encoder_lr"])
        cur_batch_size = int(member["batch_size"])
        grad_accum = max(1, int(member.get("grad_accum", 1)))

        planned_backbone = member["backbone"]
        used_backbone = planned_backbone

        set_seed(member_seed)
        print(
            f"[member {m}] type={mtype} seed={member_seed} backbone={used_backbone} "
            f"dropout={dropout} epochs={member_epochs} train_rows={len(df_train)}"
        )

        try:
            member_config = AutoConfig.from_pretrained(used_backbone)
        except Exception as e:
            if used_backbone != base_model_name:
                print(
                    f"[member {m}] WARNING: failed to load backbone {used_backbone} "
                    f"({e}); falling back to {base_model_name}"
                )
                used_backbone = base_model_name
                member_config = AutoConfig.from_pretrained(used_backbone)
            else:
                raise

        member_config.hidden_dropout_prob = 0.15
        member_config.attention_probs_dropout_prob = 0.1

        if mtype == "cross":
            train_ids_ab, train_m_ab, train_ids_ba, train_m_ba, train_y = prepare_cross_pairs(
                df_train, tokenizer, cross_max_len
            )
            train_ds = CrossPairDataset(
                train_ids_ab, train_m_ab, train_ids_ba, train_m_ba, train_y
            )
        else:
            train_ids, train_masks, train_style, train_a, train_b, train_y = prepare_pairs(
                df_train, tokenizer, max_len
            )
            train_ds = PairDataset(
                train_ids, train_masks, train_style, train_a, train_b, train_y
            )

        steps_per_epoch = max(1, math.ceil(len(train_ds) / cur_batch_size))
        opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / grad_accum))
        total_steps = opt_steps_per_epoch * member_epochs
        warmup_steps = max(1, int(0.06 * total_steps))

        def init_model_opt_sched():
            backbone = AutoModel.from_pretrained(used_backbone, config=member_config).float()
            if mtype == "cross":
                model = CrossEncoderScorer(
                    member_config, len(FEATURE_NAMES), dropout=dropout, backbone=backbone
                ).to(device)
            else:
                model = HeadlineScorer(
                    member_config, len(FEATURE_NAMES), dropout=dropout,
                    backbone=backbone, bilinear_rank=8,
                ).to(device)
            optimizer = build_optimizer(
                model,
                encoder_lr=member_encoder_lr,
                head_lr=1e-4,
                weight_decay=0.05,
                layer_decay=0.9,
                freeze_layers=2,
            )
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
            return model, optimizer, scheduler

        model, optimizer, scheduler = init_model_opt_sched()

        gen = torch.Generator()
        gen.manual_seed(member_seed)

        start_epoch = 0
        if m == 0:
            try:
                completed, _ = restore_torch(
                    model, optimizer, scheduler=scheduler, generator=gen
                )
                start_epoch = int(completed)
            except Exception as e:
                print(f"[member {m}] restore_torch failed, reinitializing: {e}")
                try:
                    del model, optimizer, scheduler
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                model, optimizer, scheduler = init_model_opt_sched()
                start_epoch = 0

        train_loader = DataLoader(
            train_ds,
            batch_size=cur_batch_size,
            shuffle=True,
            generator=gen,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        best_val_acc = -1.0
        best_state = None
        epochs_since_improve = 0

        for epoch in range(start_epoch + 1, member_epochs + 1):
            rem = remaining_train_seconds()
            if rem < 300.0 and (m > 0 or epoch > start_epoch + 1):
                print("Stopping early due to remaining time budget")
                break

            epoch_start = time.time()
            model.train()
            total_loss = 0.0
            total_examples = 0
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch in enumerate(train_loader):
                batch = [t.to(device, non_blocking=True) for t in batch]

                if mtype == "cross":
                    ids_ab, m_ab, ids_ba, m_ba, y = batch
                    logits = model(ids_ab, m_ab, ids_ba, m_ba)
                else:
                    ids_a, mask_a, style_a, ids_b, mask_b, style_b, y = batch
                    logits = model(ids_a, mask_a, style_a, ids_b, mask_b, style_b)
                loss_raw = bce_smooth(logits, y, eps=0.05)

                if not torch.isfinite(loss_raw):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                (loss_raw / grad_accum).backward()

                if (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                total_loss += float(loss_raw.item()) * y.size(0)
                total_examples += y.size(0)

            avg_loss = total_loss / max(total_examples, 1)
            epoch_time = time.time() - epoch_start

            if mtype == "cross":
                val_probs, _ = predict_cross_pairs(
                    model, cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba, device
                )
            else:
                val_probs, _ = predict_pairs(
                    model, val_ids, val_masks, val_style, val_a, val_b, device
                )
            val_pred = (val_probs >= 0.5).astype(int)
            val_acc = float((val_pred == val_labels).mean())
            print(f"[member {m}] Epoch {epoch}: loss {avg_loss:.4f} val_acc {val_acc:.4f}")

            if val_acc > best_val_acc + 1e-6:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1

            should_stop = epochs_since_improve > patience

            if m == 0:
                rem_after = remaining_train_seconds()
                next_seconds = max(0.001, rem_after - 60.0)
                delivery_seconds = max(0.001, epoch_time)
                try:
                    save_torch(
                        model,
                        optimizer,
                        epoch=epoch,
                        next_seconds=next_seconds,
                        delivery_seconds=delivery_seconds,
                        scheduler=scheduler,
                        generator=gen,
                        can_continue=(
                            rem_after > 120.0
                            and epoch < member_epochs
                            and not should_stop
                        ),
                    )
                except Exception as e:
                    print(f"save_torch failed: {e}")

            if should_stop:
                print(f"[member {m}] early stop at epoch {epoch} (best {best_val_acc:.4f})")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        model.to("cpu")
        member_models.append(model)
        member_configs.append(member_config)
        member_types_list.append(mtype)
        member_dropouts.append(dropout)
        member_backbones.append(used_backbone)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not member_models:
        raise RuntimeError("No ensemble members were trained")

    save_inference_package(
        member_models,
        tokenizer,
        member_configs,
        out_model,
        max_len=max_len,
        cross_max_len=cross_max_len,
        dropouts=member_dropouts,
        model_types=member_types_list,
        backbones=member_backbones,
    )

    del member_models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    models, tokenizer, mc = load_inference_package(out_model, device)
    max_len = int(mc["max_len"])
    cross_max_len = int(mc.get("cross_max_len", 96))

    members_meta = mc.get("members", None)
    model_types_loaded = []
    for idx in range(len(models)):
        if members_meta is not None and idx < len(members_meta):
            model_types_loaded.append(members_meta[idx].get("model_type", "additive"))
        else:
            model_types_loaded.append("additive")

    val_ids, val_masks, val_style, val_a, val_b, val_y = prepare_pairs(
        df_val, tokenizer, max_len
    )
    test_ids, test_masks, test_style, test_a, test_b, _ = prepare_pairs(
        df_test, tokenizer, max_len
    )
    cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba, _ = prepare_cross_pairs(
        df_val, tokenizer, cross_max_len
    )
    ct_ids_ab, ct_m_ab, ct_ids_ba, ct_m_ba, _ = prepare_cross_pairs(
        df_test, tokenizer, cross_max_len
    )

    val_prob_sum = None
    test_prob_sum = None
    n = 0
    for model, mtype in zip(models, model_types_loaded):
        if mtype == "cross":
            vprob, _ = predict_cross_pairs(model, cv_ids_ab, cv_m_ab, cv_ids_ba, cv_m_ba, device)
            tprob, _ = predict_cross_pairs(model, ct_ids_ab, ct_m_ab, ct_ids_ba, ct_m_ba, device)
        else:
            vprob, _ = predict_pairs(model, val_ids, val_masks, val_style, val_a, val_b, device)
            tprob, _ = predict_pairs(model, test_ids, test_masks, test_style, test_a, test_b, device)
        if val_prob_sum is None:
            val_prob_sum = vprob.copy()
            test_prob_sum = tprob.copy()
        else:
            val_prob_sum = val_prob_sum + vprob
            test_prob_sum = test_prob_sum + tprob
        n += 1
    val_probs = val_prob_sum / max(n, 1)
    test_probs = test_prob_sum / max(n, 1)

    write_outputs(df_val, val_probs, output_dir, "val")
    write_outputs(df_test, test_probs, output_dir, "test")

    pd.DataFrame(
        {
            "id": df_val["id"].values,
            "label_pairwise": df_val["label_pairwise"].astype(int).values,
        }
    ).to_csv(output_dir / "val_labels.csv", index=False)

    val_acc = float(
        (
            (val_probs >= 0.5).astype(int)
            == df_val["label_pairwise"].astype(int).values
        ).mean()
    )

    print("Validation split: dedicated ./data/val.csv (fixed, no re-split)")
    print("Metric: accuracy")
    print(f"VALIDATION_SCORE: {val_acc:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./out")
    args = parser.parse_args()

    smoke = os.environ.get("SUPERAGENT_SMOKE") == "1"

    if args.predict_only:
        if args.model_dir is None:
            raise ValueError("--model-dir is required in --predict-only mode")
        run_predict_only(
            Path(args.model_dir),
            Path(args.data_dir),
            Path(args.output_dir),
            smoke=smoke,
        )
    else:
        train_and_predict(
            Path(args.data_dir),
            Path(args.output_dir),
            smoke=smoke,
        )


if __name__ == "__main__":
    main()
