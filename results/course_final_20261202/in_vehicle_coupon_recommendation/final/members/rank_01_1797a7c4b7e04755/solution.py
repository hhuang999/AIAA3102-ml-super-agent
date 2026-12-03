import argparse
import copy
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:  # pragma: no cover
    lgb = None
    _HAS_LGB = False

try:
    from superagent.training import remaining_train_seconds
except Exception:  # pragma: no cover - helper always present in the runner
    def remaining_train_seconds():
        return float("inf")


SEED = 42
DATA_DIR = Path("./data")
WORK_DIR = Path("./work/prepared")
MODEL_DIR = Path("./out/model")

# ============================================================================
# 1. DATA PREPARATION
# ============================================================================
FREQ_MAP = {"never": 0.0, "less1": 1.0, "1-3": 2.0, "4-8": 3.0, "gt8": 4.0}
TIME_HOUR = {"7am": 7.0, "10am": 10.0, "2pm": 14.0, "6pm": 18.0, "10pm": 22.0}
EXP_HOURS = {"2h": 2.0, "1d": 24.0, "2d": 48.0}
AGE_NUM = {"below21": 18.0, "21": 21.0, "26": 26.0, "31": 31.0,
           "36": 36.0, "41": 41.0, "46": 46.0, "50plus": 52.0}
EDU_NUM = {
    "some high school": 0.0,
    "high school graduate": 1.0,
    "some college - no degree": 2.0,
    "associates degree": 3.0,
    "bachelors degree": 4.0,
    "graduate degree (masters, doctorate)": 5.0,
}
VENUE_COLS = {
    "bar": "Bar",
    "coffee": "CoffeeHouse",
    "carry": "CarryAway",
    "rest_lt20": "RestaurantLessThan20",
    "rest_20_50": "Restaurant20To50",
}
COUPON_CODE = {"bar": 0.0, "coffee": 1.0, "carry": 2.0, "rest_lt20": 3.0, "rest_20_50": 4.0}

CANON = {
    "id": "id", "label": "label", "y": "label",
    "temperature": "temperature", "time": "time", "coupon": "coupon",
    "expiration": "expiration", "gender": "gender", "age": "age",
    "maritalstatus": "maritalStatus", "has_children": "has_children",
    "education": "education", "occupation": "occupation", "income": "income",
    "bar": "Bar", "coffeehouse": "CoffeeHouse", "carryaway": "CarryAway",
    "restaurantlessthan20": "RestaurantLessThan20",
    "restaurant20to50": "Restaurant20To50",
    "tocoupon_geq5min": "toCoupon_GEQ5min",
    "tocoupon_geq15min": "toCoupon_GEQ15min",
    "tocoupon_geq25min": "toCoupon_GEQ25min",
    "direction_same": "direction_same", "direction_opp": "direction_opp",
}
REQUIRED = ["temperature", "time", "coupon", "expiration", "gender", "age",
            "maritalStatus", "has_children", "education", "occupation", "income",
            "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20",
            "Restaurant20To50", "toCoupon_GEQ5min", "toCoupon_GEQ15min",
            "toCoupon_GEQ25min", "direction_same", "direction_opp"]


def _norm(x):
    if x is None:
        return ""
    s = str(x).strip().lower().replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def _freq_value(v):
    k = _norm(v).replace("~", "-").replace(" ", "")
    return FREQ_MAP.get(k, np.nan)


def _coupon_key(v):
    s = _norm(v)
    if "bar" in s:
        return "bar"
    if "coffee" in s:
        return "coffee"
    if "carry" in s or "take" in s:
        return "carry"
    if "20-50" in s or "20 to 50" in s or "20_50" in s:
        return "rest_20_50"
    if "<20" in s or "less than 20" in s or "20)" in s:
        return "rest_lt20"
    return "rest_lt20"


def _income_num(v):
    s = _norm(v).replace(",", "")
    nums = [float(x) for x in re.findall(r"\d+", s)]
    if not nums:
        return np.nan
    if "less than" in s or "under" in s:
        return nums[0] * 0.5
    if "more" in s or "+" in s:
        return nums[0] * 1.1
    if len(nums) >= 2:
        return 0.5 * (nums[0] + nums[1])
    return nums[0]


def _education_num(v):
    s = _norm(v)
    if s in EDU_NUM:
        return EDU_NUM[s]
    for k, val in EDU_NUM.items():
        if s.startswith(k[:12]):
            return val
    return np.nan


def _binary(sr):
    return pd.to_numeric(sr, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)


def load_split(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={c: CANON.get(c.lower(), c) for c in df.columns})
    return df


def _check_columns(df, name):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def build_features(df, vocab):
    feats = {}

    def col(name):
        return df[name].astype(str).tolist()

    # --- raw context -------------------------------------------------------
    feats["temperature"] = pd.to_numeric(df["temperature"], errors="coerce").to_numpy(np.float32)

    hours = np.array([TIME_HOUR.get(_norm(v), np.nan) for v in col("time")], dtype=np.float32)
    feats["time_hour"] = hours
    feats["time_sin"] = np.sin(2.0 * np.pi * hours / 24.0).astype(np.float32)
    feats["time_cos"] = np.cos(2.0 * np.pi * hours / 24.0).astype(np.float32)
    feats["is_morning"] = (hours <= 10).astype(np.float32)
    feats["is_noon"] = np.isin(hours, [10.0, 14.0]).astype(np.float32)
    feats["is_evening"] = (hours >= 18).astype(np.float32)

    exp = np.array([EXP_HOURS.get(_norm(v), np.nan) for v in col("expiration")], dtype=np.float32)
    feats["expiration_hours"] = exp
    feats["exp_log"] = np.log1p(exp).astype(np.float32)
    feats["exp_short"] = (exp <= 2.0).astype(np.float32)
    feats["urgency"] = (1.0 / np.maximum(exp, 1e-3)).astype(np.float32)

    # --- effort / cost of accepting ---------------------------------------
    geq5 = _binary(df["toCoupon_GEQ5min"])
    geq15 = _binary(df["toCoupon_GEQ15min"])
    geq25 = _binary(df["toCoupon_GEQ25min"])
    d_same = _binary(df["direction_same"])
    d_opp = _binary(df["direction_opp"])

    feats["toCoupon_GEQ5min"] = geq5
    feats["toCoupon_GEQ15min"] = geq15
    feats["toCoupon_GEQ25min"] = geq25
    feats["direction_same"] = d_same
    feats["direction_opp"] = d_opp

    dist = 5.0 + 10.0 * geq15 + 10.0 * geq25
    feats["distance_proxy"] = dist.astype(np.float32)
    effort = dist * (1.0 + 0.5 * d_opp)
    feats["effort"] = effort.astype(np.float32)
    feats["cost_per_hour"] = (effort / np.maximum(exp, 1e-3)).astype(np.float32)
    feats["opp_far"] = (d_opp * geq25).astype(np.float32)

    # --- habitual venue usage ---------------------------------------------
    freq = {}
    for key, cname in VENUE_COLS.items():
        f = np.array([_freq_value(v) for v in col(cname)], dtype=np.float32)
        freq[key] = f
        feats[f"freq_{key}"] = f

    # --- coupon type (explicit one-hots + code) ----------------------------
    ckeys = [_coupon_key(v) for v in col("coupon")]
    for key in VENUE_COLS:
        feats[f"isc_{key}"] = np.array([1.0 if k == key else 0.0 for k in ckeys], dtype=np.float32)
    feats["coupon_code"] = np.array([COUPON_CODE[k] for k in ckeys], dtype=np.float32)

    # --- THE core interaction: coupon <-> own usage of that venue ----------
    total_usage = np.zeros(len(df), dtype=np.float32)
    matched = np.zeros(len(df), dtype=np.float32)
    for key in VENUE_COLS:
        f = np.nan_to_num(freq[key], nan=0.0).astype(np.float32)
        total_usage += f
        matched += f * feats[f"isc_{key}"]
    feats["total_usage"] = total_usage
    feats["matched_usage"] = matched
    feats["unmatched_usage"] = (total_usage - matched).astype(np.float32)
    feats["match_ratio"] = (matched / np.maximum(total_usage, 1.0)).astype(np.float32)
    feats["match_minus_rest"] = (matched - (total_usage - matched) / 4.0).astype(np.float32)

    # --- coupon x time-of-day plausibility ---------------------------------
    feats["bar_evening"] = (feats["isc_bar"] * feats["is_evening"]).astype(np.float32)
    feats["coffee_morning"] = (feats["isc_coffee"] * feats["is_morning"]).astype(np.float32)
    feats["rest_lt20_noon"] = (feats["isc_rest_lt20"] * feats["is_noon"]).astype(np.float32)
    feats["rest_20_50_evening"] = (feats["isc_rest_20_50"] * feats["is_evening"]).astype(np.float32)
    feats["carry_noon"] = (feats["isc_carry"] * feats["is_noon"]).astype(np.float32)

    # --- coupon x effort / urgency -----------------------------------------
    feats["bar_far"] = (feats["isc_bar"] * geq25).astype(np.float32)
    feats["bar_short_exp"] = (feats["isc_bar"] * feats["exp_short"]).astype(np.float32)
    feats["short_exp_far"] = (feats["exp_short"] * geq25).astype(np.float32)
    feats["matched_x_cost"] = (feats["match_ratio"] * feats["cost_per_hour"]).astype(np.float32)

    # --- driver profile -----------------------------------------------------
    age = np.array([AGE_NUM.get(_norm(v), np.nan) for v in col("age")], dtype=np.float32)
    feats["age_num"] = age
    inc = np.array([_income_num(v) for v in col("income")], dtype=np.float32)
    feats["income_num"] = inc
    feats["income_log"] = np.log1p(np.maximum(inc, 0.0)).astype(np.float32)
    feats["education_num"] = np.array([_education_num(v) for v in col("education")], dtype=np.float32)
    feats["has_children"] = _binary(df["has_children"])
    feats["gender_male"] = np.array([1.0 if _norm(v) == "male" else 0.0 for v in col("gender")],
                                    dtype=np.float32)
    feats["age_x_income"] = (age / 50.0) * (inc / 100000.0)

    # --- coupon-conditioned interaction / coverage features ----------------
    has_children_arr = feats["has_children"]
    isc_carry = feats["isc_carry"]
    isc_rest_lt20 = feats["isc_rest_lt20"]
    isc_rest_20_50 = feats["isc_rest_20_50"]
    isc_bar = feats["isc_bar"]
    exp_short_arr = feats["exp_short"]

    # Habitual-use signal: does the driver ever visit the offered venue type?
    feats["never_coupon_venue"] = (matched <= 1e-6).astype(np.float32)
    feats["has_any_venue"] = (total_usage > 1e-6).astype(np.float32)
    n_venues = np.zeros(len(df), dtype=np.float32)
    for key in VENUE_COLS:
        f = np.nan_to_num(freq[key], nan=0.0)
        n_venues += (f > 1e-6).astype(np.float32)
    feats["n_venues_used"] = n_venues

    # Family logistics: children matter most for takeaway / cheap family meals.
    feats["children_x_family_coupon"] = (has_children_arr * (isc_carry + isc_rest_lt20)).astype(np.float32)
    # Price sensitivity: income gates restaurant acceptance.
    feats["income_x_restaurant"] = (inc * (isc_rest_lt20 + isc_rest_20_50)).astype(np.float32)
    # Lifestyle segment: age gates bar acceptance.
    feats["age_x_bar"] = (age * isc_bar).astype(np.float32)
    # Effort trade-off: same-direction + near-only coupon.
    near_only = ((geq5 > 0.5) & (geq15 < 0.5)).astype(np.float32)
    feats["same_dir_x_near"] = (d_same * near_only).astype(np.float32)
    # Habitual use is only compelling under a short-expiration deadline.
    feats["usage_x_short_exp"] = (matched * exp_short_arr).astype(np.float32)

    # --- learned vocabularies (fitted on train only) ------------------------
    occ_vocab = vocab.get("occupation", {})
    mar_vocab = vocab.get("marital", {})
    feats["occupation_code"] = np.array([float(occ_vocab.get(_norm(v), 0)) for v in col("occupation")],
                                        dtype=np.float32)
    feats["marital_code"] = np.array([float(mar_vocab.get(_norm(v), 0)) for v in col("maritalStatus")],
                                     dtype=np.float32)

    return pd.DataFrame(feats, index=np.arange(len(df)))


def fit_preprocessing(train_df):
    occ_counter = Counter(_norm(v) for v in train_df["occupation"].astype(str))
    common_occ = [k for k, c in occ_counter.most_common() if c >= 20]
    occ_vocab = {k: i + 1 for i, k in enumerate(common_occ)}  # 0 = rare / unseen

    maritals = sorted({_norm(v) for v in train_df["maritalStatus"].astype(str)})
    mar_vocab = {k: i + 1 for i, k in enumerate(maritals)}

    vocab = {"occupation": occ_vocab, "marital": mar_vocab}

    raw = build_features(train_df, vocab)
    medians = {c: float(v) for c, v in raw.median(numeric_only=True).items() if np.isfinite(v)}
    vocab = {**vocab, "medians": medians}

    filled = raw.fillna(pd.Series(medians)).fillna(0.0)
    keep = [c for c in filled.columns if float(filled[c].std(ddof=0)) > 1e-9]
    filled = filled[keep]

    mean = filled.mean().to_dict()
    std = {c: (float(filled[c].std(ddof=0)) if filled[c].std(ddof=0) > 1e-9 else 1.0)
           for c in keep}

    cat_features = [c for c in ["occupation_code", "marital_code", "coupon_code"] if c in keep]

    spec = {
        "version": 1,
        "vocab": vocab,
        "medians": medians,
        "feature_names": keep,
        "cat_features": cat_features,
        "scaler_mean": [float(mean[c]) for c in keep],
        "scaler_std": [float(std[c]) for c in keep],
        "coupon_code_map": COUPON_CODE,
        "freq_map": FREQ_MAP,
        "time_hour_map": TIME_HOUR,
        "expiration_hours_map": EXP_HOURS,
        "age_map": AGE_NUM,
        "education_map": EDU_NUM,
    }
    spec["gbdt_cat_levels"] = {
        c: sorted(train_df[c].astype(str).unique().tolist())
        for c in GBDT_CAT_RAW if c in train_df.columns
    }
    return spec


def transform(df, spec):
    """Identical path for train / val / test / predict-only."""
    feats = build_features(df, spec["vocab"])
    feats = feats.fillna(pd.Series(spec["medians"])).fillna(0.0)
    feats = feats[spec["feature_names"]].astype(np.float32)
    X = feats.to_numpy(dtype=np.float32)
    mu = np.asarray(spec["scaler_mean"], dtype=np.float32)
    sd = np.asarray(spec["scaler_std"], dtype=np.float32)
    Xs = np.clip((X - mu) / sd, -5.0, 5.0).astype(np.float32)
    return feats, Xs


# --- GBDT frames --------------------------------------------------------
GBDT_CAT_RAW = ["coupon", "time", "expiration", "age", "education",
                "income", "occupation", "maritalStatus", "gender"]


def build_gbdt_frames(df, num_frame, cat_levels=None):
    """Return a categorical-aware frame combining numeric NODE features
    (already finite) with raw string columns cast to a FIXED category dtype so
    integer category codes match the levels used during training everywhere."""
    g = num_frame.reset_index(drop=True).copy()
    for c in GBDT_CAT_RAW:
        if c in df.columns:
            vals = df[c].astype(str).reset_index(drop=True)
        else:
            vals = pd.Series([""] * len(df), dtype=object)
        if cat_levels and c in cat_levels:
            g[c] = pd.Categorical(vals, categories=cat_levels[c])
        else:
            g[c] = vals.astype("category")
    return g


def prepare_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    smoke = (os.environ.get("SUPERAGENT_SMOKE", "0") == "1")

    train = load_split(data_dir / "train.csv")
    val = load_split(data_dir / "val.csv")
    test = load_split(data_dir / "test.csv")
    _check_columns(train, "train.csv")
    _check_columns(val, "val.csv")
    _check_columns(test, "test.csv")

    if smoke:
        train = train.groupby("label", group_keys=False).head(100).head(200).reset_index(drop=True)
        val = val.head(200).reset_index(drop=True)
        test = test.head(200).reset_index(drop=True)

    y_train = train["label"].astype(int).to_numpy()
    y_val = val["label"].astype(int).to_numpy()

    spec = fit_preprocessing(train)

    df_train, X_train = transform(train, spec)
    df_val, X_val = transform(val, spec)
    df_test, X_test = transform(test, spec)

    trainval = pd.concat([train, val], axis=0, ignore_index=True)
    y_trainval = trainval["label"].astype(int).to_numpy()
    df_trainval, X_trainval = transform(trainval, spec)

    Xg_train = build_gbdt_frames(train, df_train, spec["gbdt_cat_levels"])
    Xg_val = build_gbdt_frames(val, df_val, spec["gbdt_cat_levels"])
    Xg_test = build_gbdt_frames(test, df_test, spec["gbdt_cat_levels"])

    n_splits = 5
    folds = np.zeros(len(train), dtype=np.int32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(train)), y_train)):
        folds[va_idx] = k

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        WORK_DIR / "prepared.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test,
        X_trainval=X_trainval, y_trainval=y_trainval,
        folds=folds,
    )
    (WORK_DIR / "preprocessing.json").write_text(json.dumps(spec, indent=2))
    (MODEL_DIR / "preprocessing.json").write_text(json.dumps(spec, indent=2))

    dataset = {
        "train_df": train, "val_df": val, "test_df": test,
        "trainval_df": trainval,
        "X_train_df": df_train, "X_val_df": df_val, "X_test_df": df_test,
        "X_trainval_df": df_trainval,
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "X_trainval": X_trainval,
        "y_train": y_train, "y_val": y_val, "y_trainval": y_trainval,
        "test_ids": test["id"].to_numpy() if "id" in test.columns else np.arange(len(test)),
        "val_ids": val["id"].to_numpy() if "id" in val.columns else np.arange(len(val)),
        "folds": folds,
        "n_splits": n_splits,
        "feature_names": spec["feature_names"],
        "cat_features": spec["cat_features"],
        "preprocessing": spec,
        "Xg_train": Xg_train, "Xg_val": Xg_val, "Xg_test": Xg_test,
    }

    print(f"[data_prep] train={X_train.shape} val={X_val.shape} test={X_test.shape} "
          f"features={len(spec['feature_names'])} cats={spec['cat_features']}")
    print(f"[data_prep] positive rate train={y_train.mean():.4f} val={y_val.mean():.4f}; "
          f"{n_splits}-fold stratified assignment (seed {SEED}) stored")
    return dataset


# ============================================================================
# 2. MODEL DEFINITION
# ============================================================================
@dataclass
class ModelConfig:
    n_trees: int = 64
    depth: int = 4
    n_layers: int = 2
    dropout: float = 0.10
    lr: float = 2e-3
    weight_decay: float = 1e-4
    reg_weight: float = 1e-3
    label_smoothing: float = 0.0
    feature_temp: float = 1.0


class ObliviousTreeLayer(nn.Module):
    """One layer of soft oblivious trees (soft feature selection + soft thresholds)."""

    def __init__(self, in_dim: int, n_trees: int, depth: int,
                 dropout: float, feature_temp: float = 1.0):
        super().__init__()
        self.in_dim = in_dim
        self.n_trees = n_trees
        self.depth = depth
        self.feature_temp = feature_temp

        self.feature_logits = nn.Parameter(torch.randn(n_trees, depth, in_dim) * 0.1)
        self.thresholds = nn.Parameter(torch.randn(n_trees, depth) * 0.5)
        self.leaf_values = nn.Parameter(torch.randn(n_trees, 2 ** depth) * 0.1)

        self.norm = nn.LayerNorm(n_trees)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, x: torch.Tensor):
        batch_size = x.size(0)

        w = torch.softmax(self.feature_logits / self.feature_temp, dim=-1)
        feature_value = torch.einsum("bf,tdf->btd", x, w)

        entropy = -(w * torch.log(w + 1e-8)).sum(dim=-1).mean()

        gate = torch.sigmoid(
            (feature_value - self.thresholds.unsqueeze(0)) / self.temperature
        )

        probs = torch.ones(batch_size, self.n_trees, 1, device=x.device, dtype=x.dtype)
        for level in range(self.depth):
            p_right = gate[:, :, level].unsqueeze(-1)
            probs = torch.cat([probs * (1.0 - p_right), probs * p_right], dim=-1)

        tree_out = (probs * self.leaf_values.unsqueeze(0)).sum(dim=-1)
        tree_out = self.norm(tree_out)
        tree_out = self.dropout(tree_out)
        return tree_out, entropy


class CouponNODE(nn.Module):
    """Stacked differentiable oblivious trees with a linear skip connection."""

    def __init__(self, n_features: int, config: ModelConfig):
        super().__init__()
        self.config = config

        layers = []
        in_dim = n_features
        for _ in range(config.n_layers):
            layers.append(
                ObliviousTreeLayer(
                    in_dim=in_dim,
                    n_trees=config.n_trees,
                    depth=config.depth,
                    dropout=config.dropout,
                    feature_temp=config.feature_temp,
                )
            )
            in_dim = config.n_trees
        self.layers = nn.ModuleList(layers)

        self.head = nn.Linear(config.n_trees, 1)
        self.linear_skip = nn.Linear(n_features, 1)
        self.dropout = nn.Dropout(config.dropout)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for layer in self.layers:
            nn.init.normal_(layer.leaf_values, std=0.1)

    def forward(self, x: torch.Tensor, return_reg: bool = False):
        reg = 0.0
        h = x
        for layer in self.layers:
            h, entropy = layer(h)
            reg = reg + entropy
        h = self.dropout(h)

        logits = self.head(h).squeeze(-1) + self.linear_skip(x).squeeze(-1)
        if return_reg:
            return logits, reg / max(len(self.layers), 1)
        return logits


def build_gbdt(params: dict = None):
    """LightGBM binary classifier with tree-appropriate settings."""
    if not _HAS_LGB:
        raise RuntimeError("lightgbm is not available")
    defaults = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        verbosity=-1,
        n_jobs=-1,
        seed=SEED,
    )
    if params:
        defaults.update(params)
    return lgb.LGBMClassifier(**defaults)


def train_gbdt(X_tr, y_tr, X_va, y_va, params, smoke):
    """Fit a GBDT with early stopping on the fold's inner validation part."""
    n_estimators = 60 if smoke else 1500
    es_rounds = 5 if smoke else 50
    model = build_gbdt(params)
    cat_cols = [c for c in GBDT_CAT_RAW if c in X_tr.columns]
    try:
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="binary_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            num_boost_round=n_estimators,
        )
    except TypeError:
        model.set_params(n_estimators=n_estimators)
        model.fit(X_tr, y_tr, categorical_feature=cat_cols)
    return model


def train_gbdt_ensemble(X_tr, y_tr, X_va, y_va, params_list, smoke):
    """Fit a small diverse ensemble of GBDT members sharing the same inner
    validation set for early stopping. Averaging their probabilities reduces
    the seed / feature-sampling variance that dominates on small tabular data."""
    models = []
    for params in params_list:
        models.append(train_gbdt(X_tr, y_tr, X_va, y_va, params, smoke))
    return models


def build_model(n_features: int, config: ModelConfig = None, device=None) -> CouponNODE:
    config = config or ModelConfig()
    model = CouponNODE(n_features=n_features, config=config)
    if device is not None:
        model = model.to(device)
    return model


def compute_loss(logits: torch.Tensor,
                 targets: torch.Tensor,
                 reg_loss: torch.Tensor = None,
                 reg_weight: float = 1e-3,
                 label_smoothing: float = 0.0) -> torch.Tensor:
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    if reg_loss is not None:
        loss = loss + reg_weight * reg_loss
    return loss


def make_optimizer(model: nn.Module, config: ModelConfig = None):
    config = config or getattr(model, "config", ModelConfig())
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )


def set_temperature(model: CouponNODE, temperature: float):
    for layer in model.layers:
        layer.temperature.fill_(float(temperature))


@torch.no_grad()
def predict_proba(model: nn.Module,
                  X: np.ndarray,
                  batch_size: int = 4096,
                  device=None) -> np.ndarray:
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    probabilities = []
    for start in range(0, len(X_tensor), batch_size):
        logits = model(X_tensor[start:start + batch_size])
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def predict_label(model: nn.Module,
                  X: np.ndarray,
                  batch_size: int = 4096,
                  device=None) -> np.ndarray:
    return (predict_proba(model, X, batch_size=batch_size, device=device) >= 0.5).astype(np.int64)


# ============================================================================
# 3. TRAINING AND EVALUATION
# ============================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_fold(X_tr, y_tr, X_va, y_va, config, device, max_epochs, batch_size, patience, smoke=False):
    """Train one fold and return the model restored to its best inner-validation state."""
    model = build_model(n_features=X_tr.shape[1], config=config, device=device)
    optimizer = make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_acc = -1.0
    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    X_va_t = torch.as_tensor(X_va, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_va, dtype=torch.float32, device=device)
    n_train = len(X_tr)

    for epoch in range(1, max_epochs + 1):
        if remaining_train_seconds() < 60:
            print("  time limit approaching, stopping fold training")
            break

        model.train()
        temp = 1.0 - (epoch - 1) / max(1, max_epochs - 1) * 0.9
        set_temperature(model, temp)

        indices = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = indices[start:start + batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            optimizer.zero_grad()
            logits, reg = model(xb, return_reg=True)
            loss = compute_loss(logits, yb, reg, config.reg_weight, config.label_smoothing)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va_t)
            proba = torch.sigmoid(logits)
            pred = (proba >= 0.5).long()
            acc = (pred == y_va_t.long()).float().mean().item()
            val_loss = F.binary_cross_entropy_with_logits(logits, y_va_t).item()

        if acc > best_acc or (acc == best_acc and val_loss < best_loss):
            best_acc = acc
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1 or smoke:
            print(f"  epoch {epoch:3d} loss {total_loss / n_train:.4f} "
                  f"val_acc {acc:.4f} val_loss {val_loss:.4f} best {best_acc:.4f}")

        if epochs_no_improve >= patience:
            print(f"  early stopping at epoch {epoch}")
            break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_state, best_acc


def ensemble_proba(models, X, device, batch_size=4096):
    probas = []
    for model in models:
        model.eval()
        probas.append(predict_proba(model, X, batch_size=batch_size, device=device))
    return np.mean(probas, axis=0)


def write_outputs(output_dir, val_ids, test_ids, val_pred, test_pred,
                  val_proba, test_proba, y_val=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"id": test_ids, "label": test_pred}).to_csv(
        output_dir / "predictions.csv", index=False)
    pd.DataFrame({"id": val_ids, "label": val_pred}).to_csv(
        output_dir / "val_predictions.csv", index=False)
    if y_val is not None:
        pd.DataFrame({"id": val_ids, "label": y_val}).to_csv(
            output_dir / "val_labels.csv", index=False)

    pd.DataFrame({"id": val_ids, "0": 1.0 - val_proba, "1": val_proba}).to_csv(
        output_dir / "val_probabilities.csv", index=False)
    pd.DataFrame({"id": test_ids, "0": 1.0 - test_proba, "1": test_proba}).to_csv(
        output_dir / "test_probabilities.csv", index=False)


def load_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--model-dir", type=str, default="./out/model")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./out")
    args = parser.parse_args()

    smoke = os.environ.get("SUPERAGENT_SMOKE", "0") == "1"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    # ------------------------------------------------------------------
    # Standalone inference
    # ------------------------------------------------------------------
    if args.predict_only:
        with open(model_dir / "inference.json", "r") as f:
            _ = json.load(f)
        with open(model_dir / "preprocessing.json", "r") as f:
            spec = json.load(f)

        weights = load_weights(model_dir / "weights.pt")
        config = ModelConfig(**weights["config"])
        state_dicts = weights["state_dicts"]
        n_features = weights["n_features"]
        threshold = float(weights.get("threshold", 0.5))
        blend_weight = float(weights.get("blend_weight", 1.0))

        models = []
        for sd in state_dicts:
            model = build_model(n_features, config, device)
            model.load_state_dict(sd)
            model.to(device)
            model.eval()
            models.append(model)

        val_df = load_split(data_dir / "val.csv")
        test_df = load_split(data_dir / "test.csv")
        if smoke:
            val_df = val_df.head(200).reset_index(drop=True)
            test_df = test_df.head(200).reset_index(drop=True)

        val_df_num, X_val = transform(val_df, spec)
        test_df_num, X_test = transform(test_df, spec)
        Xg_val = build_gbdt_frames(val_df, val_df_num, spec.get("gbdt_cat_levels"))
        Xg_test = build_gbdt_frames(test_df, test_df_num, spec.get("gbdt_cat_levels"))

        gbdt_models = []
        gbdt_path = model_dir / "gbdt.txt"
        if _HAS_LGB and gbdt_path.exists():
            chunks = gbdt_path.read_text().split("\n=====MODEL=====\n")
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                booster = lgb.Booster(model_str=chunk)
                gbdt_models.append(booster)

        val_proba_nn = ensemble_proba(models, X_val, device)
        test_proba_nn = ensemble_proba(models, X_test, device)

        if gbdt_models:
            vg = np.zeros(len(Xg_val), dtype=np.float64)
            tg = np.zeros(len(Xg_test), dtype=np.float64)
            for booster in gbdt_models:
                vg += booster.predict(Xg_val)
                tg += booster.predict(Xg_test)
            val_proba_gbdt = vg / len(gbdt_models)
            test_proba_gbdt = tg / len(gbdt_models)
        else:
            val_proba_gbdt = val_proba_nn
            test_proba_gbdt = test_proba_nn

        val_proba = blend_weight * val_proba_nn + (1.0 - blend_weight) * val_proba_gbdt
        test_proba = blend_weight * test_proba_nn + (1.0 - blend_weight) * test_proba_gbdt

        # Post-processing is identical to the training run: the threshold was
        # calibrated on out-of-fold TRAINING predictions only.
        val_pred = (val_proba >= threshold).astype(np.int64)
        test_pred = (test_proba >= threshold).astype(np.int64)

        val_ids = val_df["id"].to_numpy() if "id" in val_df.columns else np.arange(len(val_df))
        test_ids = test_df["id"].to_numpy() if "id" in test_df.columns else np.arange(len(test_df))

        y_val = None
        if "label" in val_df.columns:
            y_val = val_df["label"].astype(int).to_numpy()

        write_outputs(output_dir, val_ids, test_ids, val_pred, test_pred,
                      val_proba, test_proba, y_val)

        print(f"validation split: {data_dir / 'val.csv'} (n={len(val_df)})")
        print("metric: accuracy")
        if y_val is not None:
            acc = accuracy_score(y_val, val_pred)
            print(f"VALIDATION_SCORE: {acc:.6f}")
        else:
            print("VALIDATION_SCORE: 0.000000")
        return

    # ------------------------------------------------------------------
    # Training + validation + test prediction
    # ------------------------------------------------------------------
    dataset = prepare_data(data_dir=data_dir)
    X_train = dataset["X_train"]
    y_train = dataset["y_train"]
    X_val = dataset["X_val"]
    y_val = dataset["y_val"]
    X_test = dataset["X_test"]
    Xg_train = dataset["Xg_train"]
    Xg_val = dataset["Xg_val"]
    Xg_test = dataset["Xg_test"]
    test_ids = dataset["test_ids"]
    val_ids = dataset["val_ids"]
    folds = dataset["folds"]
    n_splits = dataset["n_splits"]
    spec = dataset["preprocessing"]
    n_features = X_train.shape[1]

    config = ModelConfig()
    max_epochs = 5 if smoke else 300
    batch_size = 64 if smoke else 256
    patience = 3 if smoke else 30

    val_proba_sum_nn = np.zeros(len(X_val), dtype=np.float64)
    test_proba_sum_nn = np.zeros(len(X_test), dtype=np.float64)
    oof_proba_nn = np.zeros(len(X_train), dtype=np.float64)

    val_proba_sum_gbdt = np.zeros(len(X_val), dtype=np.float64)
    test_proba_sum_gbdt = np.zeros(len(X_test), dtype=np.float64)
    oof_proba_gbdt = np.zeros(len(X_train), dtype=np.float64)

    models = []
    gbdt_models = []
    fold_scores = []

    # Diverse members for the per-fold GBDT ensemble. Each member shares the
    # fold's inner-validation set for early stopping; their probabilities are
    # averaged, which reduces seed / feature-sampling variance on small data.
    gbdt_params = {"random_state": SEED}
    gbdt_param_sets = [
        {**gbdt_params, "random_state": SEED,     "feature_fraction": 0.7,
         "num_leaves": 31, "min_child_samples": 40},
        {**gbdt_params, "random_state": SEED + 1, "feature_fraction": 0.8,
         "num_leaves": 63, "min_child_samples": 40},
        {**gbdt_params, "random_state": SEED + 2, "feature_fraction": 0.9,
         "num_leaves": 31, "min_child_samples": 60},
    ]

    for fold in range(n_splits):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        print(f"Training fold {fold + 1}/{n_splits}")
        set_seed(SEED + fold)
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_va, y_va = X_train[va_idx], y_train[va_idx]

        model, best_state, best_acc = train_fold(
            X_tr, y_tr, X_va, y_va, config, device,
            max_epochs, batch_size, patience, smoke=smoke
        )
        models.append(model)
        fold_scores.append(best_acc)

        model.eval()
        with torch.no_grad():
            X_va_t = torch.as_tensor(X_va, dtype=torch.float32, device=device)
            logits = model(X_va_t)
            oof_proba_nn[va_idx] = torch.sigmoid(logits).cpu().numpy()

        val_proba_sum_nn += predict_proba(model, X_val, device=device)
        test_proba_sum_nn += predict_proba(model, X_test, device=device)

        print(f"Fold {fold + 1} best inner val acc: {best_acc:.4f}")

        # --- GBDT branch on same tr/va indices -------------------------
        if _HAS_LGB:
            members = train_gbdt_ensemble(
                Xg_train.iloc[tr_idx], y_tr,
                Xg_train.iloc[va_idx], y_va,
                gbdt_param_sets, smoke,
            )
            oof_va_sum = np.zeros(len(va_idx), dtype=np.float64)
            val_fold_sum = np.zeros(len(Xg_val), dtype=np.float64)
            test_fold_sum = np.zeros(len(Xg_test), dtype=np.float64)
            for gbdt in members:
                gbdt_models.append(gbdt)
                oof_va_sum += gbdt.predict_proba(Xg_train.iloc[va_idx])[:, 1]
                val_fold_sum += gbdt.predict_proba(Xg_val)[:, 1]
                test_fold_sum += gbdt.predict_proba(Xg_test)[:, 1]
            oof_proba_gbdt[va_idx] = oof_va_sum / len(members)
            val_proba_sum_gbdt += val_fold_sum
            test_proba_sum_gbdt += test_fold_sum
            print(f"Fold {fold + 1} GBDT({len(members)}) inner val acc: "
                  f"{accuracy_score(y_va, (oof_proba_gbdt[va_idx] >= 0.5).astype(int)):.4f}")

    if not models:
        raise RuntimeError("No fold models were trained")

    val_proba_nn = val_proba_sum_nn / len(models)
    test_proba_nn = test_proba_sum_nn / len(models)

    if gbdt_models:
        val_proba_gbdt = val_proba_sum_gbdt / len(gbdt_models)
        test_proba_gbdt = test_proba_sum_gbdt / len(gbdt_models)
    else:
        val_proba_gbdt = val_proba_nn
        test_proba_gbdt = test_proba_nn
        oof_proba_gbdt = oof_proba_nn

    # Joint grid over blend weight and threshold on OOF training predictions.
    best_w = 0.5
    best_thresh = 0.5
    best_oof_acc = -1.0
    thresholds = np.arange(0.30, 0.71, 0.01)
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        oof_blend = w * oof_proba_nn + (1.0 - w) * oof_proba_gbdt
        for t in thresholds:
            pred = (oof_blend >= t).astype(np.int64)
            acc = accuracy_score(y_train, pred)
            if acc > best_oof_acc:
                best_oof_acc = acc
                best_thresh = float(t)
                best_w = float(w)
    print(f"Best OOF blend w={best_w:.2f} threshold: {best_thresh:.2f} "
          f"(OOF accuracy: {best_oof_acc:.4f})")

    val_proba = best_w * val_proba_nn + (1.0 - best_w) * val_proba_gbdt
    test_proba = best_w * test_proba_nn + (1.0 - best_w) * test_proba_gbdt

    val_pred = (val_proba >= best_thresh).astype(np.int64)
    test_pred = (test_proba >= best_thresh).astype(np.int64)

    write_outputs(output_dir, val_ids, test_ids, val_pred, test_pred,
                  val_proba, test_proba, y_val)

    # Save the deployable inference package.
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "preprocessing.json", "w") as f:
        json.dump(spec, f, indent=2)

    state_dicts = [m.state_dict() for m in models]
    torch.save({
        "config": config.__dict__,
        "state_dicts": state_dicts,
        "n_features": n_features,
        "threshold": best_thresh,
        "blend_weight": best_w,
    }, model_dir / "weights.pt")

    weight_files = ["weights.pt"]
    if gbdt_models:
        gbdt_txts = []
        for gbdt in gbdt_models:
            gbdt_txts.append(gbdt.booster_.model_to_string())
        (model_dir / "gbdt.txt").write_text("\n=====MODEL=====\n".join(gbdt_txts))
        weight_files.append("gbdt.txt")

    with open(model_dir / "inference.json", "w") as f:
        json.dump({"version": 1, "weight_files": weight_files}, f)

    val_acc = accuracy_score(y_val, val_pred)
    print(f"validation split: {data_dir / 'val.csv'} (n={len(y_val)})")
    print("metric: accuracy")
    print(f"VALIDATION_SCORE: {val_acc:.6f}")


if __name__ == "__main__":
    main()
