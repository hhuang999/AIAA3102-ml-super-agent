"""Standalone training alternatives for the bundled course classifier."""

from inspect import getsource
from pathlib import Path

from . import course_baseline
from .course_baseline import fit_estimator as fit_baseline


def categorical_booster(categorical):
    import os

    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=32 if os.environ.get("SUPERAGENT_SMOKE") == "1" else 600,
        depth=6, learning_rate=0.06, one_hot_max_size=16,
        cat_features=categorical, thread_count=int(os.environ.get("OMP_NUM_THREADS", "1")),
        random_seed=42, verbose=False, allow_writing_files=False,
    )


class CategoricalTreeBlend:
    """Average two tree families on the same ordered features and class vocabulary."""

    def __init__(self, columns, classes, trees, booster):
        self.columns = columns
        self.classes = classes
        self.trees = trees
        self.booster = booster

    def predict(self, frame):
        features = frame[self.columns]
        scores = self.trees.predict_proba(features) + self.booster.predict_proba(features)
        return self.classes[scores.argmax(axis=1)]


def categorical_tree_blend(features, labels, numeric, categorical, text):
    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    trees = fit_baseline(features, encoded, numeric, categorical + text, [])
    booster = categorical_booster(categorical + text).fit(features, encoded)
    return CategoricalTreeBlend(list(features), encoder.classes_, trees, booster)


def histogram_boosting(features, labels, numeric, categorical, text):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder

    categories = categorical + text
    transforms = []
    if numeric:
        transforms.append(("numeric", "passthrough", numeric))
    if categories:
        encoder = OrdinalEncoder(max_categories=255, handle_unknown="use_encoded_value", unknown_value=float("nan"))
        transforms.append(("categorical", encoder, categories))
    estimator = HistGradientBoostingClassifier(
        categorical_features=[False] * len(numeric) + [True] * len(categories),
        max_iter=min(120, max(20, 240 // labels.nunique())), random_state=42,
    )
    return make_pipeline(ColumnTransformer(transforms), estimator).fit(features, labels)


class PairedTextDifference:
    """Use shared vocabularies to learn a signed comparison of two text fields."""

    def _matrix(self, frame):
        from scipy.sparse import hstack

        left, right = (frame[c].astype(str) for c in self.columns)
        return hstack([v.transform(left) - v.transform(right) for v in self.vectorizers], format="csr")

    def _items(self, frame):
        return tuple(frame[c].astype(str).str.strip().str.casefold() for c in self.columns)

    def _fit_item_offsets(self, frame, labels, probability):
        """Estimate item strengths with a diagonal, ridge-regularized Newton step."""
        import numpy as np
        import pandas as pd

        left, right = self._items(frame)
        different = (left != right).to_numpy()
        keys = pd.concat([left[different], right[different]], ignore_index=True)
        if keys.is_unique:
            return {}
        positive = np.asarray(labels)[different] == self.classifier.classes_[1]
        p = probability[different]
        residual = positive - p
        stats = pd.DataFrame({"item": keys, "gradient": np.r_[residual, -residual],
                              "curvature": np.tile(p * (1 - p), 2)}).groupby("item", sort=False).sum()
        return (stats.gradient / (1.0 + stats.curvature)).drop("", errors="ignore").to_dict()

    def fit(self, features, labels):
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.columns = list(features)
        corpus = pd.concat([features[c].astype(str) for c in self.columns], ignore_index=True)
        analyzers = [dict(analyzer="char", ngram_range=(1, 4))]
        if corpus.str.contains(r"\w").any():
            analyzers.append(dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"))
        self.vectorizers = [TfidfVectorizer(max_features=40_000, sublinear_tf=True, **a).fit(corpus) for a in analyzers]
        matrix = self._matrix(features)
        self.classifier = LogisticRegression(max_iter=400, random_state=42).fit(matrix, labels)
        self.item_offsets = self._fit_item_offsets(features, labels, self.classifier.predict_proba(matrix)[:, 1])
        return self

    def predict(self, features):
        matrix = self._matrix(features)
        if not getattr(self, "item_offsets", None):
            return self.classifier.predict(matrix)
        left, right = self._items(features)
        logits = self.classifier.decision_function(matrix)
        logits += left.map(self.item_offsets).fillna(0).to_numpy() - right.map(self.item_offsets).fillna(0).to_numpy()
        return self.classifier.classes_[(logits > 0).astype(int)]


def paired_text_difference(features, labels, numeric, categorical, text):
    return PairedTextDifference().fit(features, labels)


def load_pair_embedder(location):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(location, padding_side="left", local_files_only=True)
    model = AutoModel.from_pretrained(location, local_files_only=True, torch_dtype=dtype).to(device).eval()
    return tokenizer, model, device


def pair_embedding_difference(left, right, embedder):
    import numpy as np
    import pandas as pd
    import torch

    tokenizer, model, device = embedder
    keys, texts = pd.factorize(np.concatenate([left, right]))
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), 128):
            batch = tokenizer(texts[start:start + 128].tolist(), padding=True, truncation=True,
                              max_length=128, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state[:, -1].float()
            batches.append(torch.nn.functional.normalize(hidden, dim=-1).cpu().numpy())
    vectors = np.concatenate(batches)
    a, b = keys.reshape(2, -1)
    return vectors[a] - vectors[b]


class PairedTextEmbeddingBlend:
    """Average the two pair predictions using different representations."""

    def __init__(self, lexical, dense):
        self.lexical = lexical
        self.dense = dense

    def predict(self, features):
        columns = self.lexical.columns
        left, right = (features[c].astype(str).to_numpy() for c in columns)
        lexical = self.lexical.classifier.predict_proba(self.lexical._matrix(features))
        semantic = self.dense.predict_proba(pair_embedding_difference(left, right, self.embedder))
        return self.lexical.classifier.classes_[(lexical + semantic).argmax(axis=1)]


def paired_text_embedding_blend(features, labels, numeric, categorical, text, *, model_dir, encoder_location):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lexical = PairedTextDifference().fit(features, labels)
    embedder = load_pair_embedder(encoder_location)
    left, right = (features[c].astype(str).to_numpy() for c in lexical.columns)
    dense = make_pipeline(StandardScaler(with_mean=False),
                          LogisticRegression(C=0.01, fit_intercept=False, max_iter=400))
    dense.fit(pair_embedding_difference(left, right, embedder), labels)
    # Reloads never access the original cache. Smoke tests use the same payload.
    tokenizer, encoder, _ = embedder
    target = model_dir / "encoder"
    encoder.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    return PairedTextEmbeddingBlend(lexical, dense)


def standalone_source(baseline_source, recipe, *, encoder=None):
    """Replace the fitting function; the notebook-free package contains one training path."""
    if recipe == "paired_cross_encoder":
        if not encoder:
            raise ValueError("A verified joint encoder is required for the paired classifier")
        template = Path(__file__).with_name("course_pair_classifier.py").read_text(encoding="utf-8")
        return template.replace("PRETRAINED_ENCODER = None", f"PRETRAINED_ENCODER = {str(encoder)!r}", 1)
    implementations = {
        "categorical_tree_blend": (categorical_booster, CategoricalTreeBlend, categorical_tree_blend),
        "histogram_boosting": (histogram_boosting,),
        "paired_text_difference": (PairedTextDifference, paired_text_difference),
        "paired_text_embedding_blend": (PairedTextDifference, load_pair_embedder, pair_embedding_difference,
                                         PairedTextEmbeddingBlend, paired_text_embedding_blend),
    }
    parts = implementations[recipe]
    old = getsource(course_baseline.fit_estimator)
    if old not in baseline_source:
        raise ValueError("Bundled course estimator was not found in its source")
    new = "\n\n".join(getsource(part) for part in parts)
    new = new.replace(f"def {parts[-1].__name__}(", "def fit_estimator(", 1)
    if recipe == "categorical_tree_blend":
        new = old.replace("def fit_estimator(", "def fit_baseline(", 1) + "\n\n" + new
    if recipe == "paired_text_embedding_blend":
        if not encoder:
            raise ValueError("A verified local encoder is required for the paired feature blend")
        new = f"PAIR_EMBEDDER = {str(encoder)!r}\n\n" + new
        baseline_source = baseline_source.replace(
            "numeric, categorical, text)\n    model_dir.mkdir",
            "numeric, categorical, text, model_dir=model_dir, encoder_location=PAIR_EMBEDDER)\n    model_dir.mkdir",
        ).replace(
            'json.dumps({"version": 1, "weight_files": ["model.joblib"]})',
            'json.dumps({"version": 1, "weight_files": ["model.joblib", *sorted(\n'
            '            p.relative_to(model_dir).as_posix() for p in (model_dir / "encoder").glob("*.safetensors"))]})',
        ).replace(
            'joblib.load(model_dir / "model.joblib")\n    output.mkdir',
            'joblib.load(model_dir / "model.joblib")\n'
            '    if isinstance(model, PairedTextEmbeddingBlend):\n'
            '        model.embedder = load_pair_embedder(model_dir / "encoder")\n'
            '    output.mkdir',
        )
    return baseline_source.replace(old, new, 1)
