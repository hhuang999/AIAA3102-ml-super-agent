"""Standalone training alternatives for the bundled course classifier."""

from inspect import getsource

from . import course_baseline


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
        self.classifier = LogisticRegression(max_iter=400, random_state=42).fit(self._matrix(features), labels)
        return self

    def predict(self, features):
        return self.classifier.predict(self._matrix(features))


def paired_text_difference(features, labels, numeric, categorical, text):
    return PairedTextDifference().fit(features, labels)


def standalone_source(baseline_source, recipe):
    """Replace the fitting function; the notebook-free package contains one training path."""
    implementations = {
        "histogram_boosting": (histogram_boosting,),
        "paired_text_difference": (PairedTextDifference, paired_text_difference),
    }
    parts = implementations[recipe]
    old = getsource(course_baseline.fit_estimator)
    if old not in baseline_source:
        raise ValueError("Bundled course estimator was not found in its source")
    new = "\n\n".join(getsource(part) for part in parts)
    new = new.replace(f"def {parts[-1].__name__}(", "def fit_estimator(", 1)
    return baseline_source.replace(old, new, 1)
