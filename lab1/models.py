"""Small, predeclared candidate family with shared training/inference code."""

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline import model as baseline_model
from lab1.features import BASE_CATEGORICAL


CONFIGS = [
    {"name": "baseline", "kind": "baseline"},
    {"name": "hgb_history_300", "kind": "hgb", "iterations": 300},
    {"name": "hgb_history_600", "kind": "hgb", "iterations": 600},
    {"name": "catboost_history_d6", "kind": "catboost", "depth": 6},
    {"name": "catboost_history_d8", "kind": "catboost", "depth": 8},
    {"name": "tfidf_C03", "kind": "tfidf", "C": 0.3},
    {"name": "tfidf_C1", "kind": "tfidf", "C": 1.0},
    {"name": "tfidf_metadata", "kind": "tfidf_metadata", "C": 1.0},
    {"name": "minilm_logistic", "kind": "embedding", "C": 1.0},
    {"name": "minilm_history_catboost", "kind": "embedding_catboost", "depth": 6},
]


def numeric_preprocessor(numeric, sparse_output=False):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output), BASE_CATEGORICAL),
    ], sparse_threshold=1.0 if sparse_output else 0.0)


def fit_text_features(frame):
    word = TfidfVectorizer(ngram_range=(1,2), max_features=40000, min_df=3,
                          sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), max_features=20000,
                          min_df=3, sublinear_tf=True, dtype=np.float32)
    x = sparse.hstack([word.fit_transform(frame.model_text),
                       char.fit_transform(frame.model_text.str[:4000])], format="csr")
    return word, char, x


def fit_candidate(config, frame, numeric, embedding=None, text_cache=None):
    kind = config["kind"]
    y = frame.label.to_numpy()
    bundle = {"config": config, "numeric": numeric}
    if kind == "baseline":
        bundle["model"] = baseline_model().fit(frame, y)
    elif kind == "hgb":
        prep = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), BASE_CATEGORICAL)])
        clf = HistGradientBoostingClassifier(max_iter=config["iterations"], learning_rate=.08,
              class_weight="balanced", random_state=42)
        bundle["model"] = Pipeline([("prep", prep), ("clf", clf)]).fit(frame, y)
    elif kind in ("catboost", "embedding_catboost"):
        from catboost import CatBoostClassifier
        prep = numeric_preprocessor(numeric)
        x = prep.fit_transform(frame)
        if kind == "embedding_catboost":
            x = np.hstack([x, embedding])
        clf = CatBoostClassifier(iterations=800, depth=config["depth"], learning_rate=.05,
              loss_function="MultiClass", auto_class_weights="Balanced", random_seed=42,
              thread_count=4, verbose=False, allow_writing_files=False)
        bundle.update(prep=prep, model=clf.fit(x, y))
    elif kind.startswith("tfidf"):
        if text_cache is None:
            word, char, x = fit_text_features(frame)
        else:
            word, char, x = text_cache
        bundle.update(word=word, char=char)
        if kind == "tfidf_metadata":
            prep = numeric_preprocessor(numeric, sparse_output=True)
            x = sparse.hstack([x, prep.fit_transform(frame)], format="csr")
            bundle["prep"] = prep
        clf = LogisticRegression(C=config["C"], class_weight="balanced", max_iter=250,
                                 solver="saga", tol=.002, random_state=42)
        bundle["model"] = clf.fit(x, y)
    elif kind == "embedding":
        clf = LogisticRegression(C=config["C"], class_weight="balanced", max_iter=500,
                                 random_state=42)
        bundle["model"] = clf.fit(embedding, y)
    else:
        raise ValueError(kind)
    return bundle


def predict_proba(bundle, frame, embedding=None):
    kind = bundle["config"]["kind"]
    if kind in ("baseline", "hgb"):
        x = frame
    elif kind in ("catboost", "embedding_catboost"):
        x = bundle["prep"].transform(frame)
        if kind == "embedding_catboost":
            x = np.hstack([x, embedding])
    elif kind.startswith("tfidf"):
        x = sparse.hstack([bundle["word"].transform(frame.model_text),
                          bundle["char"].transform(frame.model_text.str[:4000])], format="csr")
        if kind == "tfidf_metadata":
            x = sparse.hstack([x, bundle["prep"].transform(frame)], format="csr")
    elif kind == "embedding":
        x = embedding
    else:
        raise ValueError(kind)
    assert list(bundle["model"].classes_) == [0, 1, 2]
    return bundle["model"].predict_proba(x)
