from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline

from baseline import NUMERIC, model as metadata_model
from kairos import features
from kairos.data import load_followers, load_labels, load_posts
from kairos.label import author_level

SEED = 42
TEXT_WEIGHT = 0.50
KEYS = ["author", "post"]
METADATA_COLUMNS = [*NUMERIC, *features.CONTENT_CAT]
PLACEHOLDER_ID = re.compile(r"⟨(PERSON|ORG|AUTHOR)_\d+⟩", re.IGNORECASE)
RECENT_COLUMNS = [
    "last_vs_usual", "last_five_vs_usual", "last_five_range",
    "last_five_vs_previous_five", "last_five_zero_share",
]


def text_model():
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=100_000,
            sublinear_tf=True, dtype=np.float32,
        ),
        SGDClassifier(
            loss="log_loss", alpha=1e-5, class_weight="balanced",
            average=True, max_iter=60, random_state=SEED,
        ),
    )


def post_text(frame):
    return frame["text"].str.replace(PLACEHOLDER_ID, r"⟨\1⟩", regex=True)


def blend(metadata_probs, text_probs, text_weight):
    return ((1 - text_weight) * metadata_probs + text_weight * text_probs).argmax(axis=1)


def join_features(labels, post_features):
    table = labels.merge(
        post_features,
        on=["author", "post"], how="left", validate="one_to_one",
    )
    if table["level"].isna().any():
        raise ValueError("A labelled post has no matched author history")
    return table


def partition_features(labels, posts, followers):
    author_ids = labels["author"].unique()
    levels = author_level(posts.loc[posts["author"].isin(author_ids)])
    built = features.build(levels, followers.reindex(author_ids))
    built["age_days"] = (levels["crawled_at"] - levels["posted_at"]).dt.total_seconds() / 86400
    return join_features(labels, built)


def prepare_fold(fit_labels, evaluation_labels, posts, followers):
    if set(fit_labels["author"]) & set(evaluation_labels["author"]):
        raise ValueError("Fit and evaluation partitions overlap by author")
    fit = partition_features(fit_labels, posts, followers)
    held_out = partition_features(evaluation_labels, posts, followers)
    median_age = fit["age_days"].median()
    for frame in (fit, held_out):
        frame["age_days"] = frame["age_days"].fillna(median_age)
    return fit, held_out


def recent_history(posts):
    ordered = author_level(posts)
    if ordered.duplicated(["author", "posted_at"]).any():
        raise ValueError("Recent history requires distinct timestamps for each author")
    authors = ordered["author"]
    previous = ordered.groupby("author", sort=False)["log_reactions"].shift()
    window = previous.groupby(authors, sort=False).rolling(5, min_periods=5)
    recent_median = window.median().droplevel(0)
    recent_spread = (window.max() - window.min()).droplevel(0)
    previous_median = recent_median.groupby(authors, sort=False).shift(5)
    zero_reactions = previous.eq(0).where(previous.notna()).astype(float)
    zero_share = zero_reactions.groupby(authors, sort=False).rolling(5, min_periods=5).mean().droplevel(0)

    result = ordered[KEYS].copy()
    result["last_vs_usual"] = previous - ordered["level"]
    result["last_five_vs_usual"] = recent_median - ordered["level"]
    result["last_five_range"] = recent_spread
    result["last_five_vs_previous_five"] = recent_median - previous_median
    result["last_five_zero_share"] = zero_share
    return result


def metadata_with_history():
    model = metadata_model()
    model["prep"].transformers = [
        (name, transform, [*NUMERIC, *RECENT_COLUMNS] if name == "num" else columns)
        for name, transform, columns in model["prep"].transformers
    ]
    return model


def probabilities(model, inputs):
    if not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError("Expected classes 0, 1 and 2")
    return model.predict_proba(inputs)


def text_predictions(fit, held_out):
    return probabilities(text_model().fit(post_text(fit), fit["label"]), post_text(held_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/submission.csv"))
    args = parser.parse_args()

    labels = load_labels(args.data)
    posts = load_posts(args.data)
    train, test = prepare_fold(
        labels.loc[labels["split"] == "train"],
        labels.loc[labels["split"] == "test"],
        posts,
        load_followers(args.data),
    )
    history = recent_history(posts)
    train = train.merge(history, on=KEYS, how="left", validate="one_to_one", sort=False)
    test = test.merge(history, on=KEYS, how="left", validate="one_to_one", sort=False)
    columns = [*METADATA_COLUMNS, *RECENT_COLUMNS]
    metadata = metadata_with_history().fit(train[columns], train["label"])
    predictions = blend(
        probabilities(metadata, test[columns]), text_predictions(train, test), TEXT_WEIGHT,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    test[KEYS].assign(label=predictions).to_csv(args.out, index=False)
    print(f"Wrote {len(test):,} predictions to {args.out}")


if __name__ == "__main__":
    main()
