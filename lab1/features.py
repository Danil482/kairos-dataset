"""Predictors computed from content and strictly earlier posts only."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from kairos import features as original
from kairos.data import load_followers, load_posts
from kairos.label import author_level

BASE_NUMERIC = original.CONTENT_NUM + original.HISTORY_NUM + original.ARTEFACT_NUM
BASE_CATEGORICAL = original.CONTENT_CAT


def earlier_history(frame):
    """Exclude the current post and every post at the same or a later timestamp.

    Reaction snapshots of earlier posts are permitted by the dataset protocol.
    No current post's counters, residual, or label become model predictors.
    """
    rows = []
    for _, group in frame.groupby("author", sort=False):
        times = group.posted_at.dt.as_unit("ns").astype("int64").to_numpy()
        logs = group.log_reactions.to_numpy()
        lengths = group.text.str.len().to_numpy()
        kinds = group.content_type.to_numpy()
        starts = np.searchsorted(times, times, side="left")
        prior_residuals = np.full(len(group), np.nan)
        for j, cutoff in enumerate(starts):
            if cutoff >= 5:
                prior_residuals[j] = logs[j] - np.median(logs[:cutoff])
        for j, cutoff in enumerate(starts):
            past = logs[:cutoff]
            if not cutoff:
                rows.append({"_index": group.index[j]})
                continue
            level = np.median(past)
            row = {"_index": group.index[j], "strict_level": level,
                   "history_std": np.std(past), "history_mean_delta": np.mean(past) - level,
                   "previous_delta": past[-1] - level,
                   "tenure_days": (times[j] - times[0]) / 86400e9}
            for window in (3, 5, 10):
                recent = past[-window:]
                row[f"recent_mean_{window}"] = np.mean(recent) - level
                row[f"recent_median_{window}"] = np.median(recent) - level
                row[f"recent_std_{window}"] = np.std(recent)
            recent = past[-10:]
            row["trend_per_post"] = (np.polyfit(np.arange(len(recent)), recent, 1)[0]
                                     if len(recent) >= 3 else 0.0)
            row["previous_residual"] = prior_residuals[cutoff - 1]
            valid = prior_residuals[:cutoff]
            valid = valid[np.isfinite(valid)]
            for name, mask in (("below", valid < -0.5493061443340549),
                               ("above", valid > 1.1574527886910433)):
                row[f"history_share_{name}"] = (np.sum(mask) + 1) / (len(valid) + 3)
            same = past[kinds[:cutoff] == kinds[j]]
            row["same_type_fraction"] = len(same) / cutoff
            row["same_type_level_delta"] = np.median(same) - level if len(same) >= 2 else np.nan
            row["length_vs_recent"] = np.log1p(lengths[j]) - np.log1p(np.median(lengths[max(0,cutoff-5):cutoff]))
            for days in (30, 90):
                row[f"posts_last_{days}d"] = np.sum(times[:cutoff] > times[j] - days * 86400e9)
            rows.append(row)
    return pd.DataFrame(rows).set_index("_index").reindex(frame.index)


def attachment_features(data_dir):
    """Only fields known at publication; never engagement counters or poll votes."""
    rows = []
    for path in tqdm(sorted((Path(data_dir) / "posts").glob("AUTHOR_*.json")), desc="content fields"):
        feed = json.loads(path.read_text())
        for post in feed["posts"]:
            if (post.get("author") or {}).get("code") != feed["author"]:
                continue
            document = post.get("document") or {}
            article = post.get("article") or {}
            entity = post.get("entity") or {}
            # LinkedIn's pseudonymised transcript ships in the release.
            extra = "\n".join(str(x) for x in [document.get("title", ""),
                document.get("transcript", ""), article.get("title", ""), entity.get("title", "")] if x)
            rows.append({"author": feed["author"], "post": post["urn"],
                         "raw_crawled_at": feed.get("crawledAt"),
                         "image_count": len(post.get("images") or []),
                         "document_pages": pd.to_numeric(document.get("totalPageCount"), errors="coerce"),
                         "has_document": int(bool(document)),
                         "has_video": int(bool(post.get("video"))),
                         "has_article": int(bool(article)),
                         "has_reshare": int(bool(post.get("resharedPost"))),
                         "has_poll": int(bool(post.get("poll"))),
                         "transcript_chars": len(str(document.get("transcript") or "")),
                         "extra_text": extra[:6000]})
    return pd.DataFrame(rows)


def build_frame(data_dir):
    posts = author_level(load_posts(data_dir))
    frame = original.build(posts, load_followers(data_dir))
    history = earlier_history(frame)
    for name in history:
        frame[name] = history[name]
    frame = frame.merge(attachment_features(data_dir), on=["author", "post"], validate="one_to_one")
    text = frame.text
    length = text.str.len().clip(lower=1)
    frame["uppercase_fraction"] = text.str.count(r"[A-Z]") / length
    frame["digit_fraction"] = text.str.count(r"\d") / length
    frame["non_ascii_fraction"] = text.str.count(r"[^\x00-\x7f]") / length
    frame["exclamation_count"] = text.str.count("!")
    frame["bullet_count"] = text.str.count(r"[•●▪✓✔✅]")
    frame["first_line_chars"] = text.str.split("\n").str[0].str.len()
    frame["cta_count"] = text.str.count(re.compile(r"\b(comment|share|join|register|subscribe|agree|thoughts|follow)\b", re.I))
    frame["hashtag_density"] = frame.n_hashtags / frame.n_words.clip(lower=1)
    # Keep original age_days for exact baseline reproduction only. The original
    # loader coerces mixed ISO formats to NaT, then fills with a whole-release
    # median. Advanced models instead parse raw dates and leave missing values
    # for the train-fitted imputer (or HGB's native missing-value handling).
    parsed_crawl = pd.to_datetime(frame.raw_crawled_at, format="mixed", utc=True, errors="coerce")
    frame["raw_age_days"] = (parsed_crawl - frame.posted_at).dt.total_seconds() / 86400
    frame["log_age_days"] = np.log1p(frame.raw_age_days.clip(lower=0))
    frame["year"] = frame.posted_at.dt.year
    frame["month_sin"] = np.sin(frame.posted_at.dt.month * 2*np.pi/12)
    frame["month_cos"] = np.cos(frame.posted_at.dt.month * 2*np.pi/12)
    frame["model_text"] = (frame.text + "\n" + frame.extra_text).map(clean_text)
    extra_numeric = list(history.columns) + ["image_count", "document_pages", "has_document",
        "has_video", "has_article", "has_reshare", "has_poll", "transcript_chars",
        "uppercase_fraction", "digit_fraction", "non_ascii_fraction", "exclamation_count",
        "bullet_count", "first_line_chars", "cta_count", "hashtag_density", "log_age_days",
        "year", "month_sin", "month_cos", "raw_age_days"]
    numeric = [name for name in BASE_NUMERIC if name != "age_days"] + extra_numeric
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    return frame, numeric


def clean_text(text):
    # Remove identifiers as transferable predictors, retaining placeholder type.
    text = re.sub(r"⟨(PERSON|AUTHOR|ORG)_\d+⟩", r" \1 ", text)
    text = re.sub(r"\b(AUTHOR|PERSON|ORG|POST)_\d+\b", r" \1 ", text)
    return text.strip()
