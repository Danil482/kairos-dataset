"""Local cache, immutable release identifiers, and explicit split selection."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from kairos.data import load_labels
from lab1.features import build_frame

DEFAULT_DATA = Path('/Volumes/DEXP W500C/social media course/lab_1/data/downloaded')
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "lab1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frame(data_dir=DEFAULT_DATA):
    data_dir = Path(data_dir)
    cache = OUTPUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    signature = {"data": str(data_dir.resolve()), "labels": digest(data_dir / "labels.csv"),
                 "split_811": digest(data_dir / "split_811.json"),
                 "features_code": digest(Path(__file__).with_name("features.py"))}
    manifest = cache / "features_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"] == signature:
        meta = json.loads(manifest.read_text())
        print("using local feature cache", flush=True)
        return pd.read_pickle(cache / "frame.pkl"), meta["numeric"], signature
    features, numeric = build_frame(data_dir)
    frame = load_labels(data_dir).merge(features, on=["author", "post"], how="left", validate="one_to_one")
    assert frame.level.notna().all()
    frame.to_pickle(cache / "frame.pkl")
    manifest.write_text(json.dumps({"signature": signature, "numeric": numeric,
                                   "n_rows": len(frame)}, indent=2))
    return frame, numeric, signature


def partitions(frame, data_dir=DEFAULT_DATA):
    """Use the latest official split; the labels.csv split is historical only."""
    data_dir = Path(data_dir)
    split = json.loads((data_dir / "split_811.json").read_text())
    sets = {name: set(split[name]) for name in ("train", "context", "val", "test")}
    names = list(sets)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            assert sets[name].isdisjoint(sets[other])
    train = frame[frame.author.isin(sets["train"] | sets["context"])].copy()
    targets = pd.DataFrame(split["targets"].items(), columns=["author", "post"])
    target_rows = frame.merge(targets, on=["author", "post"], validate="one_to_one")
    val = target_rows[target_rows.author.isin(sets["val"])].copy()
    test = target_rows[target_rows.author.isin(sets["test"])].copy()
    assert len(val) == len(test) == 409
    assert set(train.author).isdisjoint(val.author)
    assert set(train.author).isdisjoint(test.author)
    assert set(val.author).isdisjoint(test.author)
    return train, val, test
