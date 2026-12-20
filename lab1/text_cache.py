"""Train-only vocabulary cache shared by the three TF-IDF candidates."""

import hashlib
import json
import time

import joblib

from lab1.data import OUTPUT, load_frame, partitions
from lab1.models import fit_text_features


def fit_train_text(train, signature):
    key = {"signature":signature,"train_keys":hashlib.sha256(
        train[["author","post"]].to_csv(index=False).encode()).hexdigest(),
        "word_features":40000,"char_features":20000,"min_df":3}
    path = OUTPUT/"cache"/"tfidf_train.joblib"
    metadata = OUTPUT/"cache"/"tfidf_train.json"
    if path.exists() and metadata.exists() and json.loads(metadata.read_text())["key"] == key:
        meta = json.loads(metadata.read_text())
        print("using train-only TF-IDF cache",flush=True)
        return joblib.load(path),meta["seconds"]
    t0 = time.time()
    cache = fit_text_features(train)
    seconds = time.time()-t0
    joblib.dump(cache,path,compress=3)
    metadata.write_text(json.dumps({"key":key,"seconds":seconds},indent=2))
    return cache,seconds


if __name__ == "__main__":
    frame,_,signature = load_frame()
    train,_,_ = partitions(frame)
    cache,seconds = fit_train_text(train,signature)
    print(f"train TF-IDF {cache[2].shape}; nnz={cache[2].nnz:,}; {seconds:.1f}s",flush=True)
