"""Validation-only model comparison. No test scoring is performed here."""

import argparse
import itertools
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from kairos.metrics import score
from lab1.data import DEFAULT_DATA, OUTPUT, load_frame, partitions
from lab1.embed import load_embeddings
from lab1.models import CONFIGS, fit_candidate, predict_proba
from lab1.text_cache import fit_train_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--stage", choices=["tabular", "text", "embedding", "select"], required=True)
    args = parser.parse_args()
    if (OUTPUT / "final_test.json").exists():
        raise SystemExit("test is already scored; refuse further model selection")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "models").mkdir(exist_ok=True)
    frame, numeric, signature = load_frame(args.data)
    train, val, _ = partitions(frame, args.data)
    # Stable frame positions map vectors to posts without looking at test labels.
    positions = pd.Series(np.arange(len(frame)), index=pd.MultiIndex.from_frame(frame[["author","post"]]))
    def vectors(sample, all_vectors):
        indices = positions.loc[pd.MultiIndex.from_frame(sample[["author","post"]])].to_numpy()
        return np.asarray(all_vectors[indices])
    metadata_path = OUTPUT / "validation_results.json"
    results = json.loads(metadata_path.read_text()) if metadata_path.exists() else {
        "signature": signature, "n_train":len(train), "n_train_authors":train.author.nunique(),
        "n_val":len(val), "models":{}}
    assert results["signature"] == signature
    configs = {c["name"]: c for c in CONFIGS}
    assert all(record["config"] == configs[name] for name, record in results["models"].items()), "model settings changed"
    chosen = [c for c in CONFIGS if
        (args.stage == "tabular" and c["kind"] in ("baseline","hgb","catboost")) or
        (args.stage == "text" and c["kind"].startswith("tfidf")) or
        (args.stage == "embedding" and c["kind"].startswith("embedding"))]
    all_vectors = load_embeddings(frame) if args.stage == "embedding" else None
    e_train = vectors(train, all_vectors) if all_vectors is not None else None
    e_val = vectors(val, all_vectors) if all_vectors is not None else None
    text_cache = None
    text_fit_seconds = 0.0
    if args.stage == "text" and any(c["name"] not in results["models"] for c in chosen):
        print("fit shared TF-IDF vocabulary on train only",flush=True)
        text_cache, text_fit_seconds = fit_train_text(train,signature)
        print(f"TF-IDF matrix {text_cache[2].shape}; {text_cache[2].nnz:,} nonzero entries ({text_fit_seconds:.1f}s)",flush=True)
    for config in chosen:
        name = config["name"]
        if name in results["models"]:
            print(f"skip completed {name}",flush=True)
            continue
        print(f"fit {name}: train={len(train):,}; val={len(val):,}",flush=True)
        t0 = time.time()
        bundle = fit_candidate(config, train, numeric, e_train, text_cache)
        proba = predict_proba(bundle, val, e_val)
        predicted = proba.argmax(axis=1)
        metrics = score(val.label,predicted)
        record = {"config":config, **metrics,
                  "macro_f1_full_precision":float(f1_score(val.label,predicted,average="macro")),
                  "seconds":round(time.time()-t0,2)}
        if config["kind"].startswith("tfidf"):
            record["shared_vectorization_seconds"] = round(text_fit_seconds,2)
        joblib.dump(bundle, OUTPUT / "models" / f"{name}.joblib", compress=3)
        np.save(OUTPUT / "cache" / f"val_proba_{name}.npy", proba)
        val[["author","post"]].assign(label=predicted).to_csv(OUTPUT / f"val_{name}.csv",index=False)
        results["models"][name] = record
        metadata_path.write_text(json.dumps(results,indent=2))
        print(record,flush=True)
        del bundle
    if args.stage != "select":
        return
    assert set(results["models"]) == {c["name"] for c in CONFIGS}, "run all three experiment stages first"
    ranking = sorted(results["models"], key=lambda n:results["models"][n]["macro_f1_full_precision"],reverse=True)
    top = ranking[:3]
    candidates = {name: {"members":[name],"weights":[1.0], **results["models"][name]} for name in ranking}
    ensemble_no = 0
    for pair in itertools.combinations(top,2):
        for weight in (.25,.5,.75):
            ensemble_no += 1
            members, weights = list(pair), [weight,1-weight]
            probs = sum(w*np.load(OUTPUT / "cache" / f"val_proba_{n}.npy") for n,w in zip(members,weights))
            p = probs.argmax(axis=1)
            candidates[f"ensemble_{ensemble_no}"] = {"members":members,"weights":weights,
                **score(val.label,p),"macro_f1_full_precision":float(f1_score(val.label,p,average="macro"))}
    probs = sum(np.load(OUTPUT / "cache" / f"val_proba_{n}.npy") for n in top)/3
    p = probs.argmax(axis=1)
    candidates["ensemble_equal_top3"] = {"members":top,"weights":[1/3]*3,
        **score(val.label,p),"macro_f1_full_precision":float(f1_score(val.label,p,average="macro"))}
    winner = max(candidates,key=lambda n:(candidates[n]["macro_f1_full_precision"],-len(candidates[n]["members"])))
    selected = {"name":winner,**candidates[winner],"signature":signature,
                "selected_on":"official val targets only",
                "configs":{n:results["models"][n]["config"] for n in candidates[winner]["members"]}}
    (OUTPUT / "selection.json").write_text(json.dumps(selected,indent=2))
    (OUTPUT / "all_validation_candidates.json").write_text(json.dumps(candidates,indent=2))
    rows = [{"model":name,"split":"val","macro_f1":rec["macro_f1"],"qwk":rec["qwk"],
             "accuracy":rec["accuracy"],"members":" + ".join(rec["members"]),
             "weights":str(rec["weights"])} for name,rec in candidates.items()]
    pd.DataFrame(rows).sort_values("macro_f1",ascending=False).to_csv(OUTPUT/"comparison_validation.csv",index=False)
    print("SELECTED",json.dumps(selected,indent=2),flush=True)


if __name__ == "__main__":
    main()
