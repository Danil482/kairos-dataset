"""One final test evaluation after selection.json has been written on val."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from kairos.metrics import score
from lab1.data import DEFAULT_DATA, OUTPUT, digest, load_frame, partitions
from lab1.embed import load_embeddings
from lab1.models import predict_proba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args()
    final_path = OUTPUT / "final_test.json"
    if final_path.exists():
        raise SystemExit("Final test evaluation already exists. No further test-guided selection is allowed.")
    selected_path = OUTPUT / "selection.json"
    selected = json.loads(selected_path.read_text())
    frame, _, signature = load_frame(args.data)
    assert selected["signature"] == signature
    _, _, test = partitions(frame, args.data)
    need_vectors = any(c["kind"].startswith("embedding") for c in selected["configs"].values())
    embedding = None
    if need_vectors:
        vectors = load_embeddings(frame)
        positions = pd.Series(np.arange(len(frame)), index=pd.MultiIndex.from_frame(frame[["author","post"]]))
        embedding = np.asarray(vectors[positions.loc[pd.MultiIndex.from_frame(test[["author","post"]])].to_numpy()])
    bundles = []
    probabilities = np.zeros((len(test),3))
    model_hashes = {}
    for name,weight in zip(selected["members"],selected["weights"]):
        path = OUTPUT / "models" / f"{name}.joblib"
        model_hashes[name] = digest(path)
        bundle = joblib.load(path)
        assert bundle["config"] == selected["configs"][name]
        probabilities += weight * predict_proba(bundle,test,embedding)
        bundles.append(bundle)
    predicted = probabilities.argmax(axis=1)
    result = test[["author","post"]].assign(label=predicted)
    target_keys = set(map(tuple,test[["author","post"]].to_numpy()))
    assert len(result) == 409 and not result.duplicated(["author","post"]).any()
    assert set(map(tuple,result[["author","post"]].to_numpy())) == target_keys
    destination = OUTPUT / "predictions_test.csv"
    result.to_csv(destination,index=False)
    np.save(OUTPUT/"test_probabilities.npy",probabilities)
    joblib.dump({"selection":selected,"members":bundles},OUTPUT/"final_model.joblib",compress=3)
    y = test.label.to_numpy()
    baseline_bundle = joblib.load(OUTPUT / "models" / "baseline.joblib")
    baseline = predict_proba(baseline_bundle,test).argmax(axis=1)
    # One target per author: row bootstrap here is also an author bootstrap.
    random = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        indices = random.integers(0,len(y),len(y))
        differences.append(f1_score(y[indices],predicted[indices],labels=[0,1,2],average="macro",zero_division=0)
            - f1_score(y[indices],baseline[indices],labels=[0,1,2],average="macro",zero_division=0))
    final = {"model":selected["name"],"selected_on":"val only", "n_test":len(test),
        "selection_sha256":digest(selected_path),"model_sha256":model_hashes,
        "predictions_sha256":digest(destination),"signature":signature,
        "metrics":score(y,predicted),"baseline_same_test":score(y,baseline),
        "macro_f1_delta":float(f1_score(y,predicted,average="macro")-f1_score(y,baseline,average="macro")),
        "macro_f1_delta_author_bootstrap_95_ci":np.quantile(differences,[.025,.975]).tolist(),
        "bootstrap_samples":2000,
        "class_counts":np.bincount(y,minlength=3).tolist(),
        "predicted_counts":np.bincount(predicted,minlength=3).tolist(),
        "f1_by_class":dict(zip(["below","typical","above"],f1_score(y,predicted,labels=[0,1,2],average=None).tolist())),
        "confusion_matrix":confusion_matrix(y,predicted,labels=[0,1,2]).tolist()}
    final_path.write_text(json.dumps(final,indent=2))
    print(json.dumps(final,indent=2))


if __name__ == "__main__":
    main()
