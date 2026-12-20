"""Recreate a prediction CSV from the saved final model, without scoring labels."""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd

from lab1.data import DEFAULT_DATA, OUTPUT, load_frame, partitions
from lab1.embed import load_embeddings
from lab1.models import predict_proba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--model", default=OUTPUT/"final_model.joblib")
    parser.add_argument("--split", choices=["val","test"], default="test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    artifact = joblib.load(args.model)
    frame,_,_ = load_frame(args.data)
    _,val,test = partitions(frame,args.data)
    sample = val if args.split == "val" else test
    embeddings = None
    if any(b["config"]["kind"].startswith("embedding") for b in artifact["members"]):
        all_vectors = load_embeddings(frame)
        positions = pd.Series(np.arange(len(frame)),index=pd.MultiIndex.from_frame(frame[["author","post"]]))
        indices = positions.loc[pd.MultiIndex.from_frame(sample[["author","post"]])].to_numpy()
        embeddings = np.asarray(all_vectors[indices])
    probabilities = sum(w*predict_proba(b,sample,embeddings)
        for b,w in zip(artifact["members"],artifact["selection"]["weights"]))
    sample[["author","post"]].assign(label=probabilities.argmax(axis=1)).to_csv(args.output,index=False)
    print(f"wrote {len(sample)} predictions to {args.output}; labels were not scored")


if __name__ == "__main__":
    main()
