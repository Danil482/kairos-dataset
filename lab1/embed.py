"""Frozen local MiniLM vectors. Download weights separately; never remote inference."""

import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from lab1.data import DEFAULT_DATA, OUTPUT, load_frame


def load_embeddings(frame):
    meta = json.loads((OUTPUT / "cache" / "embeddings.json").read_text())
    if not meta["complete"]:
        raise RuntimeError("embeddings are not complete; run python -m lab1.embed")
    text_digest = hashlib.sha256("\0".join(frame.model_text.fillna("").tolist()).encode()).hexdigest()
    assert meta["key"]["text_digest"] == text_digest and meta["key"]["n_rows"] == len(frame)
    return np.load(OUTPUT / "cache" / "embeddings.npy", mmap_mode="r")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    frame, _, signature = load_frame(args.data)
    snapshots = sorted((OUTPUT / "hf_cache" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    if len(snapshots) != 1:
        raise RuntimeError("expected one downloaded, pinned MiniLM snapshot")
    model = SentenceTransformer(str(snapshots[0]), device=args.device, local_files_only=True)
    model.max_seq_length = 128
    text = frame.model_text.fillna("").tolist()
    text_digest = hashlib.sha256("\0".join(text).encode()).hexdigest()
    dest = OUTPUT / "cache" / "embeddings.npy"
    metapath = OUTPUT / "cache" / "embeddings.json"
    key = {"source": signature, "model": str(snapshots[0].name), "max_seq_length":128,
           "n_rows":len(frame), "text_digest":text_digest, "device":args.device}
    previous = json.loads(metapath.read_text()) if metapath.exists() else {}
    stable_keys = ("model", "max_seq_length", "n_rows", "text_digest", "device")
    if dest.exists() and previous.get("complete") and all(previous.get("key",{}).get(k) == key[k] for k in stable_keys):
        # A correction to numeric features need not re-encode identical text.
        previous["key"] = key
        metapath.write_text(json.dumps(previous,indent=2))
        print("frozen embedding cache already complete", flush=True)
        return
    start = previous.get("completed_rows", 0) if dest.exists() and previous.get("key") == key else 0
    vectors = np.lib.format.open_memmap(dest, mode="r+" if start else "w+", dtype="float32", shape=(len(frame),384))
    t0 = time.time()
    for lo in range(start, len(text), 2048):
        hi = min(lo+2048, len(text))
        vectors[lo:hi] = model.encode(text[lo:hi], batch_size=64,
               normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        vectors.flush()
        metapath.write_text(json.dumps({"key":key,"completed_rows":hi,"complete":hi==len(text)},indent=2))
        print(f"encoded {hi:,}/{len(text):,} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
