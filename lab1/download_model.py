"""Download only pinned public model weights, never dataset or remote inference."""

from huggingface_hub import snapshot_download

from lab1.data import OUTPUT

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


if __name__ == "__main__":
    print(snapshot_download(MODEL, revision=REVISION, cache_dir=str(OUTPUT / "hf_cache"),
        allow_patterns=["*.json", "*.txt", "*.safetensors", "1_Pooling/*"]))
