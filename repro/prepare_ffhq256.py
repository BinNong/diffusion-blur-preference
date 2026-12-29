"""Prepare a pinned real-FFHQ 256 pool and a separate EDM-64 preprocessing arm.

Protocol fixed before model measurement: use the last 100 images of the first pinned
merkol/ffhq-256 shard, in original order, with no outcome-based selection. These are real FFHQ
training-distribution images, not a held-out test split and not EDM-generated samples. Native
256 input for the official Score-SDE VE model is [0,1]; a separate 64 Lanczos/[-1,1] arm is for
EDM only. Verify the pinned shard's LFS SHA-256 and record every raw-image hash and index.
"""

import hashlib
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARD = "data/train-00000-of-00015-991c06ed507bdb85.parquet"


def main():
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi(endpoint="https://hf-mirror.com")
    info = api.dataset_info("merkol/ffhq-256", files_metadata=True)
    expected = {item.rfilename: item.lfs for item in info.siblings}
    if expected[SHARD] is None:
        raise RuntimeError("Missing pinned FFHQ shard hash")
    path = hf_hub_download(repo_id="merkol/ffhq-256", repo_type="dataset", filename=SHARD,
                           revision=info.sha, endpoint="https://hf-mirror.com",
                           local_dir=os.path.join(PROJ, "data", "ffhq256"), resume_download=True)
    with open(path, "rb") as handle:
        shard_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if shard_hash != expected[SHARD].sha256:
        raise RuntimeError("FFHQ shard SHA-256 mismatch")
    table = pq.read_table(path)
    if table.num_rows < 100 or table.column_names != ["image"]:
        raise RuntimeError("Unexpected FFHQ table schema")
    selected = table.slice(table.num_rows - 100, 100).to_pylist()
    native, resized, records = [], [], []
    sheet = Image.new("RGB", (640, 640), "white")
    for position, row in enumerate(selected):
        shard_index = table.num_rows - 100 + position
        value = row["image"]
        raw = value.get("bytes") if isinstance(value, dict) else value
        if raw is None:
            raise RuntimeError("Expected embedded PNG bytes in the FFHQ shard")
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            if image.size != (256, 256):
                raise RuntimeError("FFHQ native resolution mismatch")
            array = np.asarray(image).copy()
            native.append(torch.from_numpy(array).permute(2, 0, 1).float() / 255.0)
            small = np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS)).copy()
            resized.append(torch.from_numpy(small).permute(2, 0, 1).float() / 127.5 - 1.0)
            sheet.paste(image.resize((64, 64), Image.Resampling.LANCZOS),
                        ((position % 10) * 64, (position // 10) * 64))
        records.append({"index": position, "shard_index": shard_index,
                        "source_path": value.get("path") if isinstance(value, dict) else None,
                        "raw_sha256": hashlib.sha256(raw).hexdigest()})
    native = torch.stack(native)
    resized = torch.stack(resized)
    if native.shape != (100, 3, 256, 256) or resized.shape != (100, 3, 64, 64):
        raise RuntimeError("Unexpected prepared tensor shape")
    if float(native.min()) < 0 or float(native.max()) > 1:
        raise RuntimeError("Native VE pixel range mismatch")
    if float(resized.min()) < -1 or float(resized.max()) > 1:
        raise RuntimeError("EDM pixel range mismatch")
    tensors = {}
    for name, tensor in (("ffhq256_real_pool.pt", native), ("ffhq64_real_pool.pt", resized)):
        path = os.path.join(PROJ, "data", name)
        torch.save(tensor, path)
        with open(path, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        tensors[name] = {"sha256": digest, "shape": list(tensor.shape)}
    manifest = {"source": "merkol/ffhq-256 repack of NVIDIA FFHQ 70k",
                "official_dataset_description": "https://github.com/NVlabs/ffhq-dataset",
                "mirror": "https://hf-mirror.com", "revision": info.sha,
                "shard": SHARD, "shard_sha256": shard_hash,
                "selection": "last 100 images of first shard in original order",
                "n": 100, "generated": False, "not_independent_holdout": True,
                "records": records, "tensors": tensors,
                "note": "Native [0,1] VE inputs; separate Lanczos [-1,1] EDM-64 arm; no restored images",
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    path = os.path.join(PROJ, "results", "ffhq256_real_manifest.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=1)
    sheet.save(os.path.join(PROJ, "results", "ffhq256_real_contact_sheet.png"))
    print("[saved]", path, tensors, flush=True)


if __name__ == "__main__":
    main()
