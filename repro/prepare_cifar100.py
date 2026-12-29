"""Prepare a deterministic, class-balanced real CIFAR-10 test pool; no model samples.

Protocol fixed on 2026-11-17 before any model measurement. Use the official test_batch, select
its first ten images per class in original index order (100 total), with no outcome-based choice.
The 32x32 tensor is in [0,1] for the original continuous VE model (data.centered=False).
The separate 64x64 tensor uses Lanczos resizing and [-1,1] for the existing EDM protocol.
This is not a same-resolution or controlled-model comparison. Record raw indices, class counts,
raw-array hashes, tensor hashes and source archive metadata. No image restoration is applied.
"""

import hashlib
import json
import os

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import CIFAR10

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    source = os.path.join(PROJ, "data", "cifar-10")
    dataset = CIFAR10(root=source, train=False, download=False)
    if len(dataset) != 10000 or dataset.data.shape != (10000, 32, 32, 3):
        raise RuntimeError("Expected the official 10000-image CIFAR test_batch")
    selected = []
    for label in range(10):
        indices = [index for index, target in enumerate(dataset.targets) if target == label][:10]
        if len(indices) != 10:
            raise RuntimeError("Insufficient examples in class %d" % label)
        selected.extend(indices)
    if len(selected) != 100 or len(set(selected)) != 100:
        raise RuntimeError("Selection is not 100 distinct images")
    tensors32, tensors64, records = [], [], []
    sheet = Image.new("RGB", (640, 640), "white")
    for position, index in enumerate(selected):
        array = dataset.data[index]
        label = int(dataset.targets[index])
        raw_hash = hashlib.sha256(array.tobytes()).hexdigest()
        image = Image.fromarray(array, mode="RGB")
        value32 = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255.0
        value64 = torch.from_numpy(np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS)).copy())
        value64 = value64.permute(2, 0, 1).float() / 127.5 - 1.0
        tensors32.append(value32)
        tensors64.append(value64)
        records.append({"index": position, "raw_test_index": index, "label": label,
                        "class_name": dataset.classes[label], "raw_array_sha256": raw_hash})
        sheet.paste(image.resize((64, 64), Image.Resampling.NEAREST),
                    ((position % 10) * 64, (position // 10) * 64))
    tensor32 = torch.stack(tensors32)
    tensor64 = torch.stack(tensors64)
    if tensor32.shape != (100, 3, 32, 32) or tensor64.shape != (100, 3, 64, 64):
        raise RuntimeError("Unexpected prepared tensor shape")
    if float(tensor32.min()) < 0 or float(tensor32.max()) > 1:
        raise RuntimeError("VE input range mismatch")
    if float(tensor64.min()) < -1 or float(tensor64.max()) > 1:
        raise RuntimeError("EDM input range mismatch")
    paths = {}
    for name, tensor in (("cifar100_test_32.pt", tensor32), ("cifar100_test_64.pt", tensor64)):
        path = os.path.join(PROJ, "data", name)
        torch.save(tensor, path)
        with open(path, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        paths[name] = {"sha256": digest, "shape": list(tensor.shape)}
    provenance_path = os.path.join(PROJ, "results", "real_data_provenance.json")
    with open(provenance_path) as handle:
        source_manifest = json.load(handle)
    archive = source_manifest["sources"]["cifar-10-python.tar.gz"]
    manifest = {"source": "CIFAR-10 official test_batch", "generated": False,
                "selection": "first ten images per class in original test index order",
                "n": 100, "class_counts": {str(label): 10 for label in range(10)},
                "records": records, "tensors": paths, "source_archive": archive,
                "note": "Native VE [0,1] and separately resized EDM [-1,1]; not controlled resolution"}
    path = os.path.join(PROJ, "results", "cifar100_test_manifest.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=1)
    sheet.save(os.path.join(PROJ, "results", "cifar100_test_contact_sheet.png"))
    print("[saved]", path, paths, flush=True)


if __name__ == "__main__":
    main()
