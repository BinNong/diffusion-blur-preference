"""Fetch the official continuous CIFAR NCSN++ checkpoint with resumable writes.

Source is the pretrained-checkpoint link in yang-song/score_sde_pytorch README:
https://github.com/yang-song/score_sde_pytorch
Folder: https://drive.google.com/drive/folders/1b0gy_LLgO_DaQBgoWXwlVnL_rcAUgREh
The public folder lists one file, checkpoint_24.pth (958.3 MB displayed). The direct public
file ID is recorded in this script; no credentials or private files are accessed. Model weights
remain on the server and are not included in the paper/code repository.
Optional process-local resolver arguments use only public DNS-over-HTTPS answers, preserve the
original hostname and TLS certificate verification, and never modify system DNS or disable
certificate checks. The earlier 198.18.x.x answers were reserved addresses and were not used.
"""

import argparse
import hashlib
import json
import os
import socket
import subprocess

import gdown

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE_ID = "1JInV8bPGy18QiIzZcS1iECGHCuXL6_Nz"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-ip", default=None)
    parser.add_argument("--usercontent-ip", default=None)
    args = parser.parse_args()
    resolutions = {"drive.google.com": args.drive_ip,
                   "drive.usercontent.google.com": args.usercontent_ip}
    if any(resolutions.values()):
        original_getaddrinfo = socket.getaddrinfo

        def resolved_getaddrinfo(host, port, family=0, kind=0, proto=0, flags=0):
            if resolutions.get(host):
                return original_getaddrinfo(resolutions[host], port, family, kind, proto, flags)
            return original_getaddrinfo(host, port, family, kind, proto, flags)

        socket.getaddrinfo = resolved_getaddrinfo
        print("[resolver] process-only public DNS fallback; hostname/TLS verification retained",
              resolutions, flush=True)
    output = os.path.join(PROJ, "ckpt", "score_sde_cifar10_ncsnpp_continuous",
                          "checkpoint_24.pth")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    path = gdown.download(id=FILE_ID, output=output, quiet=False, use_cookies=False,
                          resume=True, retries=20, timeout=(15, 90))
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    commit = subprocess.check_output(["git", "-C", os.path.join(PROJ, "code", "score_sde_pytorch"),
                                      "rev-parse", "HEAD"], text=True).strip()
    config_path = os.path.join(PROJ, "code", "score_sde_pytorch", "configs", "ve",
                               "cifar10_ncsnpp_continuous.py")
    with open(config_path, "rb") as handle:
        config_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {"source": "official yang-song score_sde_pytorch checkpoint folder",
                "repository": "https://github.com/yang-song/score_sde_pytorch",
                "commit": commit, "config_sha256": config_hash,
                "folder": "https://drive.google.com/drive/folders/1b0gy_LLgO_DaQBgoWXwlVnL_rcAUgREh",
                "file_id": FILE_ID, "local_path": os.path.relpath(path, PROJ),
                "bytes": os.path.getsize(path), "sha256": digest,
                "policy": "server-only checkpoint; not redistributed"}
    path = os.path.join(PROJ, "results", "score_sde_asset.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=1)
    print("[saved]", path, manifest, flush=True)


if __name__ == "__main__":
    main()
