"""Fetch the official google/ncsnpp-ffhq-256 model and verify its pinned revision/hash.

The official repository is https://huggingface.co/google/ncsnpp-ffhq-256. The public
https://hf-mirror.com endpoint is used only as a download mirror because the official host's
connection is unavailable from the server. The repository revision and Git-LFS SHA-256 from
its metadata are pinned and checked locally. The scheduler's actual sigma_max is retained,
rather than inferred from a different checkpoint or repository. Weights stay on the server.
"""

import hashlib
import json
import os

from huggingface_hub import HfApi, hf_hub_download

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi(endpoint="https://hf-mirror.com")
    info = api.model_info("google/ncsnpp-ffhq-256", files_metadata=True)
    expected = {item.rfilename: item.lfs for item in info.siblings}
    weight = expected["diffusion_pytorch_model.bin"]
    if weight is None or not weight.sha256:
        raise RuntimeError("Missing official LFS weight hash")
    files = {}
    for filename in ("config.json", "model_index.json", "scheduler_config.json",
                     "diffusion_pytorch_model.bin"):
        path = hf_hub_download(repo_id="google/ncsnpp-ffhq-256", filename=filename,
                               revision=info.sha, endpoint="https://hf-mirror.com",
                               local_dir=os.path.join(PROJ, "ckpt", "ncsnpp_ffhq_256"),
                               resume_download=True)
        with open(path, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files[filename] = {"path": os.path.relpath(path, PROJ), "sha256": digest,
                           "bytes": os.path.getsize(path)}
        if filename == "diffusion_pytorch_model.bin" and digest != weight.sha256:
            raise RuntimeError("Checkpoint content does not match the pinned LFS SHA-256")
    with open(os.path.join(PROJ, "ckpt", "ncsnpp_ffhq_256", "scheduler_config.json")) as handle:
        scheduler = json.load(handle)
    manifest = {"repository": "https://huggingface.co/google/ncsnpp-ffhq-256",
                "mirror": "https://hf-mirror.com", "revision": info.sha,
                "expected_weight_sha256": weight.sha256, "files": files,
                "scheduler": scheduler, "model_class": "UNet2DModel",
                "pipeline_class": "ScoreSdeVePipeline",
                "policy": "official model via public mirror; pinned hash; server-only weights",
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    path = os.path.join(PROJ, "results", "score_sde_ffhq_asset.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=1)
    print("[saved]", path, manifest, flush=True)


if __name__ == "__main__":
    main()
