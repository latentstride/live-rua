"""Resume pinned snapshots on Drive and stage verified files on local disk."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from config import GDINO, LORA, MONITOR, PLANNER, SAM, SAM2, Model
from manifest import load_json

MERGED_MONITOR = "JoyAI-VL-8B-LiveRUA-Merged"


class SamAccessError(RuntimeError):
    pass


def sam_access(token: str | None) -> None:
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import HfHubHTTPError

    try:
        get_hf_file_metadata(hf_hub_url(SAM.repo, "sam3.pt", revision=SAM.revision), token=token or False)
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (401, 403):
            raise SamAccessError(
                f"SAM3 returned HTTP {status}. Request access at https://huggingface.co/facebook/sam3 "
                "from the approved account, enable HF_TOKEN in Colab Secrets, or explicitly select the CPU "
                "fallback using a separate run ID."
            ) from None
        raise


def select_backend(requested: str, fallback_on_denied: bool, token: str | None) -> str:
    if requested in ("fallback", "cpu_fallback", "open_vocab_gdino_sam2"):
        return requested
    try:
        sam_access(token)
    except SamAccessError as exc:
        if requested == "auto":
            print("Native SAM3 authorization denied. Using public Grounding DINO + SAM 2.1.", flush=True)
            return "open_vocab_gdino_sam2"
        if not fallback_on_denied:
            raise
        print(f"{exc} Using the explicitly authorized diagnostic fallback.", flush=True)
        return "fallback"
    return "sam3"


def _sized(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def stage_snapshot(model: Model, drive: Path, local: Path, token: str | bool) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(model.repo, revision=model.revision, files_metadata=True, token=token)
    if info.sha != model.revision:
        raise ValueError(f"unexpected revision for {model.repo}")
    files = {entry.rfilename: entry.size for entry in info.siblings
             if not model.files or entry.rfilename in model.files}
    if not files or (model.files and set(files) != set(model.files)) or any(size is None for size in files.values()):
        raise ValueError(f"incomplete snapshot inventory for {model.repo}")
    cache = drive / "checkpoints" / "hf" / model.repo / model.revision
    target = local / "models" / model.name
    for root in (cache, target):
        root.mkdir(parents=True, exist_ok=True)
        missing = sum(size for name, size in files.items() if not _sized(root / name, size))
        if missing and shutil.disk_usage(root).free < missing + 512 * 1024 ** 2:
            raise OSError(f"insufficient free space at {root} for {model.repo} ({missing:,} bytes pending)")
    if not all(_sized(cache / name, size) for name, size in files.items()):
        snapshot_download(model.repo, revision=model.revision, token=token, local_dir=cache,
                          allow_patterns=list(model.files) or None, max_workers=4)
    for name, size in files.items():
        if not _sized(cache / name, size):
            raise ValueError(f"Drive snapshot size mismatch: {model.repo}/{name}")
    subprocess.run(["rsync", "-rt", "--partial", "--exclude=/.cache/", f"{cache}/", f"{target}/"], check=True)
    for name, size in files.items():
        if not _sized(target / name, size):
            raise ValueError(f"local snapshot size mismatch: {model.repo}/{name}")
    return {"repo": model.repo, "revision": model.revision, "files": files, "bytes": sum(files.values())}


def stage_merged_monitor(drive: Path, work: Path) -> dict:
    cache = drive / "checkpoints/hf/merged" / MERGED_MONITOR
    receipt = load_json(cache / "liverua-merge-cache.json")
    identity = {"base_repo": MONITOR.repo, "base_revision": MONITOR.revision, "lora_repo": LORA.repo,
                "lora_revision": LORA.revision, "dtype": "bfloat16"}
    files = receipt["files"]
    if (receipt["identity"] != identity or not isinstance(files, dict) or "config.json" not in files
            or not any(name.endswith(".safetensors") for name in files)):
        raise ValueError("Merged Monitor cache does not match the pinned BF16 base and adapter")
    for name, size in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or type(size) is not int or size <= 0:
            raise ValueError("Invalid file entry in merged Monitor cache")
        if not _sized(cache / name, size):
            raise ValueError(f"Drive merged Monitor cache is incomplete: {name}")
    target = work / "models" / MERGED_MONITOR
    if not all(_sized(target / name, size) for name, size in files.items()):
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-rt", "--partial", f"{cache}/", f"{target}/"], check=True)
    if not all(_sized(target / name, size) for name, size in files.items()):
        raise ValueError("Local merged Monitor cache failed inventory validation")
    return {"identity": identity, "files": files, "bytes": sum(files.values())}


def prepare_models(drive: Path, work: Path, backend: str, *, planner_native: bool, monitor_native: bool,
                   token: str | None) -> dict:
    models = ([PLANNER] if planner_native else []) + ([MONITOR, LORA] if monitor_native else [])
    if backend == "open_vocab_gdino_sam2":
        models += [GDINO, SAM2]
    manifest = {model.name: stage_snapshot(model, drive, work, False) for model in models}
    if backend == "sam3":
        manifest[SAM.name] = stage_snapshot(SAM, drive, work, token or False)
    return manifest


def consume_token() -> str | None:
    return os.environ.pop("HF_TOKEN", None)
