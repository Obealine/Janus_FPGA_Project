"""Checkpoint and quantization planning without loading heavyweight packages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import JanusConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    format: str
    has_awq_triplets: bool
    has_dense_pytorch: bool


@dataclass(frozen=True)
class WeightPlan:
    checkpoint: CheckpointInfo
    language_quantized: bool
    generation_head_quantized: bool
    vision_quantized: bool
    vq_quantized: bool
    group_size: int = 128


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    root = Path(path)
    if root.is_file():
        names = {root.name}
    elif root.is_dir():
        names = {p.name for p in root.iterdir() if p.is_file()}
    else:
        raise FileNotFoundError(root)
    has_awq = any(name.endswith(".qweight") or "qweight" in name for name in names)
    has_dense = any(name.endswith(".bin") or name.endswith(".safetensors")
                    for name in names)
    if has_awq:
        fmt = "awq"
    elif has_dense:
        fmt = "dense"
    else:
        fmt = "unknown"
    return CheckpointInfo(root, fmt, has_awq, has_dense)


def make_first_phase_plan(path: str | Path,
                          cfg: JanusConfig = DEFAULT_CONFIG) -> WeightPlan:
    cfg.validate()
    info = inspect_checkpoint(path)
    if info.format == "unknown":
        raise ValueError("checkpoint format is not recognized")
    # First phase keeps image-generation postprocessing on host.  The language
    # core is the only component that must match GPLPU's W4 path.
    return WeightPlan(
        checkpoint=info,
        language_quantized=info.format == "awq",
        generation_head_quantized=False,
        vision_quantized=False,
        vq_quantized=False,
    )
