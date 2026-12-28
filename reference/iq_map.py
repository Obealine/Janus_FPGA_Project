"""Janus IQ contracts derived from GPLPU1.0's iq_map.py.

This file describes shapes only.  It does not require a U280, an IQ directory,
or a device driver.  A future IQ generator can use these contracts as its
single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .config import JanusConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class OpSpec:
    phase: str
    name: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    backend: str
    notes: str = ""


def _t(name: str, shape: tuple[int, ...], dtype: str = "f16") -> TensorSpec:
    return TensorSpec(name, shape, dtype)


def build_specs(cfg: JanusConfig = DEFAULT_CONFIG) -> tuple[OpSpec, ...]:
    cfg.validate()
    h, f, heads, d = (cfg.hidden_size, cfg.intermediate_size,
                       cfg.num_attention_heads, cfg.head_dim)
    kv = cfg.kv_max
    specs: list[OpSpec] = []
    for phase, seq, key_len in (("prefill", cfg.prompt_max, cfg.prompt_max),
                                ("decode", 1, kv)):
        x = (1, seq, h)
        qkv = (1, seq, heads, d)
        score = (1, heads, seq, key_len)
        specs.extend([
            OpSpec(phase, "reduce_mean_square", (_t("x", x),),
                   (_t("ms", (1, seq, 1)),), "board"),
            OpSpec(phase, "rsqrt", (_t("ms", (1, seq, 1)),),
                   (_t("r", (1, seq, 1)),), "board"),
            OpSpec(phase, "rmsnorm_mul_rsqrt",
                   (_t("x", x), _t("r", (1, seq, 1))),
                   (_t("y", x),), "board"),
            OpSpec(phase, "rmsnorm_mul_weight",
                   (_t("x", x), _t("weight", (1, 1, h))),
                   (_t("y", x),), "board"),
            OpSpec(phase, "matmul_w4_qkvo",
                   (_t("x", x), _t("w_q", (h, h // 2), "u4"),
                    _t("scale", (h, h // 128)),
                    _t("zp", (h, (h // 128) // 2), "u4")),
                   (_t("y", x),), "board"),
            OpSpec(phase, "rotate_half", (_t("x", qkv),),
                   (_t("y", qkv),), "board"),
            OpSpec(phase, "rope_mul_cos",
                   (_t("x", qkv), _t("cos", (1, seq, 1, d))),
                   (_t("y", qkv),), "board"),
            OpSpec(phase, "matmul_qk",
                   (_t("q", qkv), _t("k", (1, key_len, heads, d))),
                   (_t("scores", score),), "host",
                   "Use a non-causal variant for SigLIP."),
            OpSpec(phase, "add_mask",
                   (_t("scores", score), _t("mask", (1, 1, seq, key_len))),
                   (_t("masked", score),), "host"),
            OpSpec(phase, "softmax", (_t("x", score),),
                   (_t("y", score),), "host"),
            OpSpec(phase, "matmul_xv",
                   (_t("scores", score), _t("v", (1, key_len, heads, d))),
                   (_t("ctx", qkv),), "host"),
            OpSpec(phase, "add_residual",
                   (_t("a", x), _t("b", x)), (_t("y", x),), "board"),
            OpSpec(phase, "matmul_w4_gate_up",
                   (_t("x", x), _t("w_q", (f, h // 2), "u4"),
                    _t("scale", (f, h // 128)),
                    _t("zp", (f, (h // 128) // 2), "u4")),
                   (_t("y", (1, seq, f)),), "board"),
            OpSpec(phase, "silu", (_t("x", (1, seq, f)),),
                   (_t("y", (1, seq, f)),), "host"),
            OpSpec(phase, "mul_gate", (_t("a", (1, seq, f)),
                                       _t("b", (1, seq, f))),
                   (_t("y", (1, seq, f)),), "board"),
            OpSpec(phase, "matmul_w4_down",
                   (_t("x", (1, seq, f)), _t("w_q", (h, f // 2), "u4"),
                    _t("scale", (h, f // 128)),
                    _t("zp", (h, (f // 128) // 2), "u4")),
                   (_t("y", x),), "board"),
        ])
    specs.extend([
        OpSpec("common", "gen_head_fc1", (_t("x", (1, h)),),
               (_t("y", (1, h)),), "host"),
        OpSpec("common", "gen_head_fc2", (_t("x", (1, h)),),
               (_t("y", (1, cfg.image_token_size)),), "host"),
        OpSpec("common", "gen_embed", (_t("ids", (1, 1), "i32"),),
               (_t("y", (1, cfg.image_token_embed_dim)),), "host"),
        OpSpec("common", "gen_aligner_fc1",
               (_t("x", (1, cfg.image_token_embed_dim)),),
               (_t("y", (1, h)),), "host"),
        OpSpec("common", "gen_aligner_fc2", (_t("x", (1, h)),),
               (_t("y", (1, h)),), "host"),
        OpSpec("common", "siglip_patch_embed",
               (_t("image", (1, 3, cfg.image_size, cfg.image_size)),),
               (_t("tokens", (1, cfg.vision_token_count, cfg.vision_width)),),
               "host", "Conv2D or im2col+GEMM"),
        OpSpec("common", "siglip_layernorm",
               (_t("x", (1, cfg.vision_token_count, cfg.vision_width)),),
               (_t("y", (1, cfg.vision_token_count, cfg.vision_width)),),
               "host"),
        OpSpec("common", "siglip_gelu",
               (_t("x", (1, cfg.vision_token_count, 4096)),),
               (_t("y", (1, cfg.vision_token_count, 4096)),), "host"),
        OpSpec("common", "vq_codebook_gather",
               (_t("ids", (1, cfg.image_token_count), "i32"),),
               (_t("z", (1, cfg.image_token_embed_dim,
                         cfg.vision_grid, cfg.vision_grid)),), "host"),
        OpSpec("common", "vq_conv2d_3x3", (_t("x", (1, 128, 384, 384)),),
               (_t("y", (1, 128, 384, 384)),), "host"),
        OpSpec("common", "vq_groupnorm32", (_t("x", (1, 128, 384, 384)),),
               (_t("y", (1, 128, 384, 384)),), "host"),
        OpSpec("common", "vq_upsample_nearest2x",
               (_t("x", (1, 128, 192, 192)),),
               (_t("y", (1, 128, 384, 384)),), "host"),
    ])
    return tuple(specs)


def check_specs(specs: Iterable[OpSpec]) -> list[str]:
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for spec in specs:
        key = (spec.phase, spec.name)
        if key in seen:
            errors.append(f"duplicate spec {key}")
        seen.add(key)
        if not spec.inputs or not spec.outputs:
            errors.append(f"empty IO list {key}")
        for tensor in (*spec.inputs, *spec.outputs):
            if any(int(dim) <= 0 for dim in tensor.shape):
                errors.append(f"non-positive shape {key}/{tensor.name}")
    return errors
