"""NumPy operator goldens used by dry-run and future host fallbacks."""

from __future__ import annotations

from typing import Optional

import numpy as np


F16 = np.float16
F32 = np.float32


def as_f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(F32, copy=False)


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (as_f32(a) + as_f32(b)).astype(F16)


def sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (as_f32(a) - as_f32(b)).astype(F16)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (as_f32(a) * as_f32(b)).astype(F16)


def mul_scalar(a: np.ndarray, scalar: float) -> np.ndarray:
    return (as_f32(a) * np.float32(scalar)).astype(F16)


def reduce_mean_square(x: np.ndarray, eps: float) -> np.ndarray:
    xf = as_f32(x)
    return (np.mean(xf * xf, axis=-1, keepdims=True) + eps).astype(F16)


def rsqrt(x: np.ndarray) -> np.ndarray:
    return (1.0 / np.sqrt(as_f32(x))).astype(F16)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return mul(mul(x, rsqrt(reduce_mean_square(x, eps))), weight)


def layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray,
              eps: float = 1.0e-6) -> np.ndarray:
    xf = as_f32(x)
    mean = np.mean(xf, axis=-1, keepdims=True)
    var = np.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) / np.sqrt(var + eps)
    return (y * as_f32(weight) + as_f32(bias)).astype(F16)


def rotate_half(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    if d % 2:
        raise ValueError("RoPE head dimension must be even")
    half = d // 2
    return np.concatenate([-as_f32(x[..., half:]), as_f32(x[..., :half])],
                          axis=-1).astype(F16)


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    return add(mul(x, cos), mul(rotate_half(x), sin))


def silu(x: np.ndarray) -> np.ndarray:
    xf = as_f32(x)
    return (xf / (1.0 + np.exp(-xf))).astype(F16)


def gelu(x: np.ndarray) -> np.ndarray:
    # Tanh approximation keeps the dry-run dependency-free.  The FPGA
    # implementation can replace this with the project-wide GELU LUT/polynomial.
    xf = as_f32(x)
    c = np.float32(np.sqrt(2.0 / np.pi))
    return (0.5 * xf * (1.0 + np.tanh(c * (xf + 0.044715 * xf ** 3)))).astype(F16)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xf = as_f32(x)
    xf = xf - np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(F16)


def matmul_nt(x: np.ndarray, weight_nt: np.ndarray) -> np.ndarray:
    """Dense x @ W^T.  W is stored as [N,K], like GPLPU LM Head."""
    return (as_f32(x) @ as_f32(weight_nt).T).astype(F16)


def matmul_qk(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Q/K shapes [B,S,H,D], output [B,H,Sq,Sk]."""
    qh = as_f32(q).transpose(0, 2, 1, 3)
    kh = as_f32(k).transpose(0, 2, 1, 3)
    scale = np.float32(q.shape[-1] ** -0.5)
    return (qh @ kh.transpose(0, 1, 3, 2) * scale).astype(F16)


def matmul_xv(scores: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Scores [B,H,Sq,Sk], V [B,Sk,H,D], output [B,Sq,H,D]."""
    vh = as_f32(v).transpose(0, 2, 1, 3)
    out = as_f32(scores) @ vh
    return out.transpose(0, 2, 1, 3).astype(F16)


def cfg_combine(logit_cond: np.ndarray, logit_uncond: np.ndarray,
                cfg_weight: float) -> np.ndarray:
    return (as_f32(logit_uncond) + cfg_weight *
            (as_f32(logit_cond) - as_f32(logit_uncond))).astype(F32)


def sample_categorical(logits: np.ndarray, temperature: float,
                       rng: np.random.Generator) -> np.ndarray:
    if temperature <= 0:
        return np.argmax(logits, axis=-1).astype(np.int32)
    probs = softmax(as_f32(logits) / np.float32(temperature)).astype(F32)
    result = [rng.choice(probs.shape[-1], p=row) for row in probs.reshape(-1, probs.shape[-1])]
    return np.asarray(result, dtype=np.int32).reshape(probs.shape[:-1])


def gather_rows(table: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.asarray(table)[np.asarray(indices, dtype=np.int64)]


def nearest_upsample_2x(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=-2), 2, axis=-1)
