"""Backend interfaces and dependency-free dry-run backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from .config import JanusConfig, DEFAULT_CONFIG


class LanguageBackend(Protocol):
    def reset(self) -> None: ...
    def prefill(self, branch: str, input_ids: np.ndarray,
                image_embeds: Optional[np.ndarray] = None) -> np.ndarray: ...
    def decode(self, branch: str, input_embed: np.ndarray) -> np.ndarray: ...
    def lm_logits(self, hidden: np.ndarray) -> np.ndarray: ...


@dataclass
class CacheState:
    length: int = 0


class MockLanguageBackend:
    """Shape-accurate backend for local checking without model dependencies."""

    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        cfg.validate()
        self.cfg = cfg
        self.cache = {"cond": CacheState(), "uncond": CacheState(), "text": CacheState()}

    def reset(self) -> None:
        for state in self.cache.values():
            state.length = 0

    def _hidden(self, branch: str, batch: int, seq: int, seed_value: int) -> np.ndarray:
        # A deterministic, small-magnitude signal makes dry-run outputs easy to
        # compare while avoiding a multi-gigabyte random model.
        branch_bias = {"cond": 0.01, "uncond": -0.01, "text": 0.0}.get(branch, 0.0)
        value = np.float16(branch_bias + (seed_value % 17) * 1.0e-4)
        return np.full((batch, seq, self.cfg.hidden_size), value, dtype=np.float16)

    def prefill(self, branch: str, input_ids: np.ndarray,
                image_embeds: Optional[np.ndarray] = None) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int32)
        if ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,S]")
        if ids.shape[1] > self.cfg.prompt_max:
            raise ValueError("prompt exceeds prompt_max")
        if image_embeds is not None and image_embeds.shape[-1] != self.cfg.hidden_size:
            raise ValueError("image embedding hidden size mismatch")
        state = self.cache[branch]
        state.length = ids.shape[1]
        return self._hidden(branch, ids.shape[0], ids.shape[1], int(ids.sum()))

    def decode(self, branch: str, input_embed: np.ndarray) -> np.ndarray:
        emb = np.asarray(input_embed)
        if emb.ndim == 2:
            emb = emb[:, None, :]
        if emb.shape[-1] != self.cfg.hidden_size or emb.shape[1] != 1:
            raise ValueError("decode input must be [B,1,hidden]")
        state = self.cache[branch]
        if state.length >= self.cfg.kv_max:
            raise RuntimeError(f"KV cache full for branch {branch}")
        state.length += 1
        return self._hidden(branch, emb.shape[0], 1, state.length)

    def lm_logits(self, hidden: np.ndarray) -> np.ndarray:
        batch = np.asarray(hidden).shape[0]
        return np.zeros((batch, self.cfg.vocab_size), dtype=np.float32)


class GplpuJanusBackend:
    """Integration point for GPLPU board runners.

    The current GPLPU runner is Llama2-specific and contains fixed physical
    layouts.  This class keeps the dependency optional and fails with a clear
    message until Janus IQ files and dimension-parameterized runners exist.
    """

    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG, runner=None):
        self.cfg = cfg
        self.runner = runner
        if runner is None:
            raise RuntimeError(
                "GplpuJanusBackend needs a Janus-aware runner. "
                "Generate Janus IQ files and pass a runner object explicitly."
            )

    def reset(self) -> None:
        self.runner.reset()

    def prefill(self, branch: str, input_ids: np.ndarray,
                image_embeds: Optional[np.ndarray] = None) -> np.ndarray:
        return self.runner.prefill(branch, input_ids, image_embeds)

    def decode(self, branch: str, input_embed: np.ndarray) -> np.ndarray:
        return self.runner.decode(branch, input_embed)

    def lm_logits(self, hidden: np.ndarray) -> np.ndarray:
        return self.runner.lm_logits(hidden)
