"""Dependency-free component interfaces for Janus image generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import JanusConfig, DEFAULT_CONFIG
from .ops import gelu


class TokenEmbedder:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def embed(self, token_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= self.cfg.image_token_size):
            raise ValueError("image token id out of range")
        # Placeholder table.  Replace with the loaded Janus gen_embed weight.
        return np.zeros(ids.shape + (self.cfg.image_token_embed_dim,), dtype=np.float16)


class GenerationHead:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def logits(self, hidden: np.ndarray) -> np.ndarray:
        h = np.asarray(hidden)
        if h.shape[-1] != self.cfg.hidden_size:
            raise ValueError("generation head hidden size mismatch")
        # Placeholder.  Real implementation loads two Linear weights.
        return np.zeros(h.shape[:-1] + (self.cfg.image_token_size,), dtype=np.float32)


class GenerationAligner:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def forward(self, image_embed: np.ndarray) -> np.ndarray:
        x = np.asarray(image_embed)
        if x.shape[-1] != self.cfg.image_token_embed_dim:
            raise ValueError("generation aligner input mismatch")
        # Placeholder shape path for 8 -> 2048 -> GELU -> 2048.
        return np.zeros(x.shape[:-1] + (self.cfg.hidden_size,), dtype=np.float16)


class SiglipEncoder:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def encode(self, image: np.ndarray) -> np.ndarray:
        x = np.asarray(image)
        expected = (3, self.cfg.image_size, self.cfg.image_size)
        if x.shape[-3:] != expected:
            raise ValueError(f"image must end in shape {expected}, got {x.shape}")
        batch = x.shape[0] if x.ndim == 4 else 1
        return np.zeros((batch, self.cfg.vision_token_count,
                         self.cfg.vision_width), dtype=np.float16)


class VisionAligner:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def forward(self, vision_tokens: np.ndarray) -> np.ndarray:
        x = np.asarray(vision_tokens)
        if x.shape[-1] != self.cfg.vision_width:
            raise ValueError("vision aligner input mismatch")
        return np.zeros(x.shape[:-1] + (self.cfg.hidden_size,), dtype=np.float16)


class VqDecoder:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def decode(self, image_token_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(image_token_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[1] != self.cfg.image_token_count:
            raise ValueError("image token array must be [B,576]")
        if np.any(ids < 0) or np.any(ids >= self.cfg.image_token_size):
            raise ValueError("image token id out of range")
        # Placeholder output.  Replace with VQ-16 codebook and decoder weights.
        return np.zeros((ids.shape[0], 3, self.cfg.image_size, self.cfg.image_size),
                        dtype=np.uint8)
