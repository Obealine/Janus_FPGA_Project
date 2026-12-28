"""Janus runtime scheduler with CPU dry-run and replaceable FPGA backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backends import LanguageBackend, MockLanguageBackend
from .components import (GenerationAligner, GenerationHead, SiglipEncoder,
                         TokenEmbedder, VisionAligner, VqDecoder)
from .config import JanusConfig, DEFAULT_CONFIG
from .ops import cfg_combine, sample_categorical


@dataclass
class TextToImageResult:
    image_token_ids: np.ndarray
    image: np.ndarray
    cond_cache_length: int
    uncond_cache_length: int


@dataclass
class ImageToTextResult:
    token_ids: np.ndarray
    vision_tokens_shape: tuple[int, ...]


class JanusRuntime:
    def __init__(self, cfg: JanusConfig = DEFAULT_CONFIG,
                 language_backend: Optional[LanguageBackend] = None,
                 generation_head: Optional[GenerationHead] = None,
                 image_embedder: Optional[TokenEmbedder] = None,
                 generation_aligner: Optional[GenerationAligner] = None,
                 siglip: Optional[SiglipEncoder] = None,
                 vision_aligner: Optional[VisionAligner] = None,
                 vq_decoder: Optional[VqDecoder] = None):
        cfg.validate()
        self.cfg = cfg
        self.language = language_backend or MockLanguageBackend(cfg)
        self.generation_head = generation_head or GenerationHead(cfg)
        self.image_embedder = image_embedder or TokenEmbedder(cfg)
        self.generation_aligner = generation_aligner or GenerationAligner(cfg)
        self.siglip = siglip or SiglipEncoder(cfg)
        self.vision_aligner = vision_aligner or VisionAligner(cfg)
        self.vq_decoder = vq_decoder or VqDecoder(cfg)

    @staticmethod
    def _ids(values) -> np.ndarray:
        ids = np.asarray(values, dtype=np.int32).reshape(1, -1)
        return ids

    def text_to_image(self, prompt_ids, *, seed: int = 0,
                      image_tokens: Optional[int] = None,
                      cfg_weight: Optional[float] = None,
                      temperature: Optional[float] = None) -> TextToImageResult:
        """Run the receiver path.  CPU postprocessing is intentional in phase 1."""
        count = self.cfg.image_token_count if image_tokens is None else int(image_tokens)
        if count <= 0 or count > self.cfg.image_token_count:
            raise ValueError("image_tokens must be in [1,image_token_count]")
        cond = self._ids(prompt_ids)
        if cond.shape[1] > self.cfg.prompt_max:
            raise ValueError("prompt exceeds prompt_max")
        # The unconditioned branch is represented by zero/pad IDs in dry-run.
        uncond = np.zeros_like(cond)
        self.language.reset()
        self.language.prefill("cond", cond)
        self.language.prefill("uncond", uncond)
        rng = np.random.default_rng(seed)
        cfg_w = self.cfg.cfg_weight if cfg_weight is None else float(cfg_weight)
        temp = self.cfg.temperature if temperature is None else float(temperature)
        ids = np.zeros((1, self.cfg.image_token_count), dtype=np.int32)
        next_cond = np.zeros((1, 1, self.cfg.hidden_size), dtype=np.float16)
        next_uncond = np.zeros_like(next_cond)
        for step in range(count):
            h_cond = self.language.decode("cond", next_cond)
            h_uncond = self.language.decode("uncond", next_uncond)
            logits_cond = self.generation_head.logits(h_cond[:, -1, :])
            logits_uncond = self.generation_head.logits(h_uncond[:, -1, :])
            logits = cfg_combine(logits_cond, logits_uncond, cfg_w)
            token = sample_categorical(logits, temp, rng).reshape(1)
            ids[0, step] = token[0]
            token_embed = self.image_embedder.embed(token.reshape(1, 1))
            aligned = self.generation_aligner.forward(token_embed)
            next_cond = aligned.astype(np.float16)
            next_uncond = aligned.astype(np.float16)
        image = self.vq_decoder.decode(ids)
        return TextToImageResult(
            image_token_ids=ids[:, :count],
            image=image,
            cond_cache_length=getattr(self.language.cache["cond"], "length", -1),
            uncond_cache_length=getattr(self.language.cache["uncond"], "length", -1),
        )

    def image_to_text(self, image: np.ndarray, prompt_ids=()) -> ImageToTextResult:
        """Run the sender-side shape path.

        Token decoding is deliberately left to the caller because a tokenizer
        is part of Transformers, which is optional in this dependency-free
        framework.
        """
        image_arr = np.asarray(image)
        if image_arr.ndim == 3:
            image_arr = image_arr[None, ...]
        vision = self.siglip.encode(image_arr)
        aligned = self.vision_aligner.forward(vision)
        ids = self._ids(prompt_ids)
        self.language.reset()
        hidden = self.language.prefill("text", ids, image_embeds=aligned)
        logits = self.language.lm_logits(hidden[:, -1, :])
        token = np.argmax(logits, axis=-1).astype(np.int32)
        return ImageToTextResult(token_ids=token,
                                 vision_tokens_shape=tuple(vision.shape))
