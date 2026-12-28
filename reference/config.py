"""Model and hardware configuration for Janus-Pro-1B."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JanusConfig:
    # Janus-Pro-1B language configuration
    num_hidden_layers: int = 24
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 128
    vocab_size: int = 102400
    max_position_embeddings: int = 16384
    rms_norm_eps: float = 1.0e-6

    # Janus vision and image generation configuration
    image_size: int = 384
    patch_size: int = 16
    vision_width: int = 1024
    vision_layers: int = 24
    vision_heads: int = 16
    vision_head_dim: int = 64
    image_token_count: int = 576
    image_token_size: int = 16384
    image_token_embed_dim: int = 8

    # Runtime limits.  Prompt and KV limits are deliberately independent.
    prompt_max: int = 256
    kv_max: int = 1024
    cfg_weight: float = 5.0
    temperature: float = 1.0

    @property
    def vision_grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def vision_token_count(self) -> int:
        return self.vision_grid * self.vision_grid

    @property
    def kv_cache_bytes_per_branch(self) -> int:
        # K and V, FP16/BF16 storage, two bytes per element.
        return (
            self.num_hidden_layers
            * 2
            * self.kv_max
            * self.hidden_size
            * 2
        )

    def validate(self) -> None:
        checks = {
            "hidden_size=heads*head_dim":
            self.hidden_size == self.num_attention_heads * self.head_dim,
            "vision_width=heads*vision_head_dim":
            self.vision_width == self.vision_heads * self.vision_head_dim,
            "image_size%patch_size": self.image_size % self.patch_size == 0,
            "image_token_count=grid^2":
            self.image_token_count == self.vision_token_count,
            "kv_max>=prompt_max": self.kv_max >= self.prompt_max,
            "intermediate_size%128": self.intermediate_size % 128 == 0,
            "hidden_size%128": self.hidden_size % 128 == 0,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError("invalid JanusConfig: " + ", ".join(bad))


DEFAULT_CONFIG = JanusConfig()
DEFAULT_CONFIG.validate()
