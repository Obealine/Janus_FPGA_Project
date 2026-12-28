"""Janus-Pro-1B FPGA integration framework.

The package is intentionally dependency-light.  NumPy is used for the dry-run
and golden-shape path.  PyTorch, Transformers and the U280 driver are optional
backends and are not imported at module import time.
"""

from .config import JanusConfig
from .runtime import JanusRuntime, TextToImageResult, ImageToTextResult

__all__ = [
    "JanusConfig",
    "JanusRuntime",
    "TextToImageResult",
    "ImageToTextResult",
]
