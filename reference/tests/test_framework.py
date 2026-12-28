"""Simple test module.  It uses only NumPy and the standard library."""

from __future__ import annotations

import numpy as np

from Janus_demo.config import DEFAULT_CONFIG
from Janus_demo.iq_map import build_specs, check_specs
from Janus_demo.runtime import JanusRuntime


def test_config_and_specs():
    DEFAULT_CONFIG.validate()
    assert not check_specs(build_specs(DEFAULT_CONFIG))


def test_dry_run_paths():
    rt = JanusRuntime(DEFAULT_CONFIG)
    out = rt.text_to_image([1, 2, 3], image_tokens=4)
    assert out.image_token_ids.shape == (1, 4)
    assert out.image.shape == (1, 3, 384, 384)
    img = np.zeros((3, 384, 384), dtype=np.uint8)
    text = rt.image_to_text(img, [1, 2])
    assert text.vision_tokens_shape == (1, 576, 1024)
