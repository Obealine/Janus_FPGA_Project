"""Dependency-free framework checker used on a machine without ML packages."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference.config import DEFAULT_CONFIG
from reference.iq_map import build_specs, check_specs
from reference.runtime import JanusRuntime


def main() -> int:
    cfg = DEFAULT_CONFIG
    cfg.validate()
    specs = build_specs(cfg)
    errors = check_specs(specs)
    if errors:
        print("FAIL: IQ contracts")
        for error in errors:
            print("  ", error)
        return 1
    runtime = JanusRuntime(cfg)
    t2i = runtime.text_to_image([1, 2, 3], seed=7, image_tokens=4)
    assert t2i.image_token_ids.shape == (1, 4)
    assert t2i.image.shape == (1, 3, 384, 384)
    assert t2i.cond_cache_length == 3 + 4
    image = np.zeros((3, 384, 384), dtype=np.uint8)
    i2t = runtime.image_to_text(image, [1, 2])
    assert i2t.vision_tokens_shape == (1, 576, 1024)
    print(f"PASS: {len(specs)} IQ contracts")
    print("PASS: text-to-image dry-run", t2i.image_token_ids.shape,
          t2i.image.shape)
    print("PASS: image-to-text dry-run", i2t.vision_tokens_shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
