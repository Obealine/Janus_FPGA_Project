"""Command-line dry-run for the Janus framework.

Examples from the workspace root:

    python reference/run_janus.py --mode text-to-image --image-tokens 4
    python reference/run_janus.py --mode image-to-text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from reference.config import DEFAULT_CONFIG
    from reference.iq_map import build_specs, check_specs
    from reference.runtime import JanusRuntime
else:
    from .config import DEFAULT_CONFIG
    from .iq_map import build_specs, check_specs
    from .runtime import JanusRuntime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("text-to-image", "image-to-text"),
                        default="text-to-image")
    parser.add_argument("--image-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    specs = build_specs(DEFAULT_CONFIG)
    errors = check_specs(specs)
    if errors:
        raise SystemExit("IQ contract errors: " + "; ".join(errors))
    runtime = JanusRuntime(DEFAULT_CONFIG)
    if args.mode == "text-to-image":
        result = runtime.text_to_image([1, 2, 3, 4], seed=args.seed,
                                       image_tokens=args.image_tokens)
        payload = {
            "mode": args.mode,
            "image_token_shape": list(result.image_token_ids.shape),
            "image_shape": list(result.image.shape),
            "cond_cache_length": result.cond_cache_length,
            "uncond_cache_length": result.uncond_cache_length,
        }
    else:
        image = np.zeros((3, DEFAULT_CONFIG.image_size,
                          DEFAULT_CONFIG.image_size), dtype=np.uint8)
        result = runtime.image_to_text(image, [1, 2, 3])
        payload = {
            "mode": args.mode,
            "token_shape": list(result.token_ids.shape),
            "vision_tokens_shape": list(result.vision_tokens_shape),
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
