"""Dependency-light checks for the final Janus package."""
from pathlib import Path
import re
import sys

PACKAGE = Path(__file__).resolve().parents[1]


def balanced(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    for left, right in (("{", "}"), ("(", ")"), ("[", "]")):
        depth = 0
        for char in text:
            if char == left:
                depth += 1
            elif char == right:
                depth -= 1
                if depth < 0:
                    return False
        if depth:
            return False
    return True


def main() -> int:
    errors = []
    required = [
        PACKAGE / "rtl" / "SMI" / "smi_top.v",
        PACKAGE / "rtl" / "SMC" / "SMC_ALL.sv",
        PACKAGE / "rtl" / "Top" / "janus_smi_smc_top.sv",
        PACKAGE / "rtl" / "janus_standalone.f",
        PACKAGE / "control" / "tvgen" / "Makefile",
        PACKAGE / "reference" / "config.py",
        PACKAGE / "docs" / "02_operator_research.md",
        PACKAGE / "docs" / "04_operator_comparison.md",
        PACKAGE / "configs" / "janus_pro_1b.json",
        PACKAGE / "control" / "tvgen" / "app" / "main.cpp",
        PACKAGE / "control" / "tvgen" / "app" / "tvgen_core.cpp",
        PACKAGE / "control" / "tvgen" / "app" / "tvgen_dynamic.cpp",
        PACKAGE / "control" / "tvgen" / "iq" / "iq_api.h",
        PACKAGE / "control" / "tvgen" / "iq" / "modules" / "ur_iq.cpp",
        PACKAGE / "control" / "tvgen" / "hal" / "aiacc_smi_iq.h",
        PACKAGE / "control" / "tvgen" / "op" / "matmul_f16" / "matmul_f16_op.cpp",
        PACKAGE / "control" / "tvgen" / "op" / "rsqrt" / "rsqrt_op.cpp",
        PACKAGE / "control" / "tvgen" / "op" / "softmax" / "softmax_op.cpp",
    ]
    for path in required:
        if not path.exists():
            errors.append(f"missing {path.relative_to(PACKAGE)}")

    filelist_path = PACKAGE / "rtl" / "janus_standalone.f"
    if filelist_path.exists():
        for line in filelist_path.read_text(encoding="utf-8-sig").splitlines():
            entry = line.strip()
            if not entry or entry.startswith(("+", "//")):
                continue
            path = PACKAGE / "rtl" / entry
            if not path.exists():
                errors.append(f"filelist entry missing {entry}")

    for module in (
        "janus_fp16_vec_add",
        "janus_fp16_vec_mul",
        "janus_rmsnorm",
        "janus_rope",
        "janus_cfg",
        "janus_kv_cache_ctrl",
        "janus_attention_ctrl",
        "janus_gen_head_ctrl",
        "janus_siglip_patch_ctrl",
        "janus_vision_align_ctrl",
        "janus_token_embed_ctrl",
        "janus_vq_decode_ctrl",
        "janus_stream_top",
    ):
        matches = list((PACKAGE / "rtl" / "SMC" / "janus").glob(f"{module}.*"))
        if not matches:
            errors.append(f"missing Janus RTL module {module}")
        elif not balanced(matches[0]):
            errors.append(f"unbalanced RTL module {module}")

    op_root = PACKAGE / "control" / "tvgen" / "op"
    for name in (
        "janus_rmsnorm",
        "janus_rope",
        "janus_cfg",
        "janus_attention",
        "janus_kv_cache",
        "janus_gen_head",
        "janus_siglip_patch",
        "janus_vision_align",
        "janus_token_embed",
        "janus_vq_decode",
    ):
        source = op_root / name / f"{name}_op.cpp"
        header = op_root / name / f"{name}_op.h"
        if not source.exists() or not header.exists():
            errors.append(f"missing C++ operator {name}")
        elif not balanced(source) or not balanced(header):
            errors.append(f"unbalanced C++ operator {name}")

    if any("GPLPU1.0" in p.as_posix() for p in PACKAGE.rglob("*")):
        errors.append("final package contains a GPLPU1.0 path reference")
    if list(PACKAGE.rglob("__pycache__")):
        errors.append("final package contains __pycache__")

    if errors:
        print("FAIL")
        for error in errors:
            print(" -", error)
        return 1
    rtl_count = sum(1 for p in (PACKAGE / "rtl").rglob("*") if p.suffix.lower() in {".v", ".sv", ".vh"})
    cpp_count = sum(1 for p in (PACKAGE / "control").rglob("*.cpp"))
    print(f"PASS: final package layout ({rtl_count} RTL files, {cpp_count} C++ sources)")
    print("PASS: expanded RTL filelist and Janus SMI/SMC top")
    print("PASS: operator, docs, config and reference framework contracts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
