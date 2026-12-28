# C++ control layer

`tvgen/` follows GPLPU's existing operator hierarchy and includes the reusable
GPLPU host-side backend inside the standalone Janus package.

```text
tvgen/
├─ app/                 # 完整 TVGen CLI 和 Compiler/DataGen/GoldenCalc 流程
├─ iq/                  # IQ API、底层 IQ modules
├─ hal/                 # SMI IQ 硬件抽象
├─ op/                  # GPLPU 底层 op + Janus 模型级 op
├─ load_store_v3/       # LSU 和融合算子向量生成
├─ math_utils/          # 数学近似辅助
├─ scripts/             # 测试和数据准备
└─ tools/               # 十六进制和构建辅助
```

Each operator implements `OpBase`, IQ schedule generation, golden calculation,
input serialization and random request generation.

Janus 模型级算子包括 `janus_rmsnorm`、`janus_rope`、`janus_cfg`、
`janus_attention`、`janus_kv_cache`、`janus_gen_head`、
`janus_siglip_patch`、`janus_vision_align`、`janus_token_embed` 和
`janus_vq_decode`。底层 `add`、`mul`、`rsqrt`、`exp`、`softmax`、
`matmul_f16` 等目录用于这些模型级调度的实际 IQ 后端。

Build command in a C++17 environment:

```powershell
make -C .\control\tvgen
```

Generation-head and attention phase markers use reserved IQ IDs from 94 upward.
Map these IDs in the final SMI decoder before board deployment.
