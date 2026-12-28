# Janus TVGen 完整控制层

`control/tvgen` 现在包含两类后端。

- GPLPU 可复用的底层算子和 IQ 编码器
- Janus 模型级算子和视觉/图像生成控制器

## 目录

```text
tvgen/
├─ app/                 # TVGen CLI、JSON解析、编译/数据/Golden主流程
├─ iq/                  # IQ API、41-bit调度接口、底层IQ模块
├─ hal/                 # SMI IQ硬件抽象
├─ op/common/           # OpBase、注册器、IQ文件封装
├─ op/<GPLPU op>/       # add、mul、matmul、rsqrt、exp、softmax等底层后端
├─ op/janus_*/          # Janus模型级算子
├─ load_store_v3/       # LSU及融合算子测试向量
├─ math_utils/          # 数学近似辅助
├─ scripts/             # Llama/GPLPU测试和数据准备
├─ flists/              # TVGen源文件列表
└─ tools/               # 十六进制输出工具
```

## Janus 算子

| 名称 | 控制层职责 | FPGA后端 |
|---|---|---|
| `janus_rmsnorm` | RMSNorm调度 | `janus_rmsnorm.v`，平方归约和Rsqrt由底层IQ完成 |
| `janus_rope` | RoPE调度 | `janus_rope_half.v`支持half-split布局 |
| `janus_attention` | QK、Softmax、V阶段调度 | `janus_attention_ctrl.v`加GPLPU MatMul/Softmax |
| `janus_cfg` | 条件/无条件结果融合 | `janus_cfg.v` |
| `janus_kv_cache` | K/V Cache读写计划 | `janus_kv_cache_ctrl.v` |
| `janus_gen_head` | 图像token生成步进 | `janus_gen_head_ctrl.v` |
| `janus_siglip_patch` | 384x384图像切片和投影 | `janus_siglip_patch_ctrl.v`加MatMul |
| `janus_vision_align` | SigLIP token到语言hidden投影 | `janus_vision_align_ctrl.v`加MatMul |
| `janus_token_embed` | token到embedding查表 | `janus_token_embed_ctrl.v` |
| `janus_vq_decode` | image token到VQ latent查表 | `janus_vq_decode_ctrl.v`，像素解码器为后续独立阶段 |

## 生成 TVGen 可执行程序

需要系统已有 GNU C++ 编译器。不会在仓库内安装依赖。

```bash
cd control/tvgen
make
./out/janus_tvgen --random --operator janus_cfg --dtype fp16 --output out/cfg_case
```

`Makefile` 会把 `app/*.cpp`、`iq/modules/*.cpp`、GPLPU底层 `op/*/*.cpp` 和 Janus `op/janus_*/*.cpp` 一起注册进同一个 TVGen。

电脑没有 g++ 时可以继续使用 `scripts/check_package.py` 和 Python 参考框架检查目录、接口、IQ文件列表和 Golden 身份。没有编译器时不会伪装成 C++ 编译通过。

## 运行范围

当前代码已经补齐可复用的控制层和调度边界。完整板级推理仍需要在目标 Vivado 工程中完成以下绑定。

1. 将保留 IQ 94 以上的 Janus 标记接入最终 SMI 解码器。
2. 将 `janus_siglip_patch_ctrl` 和 `janus_vision_align_ctrl` 的投影阶段连接到 MatMul IQ。
3. 将 `janus_rmsnorm` 的平方、ReduceMean、epsilon、Rsqrt连接到 FP32归约路径。
4. 将 `janus_attention_ctrl` 的 Softmax和V累加完成信号连接到对应IQ。
5. 将 VQ latent 输出连接到实际图像解码器权重和像素输出接口。
