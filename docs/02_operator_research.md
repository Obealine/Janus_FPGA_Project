# DeepSeek Janus-Pro-1B 在 GPLPU1.0 U280 上的算子调研

## 结论摘要

项目中的“DeepSeek 模型”按现有方案应理解为 `deepseek-ai/Janus-Pro-1B`。它包含四条计算链路。

1. 语言主干是 24 层 Llama，隐藏维度 2048，FFN 维度 5632，16 个注意力头，每头 128 维。
2. 图像理解链路是 SigLIP-Large/16-384 视觉 Transformer，输出 576 个视觉 Token，再经过两层 MLP 对齐到 2048 维。
3. 图像生成链路在语言主干后接生成头，每个图像 Token 输出 16384 类码本分布，并使用两层 MLP 把码本索引重新映射为 2048 维语言输入。
4. 图像生成完成后，VQ-16 解码器将 576 个码本索引还原成 384×384 RGB 图像。

因此，首版接收端“文字生成图像”可以最大化复用 GPLPU 的 Llama decode 链路，新增生成头、图像 Token Embedding、生成对齐 MLP、CFG 组合和 16384 类采样。SigLIP 和 VQ 解码器可以先放在 CPU。完整发送端“图像生成文字”还需要 SigLIP 的卷积 Patch Embedding、LayerNorm、GELU 和双向自注意力。全 FPGA 方案还需要 VQ 解码器的卷积、GroupNorm、空间注意力和最近邻上采样。

## 1. 对照的代码和配置

### GPLPU1.0

- `Llama2_demo/README.md` 说明了当前项目的 AWQ w4f16、group=128、非对称反量化格式，以及 IQ 固定形状契约。
- `Llama2_demo/iq_map.py` 把 Llama2-7B 的 HIDDEN、FFN、HEADS、SEQ、VOCAB 固定为 4096、11008、32、256、32000。
- `Llama2_demo/llama2_hybrid.py` 的默认后端是 prefill 全 host，decode 将 rsqrt、Mul、RotateHalf、W4 投影、ReduceMeanSquare、Add 交给板卡，Softmax、SiLU、QK 和 XV 仍走 host，LM Head 走板卡。
- `Llama2_demo/board_runners.py` 已有 decode W4 GEMV、prefill W4 对拍、RMSNorm 子算子、RoPE 子算子、Add、Mul、ReduceMeanSquare 和 LM Head 的 runner。

### Janus-Pro-1B

模型配置给出的关键值如下。

| 组件 | 配置或输出形状 |
|---|---|
| 语言层数 | 24 |
| hidden size | 2048 |
| intermediate size | 5632 |
| attention heads / KV heads | 16 / 16，属于 MHA |
| head dimension | 128 |
| max position | 16384 |
| vocabulary | 102400 |
| SigLIP | 384×384，patch 16，24×24=576 Token，宽度 1024，24 层，16 头 |
| image codebook | 16384 个码，码向量维度 8 |
| image token count | 576，即 24×24 |
| image generation head | 2048 → GELU → 16384 |
| image token aligner | 8 → 2048 → GELU → 2048 |
| image aligner | 1024 → 2048 → GELU → 2048 |

Janus-Pro-1B 的 Hugging Face 配置中 `torch_dtype` 是 bfloat16，仓库提供的是 `pytorch_model.bin`。当前 GPLPU Llama 运行时则按 AWQ `qweight/qzeros/scales` 读取和重排权重。两者之间必须增加离线量化与打包步骤，或者增加 BF16/FP16 dense MatMul 路径。

## 2. 语言主干的算子需求

### 2.1 每个 Llama 层的计算图

对输入 `[B,S,2048]`，每层需要以下算子。

1. RMSNorm
2. 四个投影矩阵，Q、K、V、O，形状为 2048×2048
3. Q、K 的 RoPE
4. QKᵀ 矩阵乘，输出 `[B,16,Sq,Sk]`
5. 因果 Mask Add
6. Softmax
7. Attention×V 矩阵乘
8. O 投影和残差 Add
9. 第二个 RMSNorm
10. Gate、Up 两个投影，形状为 5632×2048
11. SiLU
12. SiLU(Gate) 与 Up 的逐元素 Mul
13. Down 投影，形状为 2048×5632
14. 第二次残差 Add

最后还需要最终 RMSNorm、Token Embedding 和 LM Head。LM Head 的输出是 `[B,102400]`，不能沿用当前固定的 32000 类规格。

### 2.2 可以直接复用的算子

- W4 MatMul 或 dense MatMul 的基本计算结构
- RMSNorm 的 ReduceMeanSquare、Rsqrt、逐元素 Mul 和权重 Mul 分解
- RoPE 的 RotateHalf、Mul 和 Add
- QKᵀ、Attention×V、Mask Add、Softmax、残差 Add
- SiLU 和 Gate×Up
- KV Cache 的按层存储、Prefill/Decode 分流和主机端 Token Embedding

### 2.3 必须参数化或修改的部分

| 当前 Llama2 实现 | Janus-Pro-1B 要求 |
|---|---|
| 32 层 | 24 层 |
| HIDDEN=4096 | HIDDEN=2048 |
| FFN=11008 | FFN=5632 |
| HEADS=32 | HEADS=16 |
| VOCAB=32000 | VOCAB=102400 |
| RMSNorm EPS=1e-5 | LlamaConfig 默认 `rms_norm_eps=1e-6` |
| KV cache 上限 256 | 生成 576 个图像 Token，建议独立设置 `PROMPT_MAX` 和 `KV_MAX`，首版建议 KV_MAX=1024 |
| 单分支、batch=1 的 IQ 形状 | CFG 至少需要条件和无条件两条分支，建议先分时执行并分别维护 KV Cache |

2048 和 5632 都能被 128 整除，且能被当前 32 列 tile 整除。硬件矩阵单元的维度适配难度低于 SigLIP 和 VQ 的数据流改造。

## 3. 接收端文字生成图像的最小算子集合

这是推荐的第一阶段。流程是文字提示词 → Llama → 图像码本索引 → VQ 解码。

### 3.1 必须上板的语言和生成算子

1. Janus 维度的 Token Embedding。首版可以继续放在 CPU。
2. 24 层 Llama 的 Decode W4 MatMul 或 BF16 MatMul。
3. RMSNorm、RoPE、QK、Mask、Softmax、XV、SiLU、Mul、Add 和 KV Cache。
4. 生成头的两个线性层和 GELU。
   - `2048 → 2048`
   - `2048 → 16384`
5. 图像 Token Embedding。
   - `16384 → 8`
6. 生成对齐 MLP。
   - `8 → 2048 → GELU → 2048`

### 3.2 首版可以由 CPU 完成的部分

- 条件和无条件 logits 的 Sub、标量 Mul、Add
- 温度缩放和 Softmax
- Multinomial 采样、随机数和随机种子管理
- 图像 Token 写回和下一步输入组织
- VQ 解码器和最终图像格式转换

官方生成代码会对条件和无条件两路 logits 做 CFG，然后从 16384 类分布中采样一个 Token。它会重复 576 次。即使 `parallel_size=1`，也至少要维护两条分支的 KV Cache。当前 GPLPU 的 IQ 形状是 batch=1，首版不建议强行把两路合成一个新 batch 维度，建议先在同一块 U280 上分时执行两条分支。

### 3.3 VQ 解码器的后续算子

VQ-16 的推理入口是 `decode_code`。生成的 `[1,576]` 索引先查找 16384×8 的码本，再重排成 `[1,8,24,24]`。解码器要求以下算子。

- 码本 Gather。码本可以离线完成 L2 归一化。
- 1×1 Conv，8→256，用于 `post_quant_conv`
- 3×3 Conv、1×1 Conv
- GroupNorm，`num_groups=32`，epsilon=1e-6
- Swish，也就是 SiLU
- 残差 Add
- 空间 Self-Attention。其 q、k、v 和输出投影都是 1×1 Conv，注意力矩阵大小为 576×576
- 最近邻 2×上采样
- 输出端 3×3 Conv，128→3
- 输出缩放、截断到 0～255 和 uint8 转换

VQ 解码器中所有特征通道是 128、256 或 512，GroupNorm 的 32 组都能整除。码本输入只有 8 个通道，难以直接使用当前 32 lane 的矩阵布局，建议首版保留在 CPU。

## 4. 发送端图像生成文字的新增算子

发送端需要 `384×384 RGB → SigLIP → image aligner → Llama`。这条链路是当前 GPLPU Llama 工程没有覆盖的主要部分。

### 4.1 SigLIP Patch Embedding

- 输入 `[1,3,384,384]`
- 2D Conv，kernel=16，stride=16，输出 1024 通道
- 输出 `[1,576,1024]`
- 加绝对位置 Embedding

Patch Embedding 可以用专用 Conv2D，也可以转换为 im2col 加 MatMul。对 16×16、无重叠 Patch，专用数据搬运器会比通用 im2col 更简单。

### 4.2 SigLIP 的 24 个视觉 Transformer Block

每个 Block 需要。

1. LayerNorm，宽度 1024，epsilon=1e-6
2. QKV 线性层，1024→3072
3. 形状变换为 `[1,16,576,64]`
4. QKᵀ，输出 `[1,16,576,576]`
5. 缩放、Softmax、Attention×V
6. 输出线性层，1024→1024
7. LayerScale 的逐通道 Mul。推理时 Dropout 和 DropPath 可以移除
8. 残差 Add
9. 第二个 LayerNorm
10. MLP，1024→4096→GELU→1024
11. 第二次 LayerScale 和残差 Add

SigLIP 是双向视觉注意力，不需要 Llama 的因果 Mask。现有 `matmul_qk` 和 `matmul_xv` 的数学结构可以复用，但需要新增不带因果 Mask 的 576×576、16 头规格。

### 4.3 视觉对齐 MLP

SigLIP 输出经过两层 MLP。

- 1024→2048
- GELU
- 2048→2048

然后通过掩码替换，将视觉 Embedding 写入语言模型输入序列中的图像占位位置。掩码替换和 Token/视觉序列拼接可先放在主机端，或者用 Gather、Scatter、Reshape 和 Transpose 数据搬运实现。

## 5. 新增算子按优先级归类

### P0，接收端首版必须具备

- Janus 维度的 W4 MatMul 或 BF16 MatMul
- 2048 维 RMSNorm，epsilon=1e-6
- 16 头 RoPE、QK、Softmax、XV 和 KV Cache
- 2048→2048→16384 的生成头
- 16384→8→2048 的图像 Token Embedding 与生成对齐 MLP
- CFG 的 Sub、标量 Mul、Add
- 16384 类 Softmax 和采样，首版可由 CPU 完成

### P1，发送端图像理解

- Conv2D Patch Embedding
- LayerNorm
- 1024→3072 QKV MatMul
- 无 Mask 的 576×576 双向注意力
- GELU
- 1024→4096→1024 的视觉 MLP
- LayerScale、残差 Add 和视觉到文本的 Scatter

### P2，全 FPGA 图像还原

- 码本 Gather
- 1×1 Conv 和 3×3 Conv
- GroupNorm32
- VQ 空间注意力
- 最近邻 2×上采样
- Swish、残差 Add
- uint8 图像输出和裁剪

### P3，可选的完整 VQ 编码器

Janus-Pro 的通信方案使用 SigLIP 做发送端图像描述，接收端使用 VQ 解码器。因此首版不需要 VQ Encoder。若以后需要完整 VQ 自编码器，还需加入 Conv2D 下采样、AvgPool 或 stride=2 Conv、VQ 向量归一化、码本距离计算和 16384 类 Argmin。

## 6. 量化和存储的关键判断

1. Janus-Pro checkpoint 是 BF16 dense 权重，而 GPLPU 当前 Llama 运行时按 AWQ w4f16 读取。必须先完成量化校准、qweight/qzeros/scales 生成、AWQ 交错还原和 U280 物理打包验证。
2. 如果只量化语言主干，生成头和视觉/ VQ 模块可以暂时保留 BF16。若要求全 FPGA，建议统一定义 BF16/FP16 dense MatMul 和 Conv 权重布局，避免把所有卷积强行伪装成 AWQ W4。
3. Janus 词表 102400，LM Head 的权重和输出规模约为当前 Llama2 Demo 的 3.2 倍。文本理解路径需要重新评估 HBM 常驻和 C2H logits 读回时间。
4. Janus 的图像生成路径主要使用 16384 类生成头，不一定需要文本 LM Head。接收端首版可以先不把 102400 类 LM Head 放入图像生成链路。
5. 576 个图像 Token 加上提示词长度会超过现有 KV cache 的 256 槽。建议把 `PROMPT_MAX` 和 `KV_MAX` 从同一个常量拆开。首版可以采用 `PROMPT_MAX=256`、`KV_MAX=1024`，并单独生成 decode attention 的 IQ 规格。
6. CFG 的两路推理要求两份 KV Cache。以 24 层、hidden=2048、KV_MAX=1024、FP16/BF16 各 2 字节估算，单分支 K/V 约 192 MiB，两路约 384 MiB，还要加权重和中间缓冲。

## 7. 推荐实施顺序

### 阶段一，先跑通 CPU 参考模型

用官方 Janus-Pro-1B 代码建立固定输入、固定随机种子的参考结果。至少保存以下中间量。

- Llama 首步条件和无条件 logits
- 每个图像 Token 的 16384 类 logits、采样 ID 和下一步 2048 维 Embedding
- 576 个图像 Token
- VQ 码本查找输出和最终 384×384 图像

### 阶段二，接收端只上板语言主干

先把 Llama2 Demo 的常量和 IQ shape 改成 Janus 版本，使用量化后的 24 层语言主干。CFG、生成头、采样和 VQ 解码先放 CPU。验收条件是每一步 hidden、生成 logits 和图像 Token 与 CPU 参考在设定误差内一致。

### 阶段三，上板生成头和图像 Token 对齐

加入 2048→2048→16384 生成头、16384→8→2048 生成对齐 MLP。先只做单分支调试，再打开条件/无条件两路。重点检查两路 KV Cache 是否独立，图像 Token 是否按相同步号送回两路。

### 阶段四，接入 SigLIP

先 CPU 运行 SigLIP 和 aligner，把视觉 Embedding 送入已验证的 Llama prefill。确认图像描述链路正确后，再逐步把 Patch Embedding、LayerNorm、视觉注意力和 GELU 迁移到 FPGA。

### 阶段五，迁移 VQ 解码器

按 `Gather → 1×1 Conv → 3×3 Conv/GroupNorm/Swish/残差 → 空间注意力 → 上采样` 的顺序迁移。3×3 Conv 建议采用 line buffer 加 tiled GEMM，1×1 Conv 可直接复用矩阵乘。每个阶段都保留 CPU 参考和逐层误差对拍。

## 8. 当前可执行的新增 IQ/算子接口建议

建议不要把 Janus 的每个新维度复制成一套硬编码名称，而是在 IQ 元数据中增加模型维度和 batch/序列上限字段。最低限度需要补充以下接口族。

- `janus_matmul_w4_qkvo`、`janus_matmul_w4_gate_up`、`janus_matmul_w4_down`
- `janus_gen_head_fc1`、`janus_gen_head_fc2`
- `janus_gen_embed`、`janus_gen_aligner_fc1`、`janus_gen_aligner_fc2`
- `janus_siglip_patch_embed`
- `janus_layernorm`
- `janus_siglip_qkv`、`janus_siglip_qk`、`janus_siglip_xv`、`janus_siglip_proj`
- `janus_gelu`
- `janus_conv2d_1x1`、`janus_conv2d_3x3`
- `janus_groupnorm32`
- `janus_upsample_nearest2x`
- `janus_vq_codebook_gather`

其中 `janus_siglip_qk/xv` 可以复用当前 MatMul_f16 的计算单元，`janus_layernorm` 可以复用现有 Reduce、Rsqrt、Mul、Add 的底层资源，但不能直接复用 Llama 的 RMSNorm 数学定义。`janus_conv2d_1x1` 可以先降为矩阵乘，`janus_conv2d_3x3` 需要新增窗口搬运或 im2col 数据流。

## 9. 资料链接

- [GPLPU1.0 仓库](https://github.com/recliners/GPLPU1.0)
- [GPLPU Llama2 Demo README](https://github.com/recliners/GPLPU1.0/blob/main/Llama2_demo/README.md)
- [GPLPU 算子需求表](https://github.com/recliners/GPLPU1.0/blob/main/Llama2_demo/docs/operator_requirements.md)
- [Janus-Pro-1B config.json](https://huggingface.co/deepseek-ai/Janus-Pro-1B/blob/main/config.json)
- [Janus 官方 modeling_vlm.py](https://github.com/deepseek-ai/Janus/blob/main/janus/models/modeling_vlm.py)
- [Janus 官方 siglip_vit.py](https://github.com/deepseek-ai/Janus/blob/main/janus/models/siglip_vit.py)
- [Janus 官方 vq_model.py](https://github.com/deepseek-ai/Janus/blob/main/janus/models/vq_model.py)
- [Janus 官方生成代码](https://github.com/deepseek-ai/Janus/blob/main/generation_inference.py)
- [Janus-Pro 论文](https://arxiv.org/abs/2501.17811)

## 限制和待确认项

本报告以工作区中的 U280 方案文档、GPLPU1.0 当前可见代码和公开 Janus-Pro-1B 配置为依据。文档中的 BF16、INT8 和 INT4 容量值是估算，尚未替代真实 checkpoint 的逐 tensor 统计。GPLPU 仓库同时包含已上板 runner、host fallback 和较早的 stub 代码路径，因此“已跑通”应以实际 bit、IQ 目录和跑测日志为准。本文没有声称 Janus-Pro-1B 已经在 U280 上完成部署验证。

## 10. 已生成的 GPLPU 代码框架

本工作区已经按 GPLPU 的原有层级加入首批可综合代码。

- RTL 位于 `Chip architecture/src/SMC/janus/`，包括 FP16 向量加法/乘法、RMSNorm 数据通路、RoPE、CFG、K/V Cache 控制、Attention 地址控制、图像 token 生成控制和 `janus_stream_top`。
- C++ 控制层位于 `Complier/tvgen/op/janus_*`，每个算子继承 `OpBase`，实现 IQ schedule、golden、输入数据生成和随机请求填充。
- `smc_rtl_f.f` 已包含新增 RTL，`Complier/tvgen/op/JANUS_README.md` 记录 IQ 映射和保留 IQ 约定。
- 在没有编译器和 Vivado 的电脑上，使用 `Janus_demo/check_gplpu_janus.py` 做源文件和接口契约检查。

这批代码提供了 FPGA 集成边界。RMSNorm 的 FP32 reduction/rsqrt、Attention 的 softmax/V 累加、Janus 生成头和权重打包仍需接入 GPLPU 现有 IQ 资源并完成目标板综合，不能把当前源代码检查结果当作完整 bitstream 验证。

## 11. 独立 SMI + SMC 目录

为便于脱离 GPLPU 主工程做仿真和后续 Vivado 集成，工作区另生成了
`Janus_FPGA_Standalone/`。其中 `rtl/SMI` 保留 GPLPU SMI、IQ、AXI wrapper
和 `smi_top`，`rtl/SMC` 保留 GPLPU SMC 全部模块并包含 Janus 算术核，
`rtl/Top/janus_smi_smc_top.sv` 提供独立的 SMI→SMC 流接口，
`rtl/standalone.f` 是展开后的完整文件列表，不依赖父目录相对路径。
