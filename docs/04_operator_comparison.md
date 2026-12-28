# DeepSeek Janus-Pro-1B 与 Llama2-7B 算子对照表

## 1. 主干参数

| 项目 | DeepSeek Janus-Pro-1B | Llama2-7B | 对 FPGA 的影响 |
|---|---:|---:|---|
| 语言层数 | 24 | 32 | Janus 层数少，单层宽度仍需高吞吐 |
| Hidden size | 2048 | 4096 | Janus 向量宽度约为 Llama2 的一半 |
| FFN intermediate size | 5632 | 11008 | 两者都需要 Gate/Up/Down 三个大矩阵乘 |
| Attention heads | 16 | 32 | 两者 head_dim 都是 128 |
| Head dimension | 128 | 128 | QK^T 和 V 乘法的数据通路可以复用 |
| Vocabulary size | 102400 | 32000 | Janus 文本 LM Head 输出规模更大 |
| RMSNorm epsilon | 1e-6 | 1e-5 | 需要分别保存算子常量 |
| 图像 Token 数量 | 576 | 不适用 | Janus 图像生成需要 576 次图像 Token 解码 |
| 图像 Token 类别数 | 16384 | 不适用 | 生成头输出和采样规模为 16384 |
| 图像尺寸 | 384×384 | 不适用 | VQ Decoder 需要卷积和上采样 |
| Patch size | 16 | 不适用 | SigLIP 视觉输入产生 24×24=576 个 Patch Token |

## 2. 语言主干算子

Janus 的语言部分使用 Llama 类语言模型。因此下面的算子集合基本相同，主要差异来自张量尺寸、层数、词表大小和 KV Cache 容量。

| 算子 | Janus-Pro-1B | Llama2-7B | 数学功能 | GPLPU 映射 |
|---|---|---|---|---|
| Token Embedding | 102400×2048 | 32000×4096 | token ID 查表得到向量 | Host Gather 或 UR 写入 |
| RMSNorm | hidden=2048 | hidden=4096 | `x / sqrt(mean(x²)+eps) * gamma` | ReduceMean、Rsqrt、Mul |
| QKV Projection | 2048→3×2048 | 4096→3×4096 | 生成 Q、K、V | `matmul_nt_w4f16` |
| Attention Output Projection | 2048→2048 | 4096→4096 | 多头结果合并 | `matmul_nt_w4f16` |
| RoPE | 16 heads×128 | 32 heads×128 | 旋转位置编码 | `rotate_half`、Mul、Add |
| QKᵀ MatMul | 16 heads | 32 heads | `QKᵀ / sqrt(head_dim)` | `matmul_f16` |
| Causal Mask Add | 16 heads | 32 heads | 加入因果 Mask | Add、Broadcast |
| Softmax | 16 个注意力头 | 32 个注意力头 | 注意力概率归一化 | Max、Sub、Exp、ReduceSum、Div |
| Attention ×V | 16 heads×128 | 32 heads×128 | 概率加权 V | `matmul_f16` |
| Residual Add | 2048 维 | 4096 维 | 残差连接 | Add |
| Gate Projection | 2048→5632 | 4096→11008 | FFN 门控分支 | `matmul_nt_w4f16` |
| Up Projection | 2048→5632 | 4096→11008 | FFN 上投影 | `matmul_nt_w4f16` |
| SiLU | 5632 维 | 11008 维 | `x * sigmoid(x)` | SiLU、Sigmoid、Mul |
| Gate×Up Mul | 5632 维 | 11008 维 | 门控相乘 | Mul |
| Down Projection | 5632→2048 | 11008→4096 | FFN 下投影 | `matmul_nt_w4f16` |
| KV Cache Write | K/V 每层保存 | K/V 每层保存 | 写入历史 Key、Value | UR、HBM、`janus_kv_cache_ctrl` |
| KV Cache Read | 最大建议 1024 Token | 常用 4096 Token | 读取历史 Key、Value | UR、LDB、KV Cache 控制器 |
| LM Head | 2048→102400 | 4096→32000 | 生成文本 logits | `matmul_f16` 或量化 MatMul |
| Sampling | 文本 Token | 文本 Token | Temperature、Top-k、Top-p | CPU 首版，后续 FPGA |

## 3. Janus 额外的视觉理解算子

这些算子在 Llama2-7B 中不存在。

| 算子 | Janus 结构 | 作用 | FPGA 实现建议 |
|---|---|---|---|
| Patch Embedding | Conv2D，kernel=16，stride=16 | 图像切成 Patch Token | Conv2D 或 tiled MatMul |
| Vision Position Embedding | 576 个 Patch 位置 | 注入二维位置 | Gather 或 Add |
| Vision LayerNorm | SigLIP 每个 Transformer Block | 视觉特征归一化 | 新增 LayerNorm，复用 Reduce/Rsqrt |
| Vision QKV Projection | SigLIP Attention | 生成视觉 Q、K、V | `matmul_f16` |
| Vision QKᵀ | SigLIP Attention | 视觉 Patch 间注意力 | `matmul_f16` |
| Vision Softmax | SigLIP Attention | 注意力归一化 | Softmax |
| Vision ×V | SigLIP Attention | 聚合 Patch 特征 | `matmul_f16` |
| Vision MLP | Linear→GELU→Linear | 视觉 Transformer FFN | MatMul、GELU |
| GELU | SigLIP 和 Projector | 视觉非线性激活 | 新增 GELU 近似或查表 |
| Vision Residual Add | SigLIP Block | 视觉残差连接 | Add |
| Attention Pooling | 视觉全局特征 | 汇聚视觉信息 | Attention、Reduce |
| Vision Projector | MLP Projector | 视觉特征映射到语言空间 | Linear、GELU、Linear |

## 4. Janus 图像生成算子

这些算子属于 Janus 的图像生成分支，Llama2-7B 没有对应模块。

| 算子 | Janus 结构 | 输入输出 | FPGA 实现建议 |
|---|---|---|---|
| Image Token Embedding | Embedding(16384, 2048) | 图像 Token→2048 维 | Gather 或 HBM 查表 |
| Generation Head FC1 | Linear 2048→8 | hidden→图像码向量 | MatMul |
| Generation Head GELU | GELU | 8 维激活 | GELU 查表或多项式 |
| Generation Head FC2 | Linear 8→16384 | 输出图像 Token logits | MatMul |
| CFG Difference | `cond - uncond` | 条件和无条件分支相减 | Add/Sub |
| CFG Scale | `guidance_scale * diff` | 引导强度缩放 | Mul |
| CFG Merge | `uncond + scaled_diff` | 生成最终 logits | Add |
| Image Token Sampling | 16384 类采样 | 选择图像 Token | CPU 首版，后续 FPGA |
| VQ Codebook Gather | 16384×8 | Token→8 维码本向量 | Gather |
| Codebook L2 Normalize | 码本归一化 | 归一化码向量 | Reduce、Rsqrt、Mul |
| Quant Conv | 1×1 Conv | 8 维码向量映射到 Decoder 通道 | Conv2D 1×1 |
| VQ Decoder Residual Block | GroupNorm→SiLU→Conv3×3 | 图像特征重建 | GroupNorm、SiLU、Conv2D |
| VQ Spatial Attention | 1×1 Q/K/V Conv | 特征图空间注意力 | Conv2D、MatMul、Softmax |
| VQ Upsample | 最近邻 2×上采样 | 增大空间分辨率 | 数据搬运或专用 Upsample |
| Post Quant Conv | 1×1 Conv | 码向量回到 Decoder 通道 | Conv2D 1×1 |
| Output Conv | 3×3 Conv | 输出 RGB 图像 | Conv2D 3×3 |
| Image Clamp/Cast | uint8 输出 | 限幅并转换图像格式 | Clip、FP16/FP32→INT8 |

## 5. Llama2-7B 和 Janus 的算子差异总结

| 类别 | Llama2-7B | Janus-Pro-1B |
|---|---|---|
| 文本 Transformer | 完整 | 完整，结构相同但尺寸更小 |
| 文本 LM Head | 需要 | 需要，词表扩大到 102400 |
| SigLIP 视觉编码器 | 没有 | 需要 |
| Vision Projector | 没有 | 需要 |
| 图像 Token Embedding | 没有 | 需要 |
| 图像生成头 | 没有 | 需要 |
| CFG | 没有 | 需要两路条件推理 |
| VQ Codebook | 没有 | 需要 16384×8 查表 |
| VQ Decoder | 没有 | 需要 Conv、GroupNorm、Attention、Upsample |
| KV Cache | 需要 | 需要，CFG 通常需要条件和无条件两份 Cache |
| FPGA 首版重点 | Llama 主干 | Llama 主干复用加图像生成头 |

## 6. GPLPU 迁移优先级

### P0，直接复用 GPLPU

```text
MatMul_NT_w4f16
MatMul_f16
RMSNorm 基础 Reduce/Mul/Add
RoPE 基础 Mul/Add
Softmax 基础 Exp/Reduce/Div
SiLU
Residual Add
KV Cache UR/HBM 读写
```

### P1，当前 Janus RTL/C++ 框架已覆盖的算子

```text
janus_rmsnorm
janus_rope
janus_attention
janus_cfg
janus_kv_cache
janus_gen_head
```

### P2，需要新增视觉和 VQ 硬件

```text
LayerNorm
GELU
Conv2D 1×1
Conv2D 3×3
GroupNorm32
VQ Codebook Gather
Spatial Attention
Nearest Upsample
Image Sampling
FP16/FP32 to uint8
```

## 7. 结论

Janus 的语言主干可以沿用 GPLPU Llama2 的大部分算子链。真正新增的硬件工作集中在 SigLIP 视觉编码器、图像生成头、CFG、VQ Codebook 和 VQ Decoder。

当前首版建议采用以下路径：

```text
Janus Llama 主干上 FPGA
CFG、图像采样和 VQ Decoder 先由 CPU 控制
图像生成头作为第二阶段 FPGA 算子
SigLIP 和 VQ Decoder 作为第三阶段 FPGA 算子
```

参数和算子清单需要在拿到实际 Janus-Pro-1B checkpoint 后，再逐 tensor 核对权重布局、精度和矩阵尺寸。
