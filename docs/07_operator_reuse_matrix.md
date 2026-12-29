# Janus-Pro-1B 算子复用表

**建议保留 GPLPU 的矩阵乘、加乘、归约和访存硬件，先改 Janus 的权重布局、指令与缓存调度。** 文字生成图像的第一版可沿用 Llama 的混合执行方式。优先验证语言主干单步解码，生成头、采样和 VQ 解码先在 CPU 上用真实权重运行。图像理解再接 SigLIP。

基线为 [GPLPU1.0 · f9f9430](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/llama2_hybrid.py#L56) 和 [Janus_FPGA_Project · 30332f4](https://github.com/Obealine/Janus_FPGA_Project/blob/30332f47a23da60aaac7fdc7129ce6266715b1d2/configs/janus_pro_1b.json)。模型参数见 [算子对照表](04_operator_comparison.md)，完整推理流程见 [算子调研](02_operator_research.md)。

## 如何读表

| 结论 | 工程含义 | 典型工作 |
|---|---|---|
| **直接复用** | 现有算子或基础单元可以原样调用 | 提供正确的输入、长度和分块，验证接口与精度 |
| **修改复用** | 原有算子或组合可以作为主体，现成的 Llama 指令文件不能直接套用 | 调整尺寸、权重打包、分块、IQ、地址或连接 |
| **需要新写** | 完全在 FPGA 执行时缺少对应功能或调度 | 补 C++ 组合算子、地址生成或控制逻辑。可以共用已有 RTL 算术单元 |

“首版”是建议执行位置。FPGA 项仍需生成 Janus 指令并验证，CPU 项也需接入真实权重。分类按**完成 FPGA 功能需要的工作**判断，所以已经有 Python 实现的功能仍可能列为需要新写。共享能力只在首次定义时列为新写，例如 L01 的动态查表供 G06 和 D01 共用，三张权重表独立。

| 范围 | 直接复用 | 修改复用 | 需要新写 | 合计 |
|---|---:|---:|---:|---:|
| 公共基础 | 8 | 0 | 0 | 8 |
| 语言主干 | 0 | 13 | 2 | 15 |
| 图像生成 | 0 | 5 | 3 | 8 |
| 视觉理解 | 1 | 5 | 3 | 9 |
| VQ 解码 | 0 | 4 | 4 | 8 |
| **合计** | 9 | 27 | 12 | 48 |

共 48 个工程条目，含共享基础单元、模型算子和调度。多层重复调用合并统计，组合算子会引用公共单元。**条目占比不能用来估算 FPGA 覆盖率、工作量或加速比。**

## 现有代码实际能复用到哪一层

| 层级 | 已有依据 | 迁移边界 |
|---|---|---|
| Llama 混合运行时 | [llama2_hybrid.py L56](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/llama2_hybrid.py#L56) · [board_runners.py L1905](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1905) | 默认 prefill 全在 CPU。Decode 的归约、Rsqrt、若干乘法、RotateHalf、W4 投影、残差加和 Mask 加走板，LM Head 默认也走板。QK、Softmax、×V、SiLU、词表查找及 KV 状态在主机侧。 |
| C++ / TVGen | [OpBase](../control/tvgen/op/common/op_base.h) · [op](../control/tvgen/op/) · [IQ](../control/tvgen/iq/) · [LSU](../control/tvgen/load_store_v3/) | 以 GPLPU 同路径的 .cpp、.h 为基准，op 的 162 个、iq 的 44 个文件文本一致。load_store_v3 的 71 个文件中仅 cat_lsu_op.cpp 的包含路径调整。已有底层代码可沿用。 |
| 矩阵单元 | [matmul_nt_w4f16 L1605](../control/tvgen/op/matmul_nt_w4f16/matmul_nt_w4f16_op.cpp#L1605) · [matmul_f16 L1694](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp#L1694) | W4 接受 M=1、8、256，FP16 接受 M=1、8。M=1 要求 K_tile=256，W4 的 N 每块 32 列。下表 K、N 分块数按此计算。FP16 的 M=8 路径接受 K 参数 4、8、16、32、64，长 K 需外层分块。 |
| SMI / SMC | [janus_smi_smc_top.sv](../rtl/Top/janus_smi_smc_top.sv) · [janus_stream_top.sv](../rtl/SMC/janus/janus_stream_top.sv) · [smi_top.v L21](../rtl/SMI/smi_top.v#L21) | 独立顶层通过简化控制器仅连接 RMSNorm 的乘法部分、RoPE 和 CFG。其他控制器列入文件列表并不代表已接到主路径。 |
| Python | [iq_map.py](../reference/iq_map.py) · [backends.py](../reference/backends.py) · [components.py](../reference/components.py) | 44 个 IQ 规格描述张量形状。真实板卡后端还需传入 Janus runner，模拟组件不能用于评估模型精度。 |

## 逐项复用表

各行最后一列指向相关实现或可借用的基础代码。需要新写的行可从这些文件核对接口与缺口。

### 公共基础

| 编号与算子 | 结论 | 可以沿用 | C++ / 调度要做什么 | RTL / 数据通路要做什么 | 首版 | 代码依据 |
|---|---|---|---|---|---|---|
| B01 Add / 残差加 | **直接复用** | add、AddDecodeRunner 支持补零和裁剪 | 2048 元素可放入原 16384 容量，长序列分块调用。 | 沿用 FPADD，视觉与 VQ 残差也可共用。 | FPGA | [add](../control/tvgen/op/add/add_op.cpp) · [board_runners.py L1679](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1679) |
| B02 Sub / 逐元素减 | **直接复用** | sub 和 FPADD 减法模式 | 沿用同形输入，固定 CFG 两路的相减顺序。 | 沿用 FPADD 减法选择位。 | FPGA | [sub](../control/tvgen/op/sub/sub_op.cpp) · [janus_cfg](../control/tvgen/op/janus_cfg/janus_cfg_op.cpp) |
| B03 Mul / MulScalar | **直接复用** | mul、mul_scalar | 使用原逐元素或标量广播接口，更新长度参数。 | 沿用 FPMUL，检查常量复制到各通道。 | FPGA | [mul](../control/tvgen/op/mul/mul_op.cpp) · [mul_scalar](../control/tvgen/op/mul_scalar/mul_scalar_op.cpp) |
| B04 FP32 求和归约 | **直接复用** | SMC 的 8 路与 5 路加法树 | 沿用块内求和，跨块累加和除数交给上层。 | 保留加法树及其流水级。 | FPGA | [fp32_adder_tree_8_inputs_pipeline_8to1.v](../rtl/SMC/fp32addtree8to1/fp32_adder_tree_8_inputs_pipeline_8to1.v) · [janus_attention](../control/tvgen/op/janus_attention/janus_attention_op.cpp) |
| B05 Rsqrt 倒平方根 | **直接复用** | rsqrt 与 RsqrtRunner | 复用倒平方根计算，输入由上游提供均方加 ε。 | 沿用现有计算序列，核对查表常量和精度。 | FPGA | [rsqrt](../control/tvgen/op/rsqrt/rsqrt_op.cpp) · [board_runners.py L374](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L374) |
| B06 Exp / Sigmoid | **直接复用** | exp 多项式和 sigmoid 微码 | 保持原系数、输入范围和数据格式，供 Softmax、SiLU 调用。 | 沿用现有加乘、转换及查表资源。 | 按调用方 | [exp](../control/tvgen/op/exp/exp_op.cpp) · [sigmoid](../control/tvgen/op/sigmoid/sigmoid_op.cpp) |
| B07 FP16 ↔ FP32 | **直接复用** | fptofp 双向转换 | 沿用既有精度与舍入选项，BF16 权重另行处理。 | 保留格式转换器，RGB 饱和转换另见 D08。 | FPGA | [fp16_to_fp32.v](../rtl/SMC/fptofp/fp16_to_fp32.v) · [fp32_to_fp16.v](../rtl/SMC/fptofp/fp32_to_fp16.v) |
| B08 固定地址装载与写回 | **直接复用** | LDB、STB、UR、RtoVR | 复用已知地址的分块读写，动态索引另见 L01。 | 保留存储和路由模块，校验上层端口号。 | FPGA | [lsu_op_base.cpp](../control/tvgen/load_store_v3/lsu_op_base.cpp) · [user_register.v](../rtl/SMC/user_register/user_register.v) · [RtoVR.v](../rtl/SMC/RtoVR/RtoVR.v) |

### 语言主干

| 编号与算子 | 结论 | 可以沿用 | C++ / 调度要做什么 | RTL / 数据通路要做什么 | 首版 | 代码依据 |
|---|---|---|---|---|---|---|
| L01 文本 Embedding / 动态 Gather | **需要新写** | CPU gather、select_int 切片、token 控制器 | 按运行时 ID 取 102400×2048 表的一行，检查越界。 | 若全上板，新增 ID 到 HBM 行地址的转换及返回握手，供 G06、D01 共用。 | CPU | [janus_token_embed](../control/tvgen/op/janus_token_embed/janus_token_embed_op.cpp) · [janus_token_embed_ctrl.v](../rtl/SMC/janus/janus_token_embed_ctrl.v) · [select_int](../control/tvgen/op/select_int/select_int_op.cpp) |
| L02 RMSNorm 含最终归一化 | **修改复用** | ReduceMeanRunner、Rsqrt、两次 Mul | 用 1/2048 和 ε=1e-6 重建常量，补完整参考计算。 | 补平方、FP32 归约、加 ε、Rsqrt，再送现有 inv_rms 端口。 | FPGA | [janus_rmsnorm](../control/tvgen/op/janus_rmsnorm/janus_rmsnorm_op.cpp) · [board_runners.py L1595](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1595) · [janus_rmsnorm.v](../rtl/SMC/janus/janus_rmsnorm.v) |
| L03 Q / K / V / O 投影 | **修改复用** | W4 GEMV 与 QKVO runner | 每个 2048→2048 投影按 K 分 8 块、N 分 64 块，重排四套权重。 | 复用反量化及乘加，校验分块累加与首块清零。 | FPGA | [matmul_nt_w4f16 L1605](../control/tvgen/op/matmul_nt_w4f16/matmul_nt_w4f16_op.cpp#L1605) · [board_runners.py L828](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L828) |
| L04 RoPE / RotateHalf | **修改复用** | GPLPU rotate_half、Mul、Add | 16 头各 128 维，改为前后各 64 维交换并取负，更新位置表。 | 改接 half-split 数据流并提供 i_x_half，或直接使用旧算子序列。 | FPGA | [rotate_half](../control/tvgen/op/rotate_half/rotate_half_op.cpp) · [janus_rope L44](../control/tvgen/op/janus_rope/janus_rope_op.cpp#L44) · [janus_rope_half.v](../rtl/SMC/janus/janus_rope_half.v) · [board_runners.py L1551](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1551) |
| L05 KV Cache 读写 | **修改复用** | 主机缓存、KV 控制器、LDB/STB | 按分支、层、K/V、位置分区，维护有效长度，禁止越界。 | 重写 HBM 地址和 UR 分块搬运，避免 8 位 bank 内地址回绕。 | CPU | [janus_kv_cache L22](../control/tvgen/op/janus_kv_cache/janus_kv_cache_op.cpp#L22) · [janus_op_common.h L87](../control/tvgen/op/common/janus_op_common.h#L87) · [janus_kv_cache_ctrl.v](../rtl/SMC/janus/janus_kv_cache_ctrl.v) |
| L06 QKᵀ 与缩放 | **修改复用** | 主机 matmul_qk、FP16 MatMul | 16 头逐行点积，乘 1/√128，补齐多头及多 query 参考。 | 按 K=128 切分或补齐，接 K 转置读取、分块求和及缩放。 | CPU | [janus_attention L24](../control/tvgen/op/janus_attention/janus_attention_op.cpp#L24) · [matmul_f16 L1694](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp#L1694) · [host_ops.py](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/host_ops.py) |
| L07 因果与有效长度 Mask | **修改复用** | AddDecodeRunner 支持广播 | 生成正确位置的 mask，单路 decode 为 16×1024，预填充分块。 | 复用 FPADD，对齐填充区与因果边界，双路分开发射。 | CPU | [board_runners.py L1679](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1679) · [add](../control/tvgen/op/add/add_op.cpp) |
| L08 注意力 Softmax | **修改复用** | softmax LSU 长行三遍算法 | 对 1024 列做全行最大值、指数和与归一化，屏蔽无效位置。 | 接通分段暂存、跨段归约和输出路由，核查 VIN/VOUT 限制。 | CPU | [softmax_lsu L1377](../control/tvgen/load_store_v3/softmax/softmax_lsu_op.cpp#L1377) · [README.md](../control/tvgen/load_store_v3/softmax/README.md) · [softmax](../control/tvgen/op/softmax/softmax_op.cpp) |
| L09 Attention × V 与合头 | **修改复用** | 主机 matmul_xv、FP16 MatMul | 逐头按有效长度加权求和，合成 2048 维。 | 补 V 的分块读取、跨块累加、合头写回，替代预留事件。 | CPU | [janus_attention L47](../control/tvgen/op/janus_attention/janus_attention_op.cpp#L47) · [host_ops.py](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/host_ops.py) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) |
| L10 FFN Gate / Up 投影 | **修改复用** | W4 gate_up runner | 两套 2048→5632 权重，各按 K 分 8 块、N 分 176 块。 | 沿用 W4 乘加，分开保存两路结果。 | FPGA | [matmul_nt_w4f16 L1609](../control/tvgen/op/matmul_nt_w4f16/matmul_nt_w4f16_op.cpp#L1609) · [board_runners.py L828](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L828) |
| L11 SiLU / Swish | **修改复用** | silu、sigmoid、mul 和主机实现 | 重做 5632 维分块、尾部与调度，VQ 也可复用。 | 优先沿用既有微码，核对分段输入与输出顺序。 | CPU | [silu](../control/tvgen/op/silu/silu_op.cpp) · [silu_lsu](../control/tvgen/load_store_v3/silu/silu_lsu_op.cpp) · [host_ops.py](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/host_ops.py) |
| L12 Gate × Up | **修改复用** | MulDecodeRunner 固定元数据 | 把 11008 改成 5632，重建长度及两路缓冲布局。 | 共用 B03，校验尾块有效通道。 | FPGA | [board_runners.py L459](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L459) · [mul](../control/tvgen/op/mul/mul_op.cpp) |
| L13 FFN Down 投影 | **修改复用** | W4 down runner | 5632→2048，K 分 22 块、N 分 64 块，重建 scale 和零点索引。 | 沿用 W4 乘加，验证第 22 块累加与写回。 | FPGA | [board_runners.py L828](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L828) · [matmul_nt_w4f16](../control/tvgen/op/matmul_nt_w4f16/matmul_nt_w4f16_op.cpp) |
| L14 文本 LM Head | **修改复用** | LmheadRunner、FP16 MatMul | 从 4096→32000 改为 2048→102400，更新权重分区和读回长度。 | 复用点积，逐块清累加器，连续两次不同输入检查残留。 | CPU | [board_runners.py L703](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L703) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [llama2_hybrid.py L44](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/llama2_hybrid.py#L44) |
| L15 文本贪心选词 Argmax | **需要新写** | 原主机 argmax 可直接用于文本 | 主机保留贪心选词，102400 类中返回最大项的索引。 | 全上板需补跨块最大值与索引同步归约，约定并列时取首项。 | CPU | [runtime.py](../reference/runtime.py) · [llama2_hybrid.py](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/llama2_hybrid.py) · [softmax](../control/tvgen/op/softmax/softmax_op.cpp) |

### 图像生成

| 编号与算子 | 结论 | 可以沿用 | C++ / 调度要做什么 | RTL / 数据通路要做什么 | 首版 | 代码依据 |
|---|---|---|---|---|---|---|
| G01 生成头 FC1 / FC2 | **修改复用** | matmul_f16、janus_gen_head 控制框架 | 补两层权重、偏置和真实参考值。2048→2048→GELU→16384。 | 调用两次矩阵核并接 G02，每步每路产生一组 logits。 | CPU | [janus_gen_head L30](../control/tvgen/op/janus_gen_head/janus_gen_head_op.cpp#L30) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [components.py](../reference/components.py) |
| G02 GELU 激活 | **需要新写** | NumPy 有 tanh 近似，现有 SiLU 不能替代 | 新增 GELU 参考与 OpBase，对照官方激活验证近似误差。 | 先尝试多项式或查表序列，生成头、两种对齐器、视觉 MLP 共用。 | CPU | [ops.py](../reference/ops.py) · [sigmoid](../control/tvgen/op/sigmoid/sigmoid_op.cpp) · [components.py](../reference/components.py) |
| G03 CFG 引导合并 | **修改复用** | janus_cfg、Sub、MulScalar、Add | 按 16384 类计算 u + s×(c−u)，比较 FP32 参考和 FP16 逐步舍入。 | 复用流式 CFG 核，分块装载条件与无条件向量，修正路由。 | CPU | [janus_cfg](../control/tvgen/op/janus_cfg/janus_cfg_op.cpp) · [janus_cfg.v](../rtl/SMC/janus/janus_cfg.v) · [ops.py](../reference/ops.py) |
| G04 温度缩放与采样 Softmax | **修改复用** | MulScalar、softmax LSU | 温度大于零时按 1/T 缩放，16384 类必须共享全局归一化分母。 | 扩展到跨 bank 或外存分块，不能把各段独立归一化。 | CPU | [README.md](../control/tvgen/load_store_v3/softmax/README.md) · [mul_scalar](../control/tvgen/op/mul_scalar/mul_scalar_op.cpp) · [ops.py](../reference/ops.py) |
| G05 图像 Token 随机采样 | **需要新写** | 主机 sample_categorical 可作参考 | 每步只采一个 ID，保存种子，检查分布、边界和概率总和。 | 全上板需随机数、累积概率和阈值选址，不能用贪心选词替代。 | CPU | [ops.py](../reference/ops.py) · [runtime.py](../reference/runtime.py) |
| G06 图像 ID 回嵌 | **修改复用** | janus_token_embed 和 L01 共用查表方案 | 加载生成专用 16384×8 表，拒绝非法 ID，去掉缺权重补零路径。 | 将 EMBED_DIM 设为 8，接 L01 的动态地址，一行一个 128 位字。 | CPU | [janus_token_embed](../control/tvgen/op/janus_token_embed/janus_token_embed_op.cpp) · [janus_token_embed_ctrl.v](../rtl/SMC/janus/janus_token_embed_ctrl.v) · [components.py](../reference/components.py) |
| G07 生成对齐 MLP | **修改复用** | FP16 MatMul、G02 | 新增两层调度和权重，8→2048→GELU→2048，结果送回两路。 | 首层 K=8 需小矩阵路径或补零，第二层按常规分块。 | CPU | [matmul_f16 L1694](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp#L1694) · [components.py](../reference/components.py) · [iq_map.py](../reference/iq_map.py) |
| G08 CFG 双分支与 576 步回送 | **需要新写** | runtime 有双分支模拟循环 | 按官方规则构造无条件输入，首步取 prefill 末隐态，后续两路共享采样 ID。 | 若下沉控制，新增分支切换、缓存隔离和生成结束握手。 | CPU | [runtime.py](../reference/runtime.py) · [backends.py](../reference/backends.py) · [janus_gen_head](../control/tvgen/op/janus_gen_head/janus_gen_head_op.cpp) |

### 视觉理解

| 编号与算子 | 结论 | 可以沿用 | C++ / 调度要做什么 | RTL / 数据通路要做什么 | 首版 | 代码依据 |
|---|---|---|---|---|---|---|
| V01 图像预处理 | **需要新写** | 已有 RGB 输入形状检查 | 按官方处理器做尺寸调整、填充和归一化，输出 3×384×384。 | 首版由主机完成，全上板另补像素重采样与边界控制。 | CPU | [components.py](../reference/components.py) · [runtime.py](../reference/runtime.py) |
| V02 Patch Embedding | **修改复用** | janus_siglip_patch、FP16 MatMul | 将无重叠 16×16×3 块排成 576×768，投影到 1024 并加偏置。 | 补像素重排，分离每块 96 个输入字与 128 个输出字的有效信号。 | CPU | [janus_siglip_patch](../control/tvgen/op/janus_siglip_patch/janus_siglip_patch_op.cpp) · [janus_siglip_patch_ctrl.v](../rtl/SMC/janus/janus_siglip_patch_ctrl.v) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) |
| V03 视觉位置向量相加 | **直接复用** | Add 与固定位置表 | 按 24×24 顺序加载 576×1024 绝对位置表，与 patch 输出同形相加。 | 沿用 B01 和固定搬运，分块对齐位置序号。 | CPU | [add](../control/tvgen/op/add/add_op.cpp) · [lsu_op_base.cpp](../control/tvgen/load_store_v3/lsu_op_base.cpp) |
| V04 LayerNorm | **需要新写** | 主机 layernorm、归约、Sub、Rsqrt、Mul、Add | 按每个 token 的 1024 通道减均值、求方差，再乘 γ 加 β。 | 新增两遍归约及广播调度，可沿用算术单元。 | CPU | [ops.py](../reference/ops.py) · [fp32_adder_tree_8_inputs_pipeline_8to1.v](../rtl/SMC/fp32addtree8to1/fp32_adder_tree_8_inputs_pipeline_8to1.v) · [rsqrt](../control/tvgen/op/rsqrt/rsqrt_op.cpp) |
| V05 视觉 QKV 与输出投影 | **修改复用** | FP16 MatMul、Add | 1024→3072 后拆为 Q/K/V，16 头各 64 维，输出投影 1024→1024。 | 复用矩阵核，补权重、偏置与头维重排。 | CPU | [matmul_f16 L1694](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp#L1694) · [add](../control/tvgen/op/add/add_op.cpp) |
| V06 视觉双向注意力 | **修改复用** | L06、L08、L09 的矩阵和 Softmax 方案 | 16 头，按 1/√64 缩放，每头 576×576，无因果掩码。 | 按 query 分块，保留全行归一化，累加 V 后合头。 | CPU | [ops.py](../reference/ops.py) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [README.md](../control/tvgen/load_store_v3/softmax/README.md) |
| V07 视觉 MLP | **修改复用** | FP16 MatMul、Add、G02 | 对 576 行执行 1024→4096→GELU→1024，加偏置并保留残差。 | 复用投影核与残差加，中间结果分块暂存。 | CPU | [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [iq_map.py](../reference/iq_map.py) |
| V08 视觉对齐 MLP | **修改复用** | janus_vision_align 仅含一次投影 | 补全 1024→2048→GELU→2048，替换缺权重时复制输入的逻辑。 | 区分首层 128 个输入字和 256 个输出字，再接第二层。 | CPU | [janus_vision_align L55](../control/tvgen/op/janus_vision_align/janus_vision_align_op.cpp#L55) · [janus_vision_align_ctrl.v](../rtl/SMC/janus/janus_vision_align_ctrl.v) · [components.py](../reference/components.py) |
| V09 图文占位替换 Scatter | **需要新写** | select_int 切片、cat 拼接可借用 | 校验图像占位数，把 576 个视觉向量按掩码写回文本嵌入序列。 | 新增索引写入或离线生成搬运表，校验位置和序列总长。 | CPU | [select_int](../control/tvgen/op/select_int/select_int_op.cpp) · [cat_lsu](../control/tvgen/load_store_v3/cat/cat_lsu_op.cpp) · [backends.py](../reference/backends.py) |

### VQ 解码

| 编号与算子 | 结论 | 可以沿用 | C++ / 调度要做什么 | RTL / 数据通路要做什么 | 首版 | 代码依据 |
|---|---|---|---|---|---|---|
| D01 VQ 码本 Gather 与重排 | **修改复用** | janus_vq_decode 的参考计算只到 latent | 使用独立的 16384×8 码本，576 个 ID 重排为 1×8×24×24。 | 接 L01 动态查表，分块写回并转换通道顺序。 | CPU | [janus_vq_decode L64](../control/tvgen/op/janus_vq_decode/janus_vq_decode_op.cpp#L64) · [janus_vq_decode_ctrl.v](../rtl/SMC/janus/janus_vq_decode_ctrl.v) |
| D02 码本 L2 归一化 | **修改复用** | 平方、求和、Rsqrt、Mul | 固定码本按行离线归一化，核对范数下限，勿使用均方替代平方和。 | 离线处理后无需在线核，动态码本可复用归约链。 | 离线 | [ops.py](../reference/ops.py) · [rsqrt](../control/tvgen/op/rsqrt/rsqrt_op.cpp) · [fp32_adder_tree_8_inputs_pipeline_8to1.v](../rtl/SMC/fp32addtree8to1/fp32_adder_tree_8_inputs_pipeline_8to1.v) |
| D03 1×1 Conv / post_quant_conv | **修改复用** | FP16 MatMul 与 Add | 将像素作矩阵行，8→256，复用到捷径及注意力的 1×1 投影。 | 调整通道布局和短 K 尾块，复用矩阵核，无需滑窗。 | CPU | [matmul_f16 L1694](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp#L1694) · [janus_vq_decode](../control/tvgen/op/janus_vq_decode/janus_vq_decode_op.cpp) |
| D04 3×3 Conv 含 RGB 输出层 | **需要新写** | 旧矩阵核可计算展开后的点积 | 补卷积权重布局、步长、边界补零和偏置，覆盖末层 128→3。 | 新增行缓冲或分块 im2col 窗口，复用乘加，屏蔽 RGB 尾通道。 | CPU | [iq_map.py](../reference/iq_map.py) · [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [components.py](../reference/components.py) |
| D05 GroupNorm32 | **需要新写** | 归约、Sub、Rsqrt、Mul、Add | 每样本按 32 组统计组内通道及 H×W，ε=1e-6，逐通道仿射。 | 新增跨块统计、回读和广播调度，复用 FP32 归约。 | CPU | [iq_map.py](../reference/iq_map.py) · [fp32_adder_tree_8_inputs_pipeline_8to1.v](../rtl/SMC/fp32addtree8to1/fp32_adder_tree_8_inputs_pipeline_8to1.v) · [rsqrt](../control/tvgen/op/rsqrt/rsqrt_op.cpp) |
| D06 VQ 空间注意力 | **修改复用** | D03、QK、Softmax、×V | 按通道数缩放，在 24×24 空间做 576×576 非因果注意力并加残差。 | 重排空间维与通道维，复用矩阵、归约和加法核。 | CPU | [matmul_f16](../control/tvgen/op/matmul_f16/matmul_f16_op.cpp) · [README.md](../control/tvgen/load_store_v3/softmax/README.md) · [ops.py](../reference/ops.py) |
| D07 最近邻 2× 上采样 | **需要新写** | 主机 nearest_upsample_2x、LDB/STB | 按行列各复制两次，逐级从 24×24 放大到 384×384。 | 新增行重放和像素复用地址序列，无需插值乘法器。 | CPU | [ops.py](../reference/ops.py) · [lsu_op_base.cpp](../control/tvgen/load_store_v3/lsu_op_base.cpp) |
| D08 RGB 缩放、裁剪与 uint8 | **需要新写** | MulScalar、Add、浮点转整数 | 按官方输出顺序缩放到 0～255，饱和裁剪、截断并排成 RGB。 | 补无符号饱和和三通道打包，核对边界及舍入规则。 | CPU | [fpto_int.v](../rtl/SMC/fpto_int/fpto_int.v) · [mul_scalar](../control/tvgen/op/mul_scalar/mul_scalar_op.cpp) · [components.py](../reference/components.py) |

## 联调前需要解决的问题

以下是跨算子的集成问题，未重复计入上表。验收列给出建议测试，实际已执行的检查另列在文末。

| 编号与问题 | 现状 | 改动建议 | 最小验收用例 | 依据 |
|---|---|---|---|---|
| S01 SMI 指令与顶层 | smi_top 默认 94 路，合法编号 0～93。94 被生成头和 Patch 共用，95 被注意力与视觉对齐共用，96 被注意力与查表共用，97、98 用于 VQ。 | 优先拆成现有 IQ 序列。若扩展则定义无歧义的编号和载荷，连通译码与完成信号。 | 逐个算子记录 IQ、目标端口和写回，确认没有丢指令或错误触发。 | [smi_top.v L21](../rtl/SMI/smi_top.v#L21) · [iq_id_defs.h L82](../control/tvgen/iq/iq_id_defs.h#L82) · [janus_smi_smc_top.sv](../rtl/Top/janus_smi_smc_top.sv) · [janus_stream_top.sv](../rtl/SMC/janus/janus_stream_top.sv) |
| S02 RtoVR 路由 | Janus 使用的别名 28、29、30 与按输出端口偏移得到的编号不符。 | 按 28 + 端口号核对 FPMUL 的 31/32、FPADD 的 33/34、UR 写口 0 的 63，并检查源选择和使能。 | 先用已知向量跑一次加、乘和写回，逐拍查路由与有效位。 | [iq_id_defs.h L40](../control/tvgen/iq/iq_id_defs.h#L40) · [smi_top.v L1074](../rtl/SMI/smi_top.v#L1074) · [RtoVR.v L109](../rtl/SMC/RtoVR/RtoVR.v#L109) · [RtoVR.v L141](../rtl/SMC/RtoVR/RtoVR.v#L141) |
| S03 权重与矩阵内核 | 模型使用 BF16 权重。Llama Demo 的 AWQ 组长为 128，W4 LSU 外部量化数据的默认组长为 64。 | 明确量化方案与组长，重排 qweight、scale、零点及半字节顺序，生成 Janus 专用 IQ。 | 每类权重先比一块 32 列的反量化值，再比整层输出。检查末块和多次发射时累加清零。 | [matmul_nt_w4f16_lsu_op.h L211](../control/tvgen/load_store_v3/MatMul_NT_w4f16/matmul_nt_w4f16_lsu_op.h#L211) · [matmul_nt_w4f16_lsu L289](../control/tvgen/load_store_v3/MatMul_NT_w4f16/matmul_nt_w4f16_lsu_op.cpp#L289) · [weights.py](../reference/weights.py) · [matmul_nt_w4f16 L1605](../control/tvgen/op/matmul_nt_w4f16/matmul_nt_w4f16_op.cpp#L1605) |
| S04 RMSNorm 数值 | 旧常量为 1/4096 和 1e-5。Janus 当前控制和 RTL 依赖外部 inv_rms。 | 项目口径采用 1/2048 和 1e-6，补齐从输入直接求 inv_rms 的整条链。 | 输入全 0.001 且 γ=1 时，FP16 参考约 0.703。旧 ε 约 0.301，另测全零和大值。 | [board_runners.py L1595](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/board_runners.py#L1595) · [janus_rmsnorm L48](../control/tvgen/op/janus_rmsnorm/janus_rmsnorm_op.cpp#L48) · [janus_rmsnorm.v](../rtl/SMC/janus/janus_rmsnorm.v) |
| S05 RoPE 排列 | 当前 Janus C++ 参考与流式核采用相邻配对。参考权重布局要求按每头前后半区配对。 | 沿用 GPLPU rotate_half，在 Q、K 上分别执行。若用 janus_rope_half，需另接 i_x_half。 | 单头输入 0～127，cos=0、sin=1，首项应为 −64，相邻配对会得到 −1。 | [janus_rope L44](../control/tvgen/op/janus_rope/janus_rope_op.cpp#L44) · [janus_rope.v](../rtl/SMC/janus/janus_rope.v) · [janus_rope_half.v](../rtl/SMC/janus/janus_rope_half.v) · [rotate_half_lsu](../control/tvgen/load_store_v3/rotate_half/rotate_half_lsu_op.cpp) |
| S06 缓存地址与容量 | 每个 K 或 V 向量是 256 个 128 位字。C++ 取地址低 8 位，同一 bank 中相邻 token 的首地址都为 0。 | 按分支、层、K/V 和位置分配 HBM，UR 只装当前块。独立的 18 位 RTL 缓存接口未接入该 IQ 路径。 | 向位置 0、1、255、256、1023 写不同值，交错读取两个分支和不同层，核对隔离并拒绝越界。 | [janus_kv_cache L24](../control/tvgen/op/janus_kv_cache/janus_kv_cache_op.cpp#L24) · [janus_op_common.h L92](../control/tvgen/op/common/janus_op_common.h#L92) · [janus_kv_cache_ctrl.v](../rtl/SMC/janus/janus_kv_cache_ctrl.v) |
| S07 Attention 与长行 | C++ 参考只算一个头和一个 query，编译仍发预留事件。长行 Softmax 在 VIN/VOUT 模式下回退直连。 | 先保持主机计算，再接多头、掩码、跨块归一化和 V 累加，分别验证因果和双向模式。 | 覆盖 127、128、129、576、1024 列。非空行概率和接近 1，屏蔽位为 0，结果按头对照。 | [janus_attention L55](../control/tvgen/op/janus_attention/janus_attention_op.cpp#L55) · [softmax_lsu L1377](../control/tvgen/load_store_v3/softmax/softmax_lsu_op.cpp#L1377) · [README.md](../control/tvgen/load_store_v3/softmax/README.md) |
| S08 真实权重与输出 | 生成头参考透传输入，视觉对齐只有一层，Patch 缺权重时用均值，VQ 只查表。多个 Python 组件返回零。 | 逐层加载权重，区分生成回嵌表与 VQ 码本。先验证首步，再验证两路同步回送。 | 对照官方首步 16384 类 logits、下一步 2048 维输入及 576 个码的解码图像。 | [janus_gen_head L30](../control/tvgen/op/janus_gen_head/janus_gen_head_op.cpp#L30) · [janus_vision_align L55](../control/tvgen/op/janus_vision_align/janus_vision_align_op.cpp#L55) · [janus_siglip_patch L96](../control/tvgen/op/janus_siglip_patch/janus_siglip_patch_op.cpp#L96) · [janus_vq_decode L64](../control/tvgen/op/janus_vq_decode/janus_vq_decode_op.cpp#L64) · [components.py](../reference/components.py) |
| S09 图文输入与预填充 | 工程 prompt_max=256。单图有 576 个视觉位置，模拟后端只按文本 ID 长度更新缓存。 | 图文替换后按实际总长分块预填充，计入特殊符号与生成余量。补独立的输入、输出读写使能。 | 检查 576 个占位位置，跨块位置编码连续。Patch 输入与输出各 96/128 字，对齐首层各 128/256 字。 | [janus_pro_1b.json](../configs/janus_pro_1b.json) · [backends.py](../reference/backends.py) · [janus_siglip_patch_ctrl.v](../rtl/SMC/janus/janus_siglip_patch_ctrl.v) · [janus_vision_align_ctrl.v](../rtl/SMC/janus/janus_vision_align_ctrl.v) |

**两个容量约束**

- 项目配置的 `kv_max=1024` 是首版缓存预算，模型的最大位置数为 16384。按 FP16 估算，单分支 K/V 是 `24 × 2 × 1024 × 2048 × 2 B = 192 MiB`，CFG 双分支约 384 MiB，另计对齐、权重和临时缓冲。Llama Demo 的固定长度为 256。
- 文生图中 256 个提示位置加 576 步约 832 个位置。图生文中必须按占位替换后的总长度规划分块，单个图像的 576 个向量已超过当前 256 的预填充规格。不能只计文本 ID。

## 推荐实施顺序

1. **先验证语言单层。** 用真实权重建立 CPU 参考，固定同一输入。验证 S01～S06，再依次比较 2048 维 RMSNorm、单个 Q 投影、RoPE、残差与 5632 维 FFN。优先沿用原有 IQ，不依赖未解码的编号。
2. **跑通文字生成图像。** 扩展到 24 层，两路 KV 分开，首步从提示词末位产生 logits。生成头、GELU、CFG、采样和 VQ 先放主机，比较两路 logits、回送向量和最终图像。文生图不依赖文本 LM Head 和 SigLIP。
3. **按需求迁移视觉与图像解码。** 图生文先接 SigLIP、视觉对齐、占位替换和文本 LM Head。若瓶颈在 VQ，优先实现 3×3 窗口和 GroupNorm32，再处理上采样与 RGB 输出。

### 当前可省略的工作

- 文本选词按项目现用的贪心 Argmax 统计。Top-k 和 Top-p 属于可选策略，若要在 FPGA 上支持，还需增加候选筛选或排序、累积概率和重归一化。图像生成仍按官方流程执行随机采样。
- 默认 SigLIP 路径不需要 Attention Pooling，未配置 LayerScale 时为恒等映射。推理关闭 Dropout 和 DropPath。
- 纯图像生成解码不使用 VQ Encoder、编码侧 `quant_conv`、码本最近邻 Argmin 或训练损失，保留解码侧 `post_quant_conv`。

## 已执行的检查与限制

用 NumPy 固定随机种子 2026，在本地做了 17 组数值对照。下面是本次样例的最大绝对误差。数据为合成输入，未加载 Janus 权重。

| 对照对象 | 组数 | 测试范围 | 最大绝对误差 |
|---|---:|---|---:|
| GPLPU 主机实现与 Janus 参考 | 5 | Add、同 ε 的 RMSNorm、SiLU、门控乘、半区 RoPE | 0 |
| 语言注意力 | 4 | 16 头，1×1024，QK、Mask、Softmax、×V | 0 |
| 视觉注意力 | 3 | 16 头，576×576，每头 64 维，QK、Softmax、×V | 0 |
| GPLPU W4 主机实现与显式反量化点积 | 3 | QKVO、Gate/Up、Down 各 32 列，K=2048 或 5632，组长 128 | 0 |
| 查表与引导公式 | 2 | 合法 ID 的 8 维查表，16384 类 CFG 对照显式 FP32 公式 | 0 |

测试基于 [host_ops.py](https://github.com/recliners/GPLPU1.0/blob/f9f9430bdd0245b2870f2ba9b9c77a6501e8584a/Llama2_demo/host_ops.py) 和 [ops.py](../reference/ops.py)。RoPE 对照使用 Python 半区实现，未运行相邻配对 RTL。W4 只覆盖列切片。

项目自带的 [工程检查](../scripts/check_package.py)、[参考框架检查](../scripts/check_reference.py) 和 [数学恒等式测试](../scripts/test_math.py) 均通过。现有 RoPE 恒等式测试只取 sin=0、cos=1，无法区分两种配对，需另做 S05 的非零角用例。尚未验证 C++ 编译、RTL 仿真、Vivado 综合、时序或 U280 实板运行。

## 官方资料

- [Janus-Pro-1B 配置](https://huggingface.co/deepseek-ai/Janus-Pro-1B/blob/main/config.json)，语言主干、词表与各分支尺寸。
- [多模态模型](https://github.com/deepseek-ai/Janus/blob/main/janus/models/modeling_vlm.py)，生成头、图像查表与占位替换。
- [两层对齐器](https://github.com/deepseek-ai/Janus/blob/main/janus/models/projector.py)，图像与视觉特征投影。
- [SigLIP](https://github.com/deepseek-ai/Janus/blob/main/janus/models/siglip_vit.py)，视觉注意力和 MLP。
- [视觉编码入口](https://github.com/deepseek-ai/Janus/blob/main/janus/models/clip_encoder.py)，视觉特征选择。
- [VQ 解码](https://github.com/deepseek-ai/Janus/blob/main/janus/models/vq_model.py)，码本、卷积、归一化与上采样。
- [官方采样流程](https://github.com/deepseek-ai/Janus/blob/main/generation_inference.py)，双分支引导、采样和 RGB 输出。
