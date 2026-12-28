# GPLPU Janus 代码框架

本次生成的代码已经按 GPLPU 的两层目录放置。

## RTL 层

路径是 `GPLPU1.0/Chip architecture/src/SMC/janus/`。核心算子包括 FP16
向量加法、FP16 向量乘法、RMSNorm、RoPE、CFG、K/V Cache、Attention 地址
控制和图像 token 生成控制。所有算术模块都是时钟同步的 Verilog，复用
GPLPU 现有 `fp16_adder_pipeline` 和 `fp16_multiplier`，并已经加入
`smc_rtl_f.f`。

## C++ 控制层

路径是 `GPLPU1.0/Complier/tvgen/op/`。每个 `janus_*` 目录都有与 GPLPU
相同的 `.h/.cpp` 算子结构，继承 `OpBase`，实现 `compile`、golden、数据
生成和随机请求填充，并使用 `REGISTER_OP` 注册。

## 当前可直接检查的内容

电脑没有 g++、Vivado 或 Verilator，因此没有安装依赖。可以运行

```powershell
C:\Users\21491\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe .\Janus_demo\check_gplpu_janus.py
```

脚本只检查源文件、模块声明、括号结构、主 RTL 文件列表和 `OpBase` 接口，
不会伪装成综合结果。

## 接入 FPGA 前还需要做的工作

1. 在 `SMC_ALL.sv` 或 SMI-IQ 解码器中接入 `janus_stream_top` 以及保留 IQ
   94 以上的控制流。
2. 将 Janus 权重从 BF16 checkpoint 转成 GPLPU 使用的 AWQ W4 和 UR/HBM
   分块布局。
3. 用实际的 FP32 adder-tree 和 rsqrt IQ 计算 `i_inv_rms`。
4. 为 Attention 的 softmax、V 累加和图像生成头接入对应的矩阵乘法 IQ。
5. 在目标 U280 工程中运行 RTL 仿真、综合、时序分析和 golden 对拍。

这几项是硬件项目的集成步骤，当前源码已经提供了可复用的算术、调度和
控制边界，但尚未声称已经生成完整 Janus bitstream。
