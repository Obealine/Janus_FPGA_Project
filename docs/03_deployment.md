# FPGA 部署步骤

## 阶段一

使用 Python 参考框架验证 Janus 的张量形状、IQ 合同和数据流。

## 阶段二

使用 `rtl/janus_standalone.f` 在 Vivado 或 Verilator 中编译独立 RTL，验证
`janus_smi_smc_top` 的 RMSNorm、RoPE 和 CFG 流水线。

## 阶段三

在 C++17 环境编译 `control/tvgen`，检查 IQ 文件、输入 bin 和 golden bin。

## 阶段四

接入真实 SMI AXI 下载路径，并把保留 IQ 94 以上的 Janus 控制流映射到
SMI 指令译码器。

## 阶段五

接入以下模型级模块：

```text
W4 MatMul
FP32 reduction/rsqrt
Attention softmax/V accumulation
2048→8→16384 generation head
SigLIP
VQ Decoder
```

## 阶段六

完成 BF16 checkpoint 到 AWQ W4、UR/HBM 分块、U280 综合、时序分析和 CPU/RTL/FPGA
逐层 golden 对拍。
