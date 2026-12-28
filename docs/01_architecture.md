# Janus FPGA 项目层级架构

## 模型层

```text
Janus-Pro-1B
├─ Llama 类语言主干
│  ├─ Embedding
│  ├─ RMSNorm
│  ├─ RoPE
│  ├─ Attention
│  ├─ MLP
│  └─ LM Head
├─ SigLIP 视觉理解分支
├─ Vision Projector
├─ Image Token Generation Head
├─ CFG 双分支推理
└─ VQ Decoder
```

## FPGA 层

```text
Host / C++ TVGen
        ↓ IQ、数据和权重
SMI
        ↓ CRU 控制信号
SMC
        ↓ UR、RtoVR、FPADD、FPMUL、MatMul
HBM / DDR / UR
```

SMI 负责 AXI 接口、寄存器、IQ 队列、延迟调度、指令译码和 CRU 输出。
SMC 负责 UR、RtoVR、向量寄存器、浮点计算、数据搬运和结果写回。

## 当前独立顶层

```text
janus_smi_smc_top
 ├─ janus_smi_ctrl
 └─ janus_stream_top
    ├─ janus_rmsnorm
    ├─ janus_rope
    └─ janus_cfg
```

## 执行流程

```text
模型计算图
 → C++ OpBase
 → IQ 文件和数据 bin
 → SMI
 → CRU
 → SMC
 → UR/HBM
 → 输出和 golden 对拍
```
