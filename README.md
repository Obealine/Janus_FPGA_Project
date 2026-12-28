# Janus FPGA Project

这是当前工作区中唯一保留的 Janus-Pro-1B FPGA 项目版本。

GPLPU1.0 原始工程保持在上级目录，未被修改。这个目录提供可以独立打包的
Janus 代码、SMI/SMC RTL、C++ 控制层、Python 参考框架、模型配置和检查脚本。

## 目录结构

```text
Janus_FPGA_Project/
├─ rtl/
│  ├─ SMI/       GPLPU SMI、IQ、AXI wrapper 和 Janus SMI shell
│  ├─ SMC/       GPLPU SMC 全部模块和 janus/ RTL
│  ├─ DW_axi_gs/ SMI 所需的 DW AXI 基础模块
│  ├─ Top/       janus_smi_smc_top.sv
│  └─ janus_standalone.f
├─ control/
│  └─ tvgen/     C++ OpBase 算子和最小依赖
├─ reference/    无 PyTorch 依赖的 Python 参考框架
├─ configs/      Janus 和 Llama2 参考配置
├─ docs/         架构、算子和部署说明
├─ weights/      权重转换和布局说明
└─ scripts/      Python 检查脚本
```

## 独立顶层

顶层模块是 `janus_smi_smc_top`。

```text
janus_smi_ctrl
       ↓
janus_stream_top
       ├─ RMSNorm
       ├─ RoPE
       └─ CFG
```

`i_op` 的取值为 0 RMSNorm、1 RoPE、2 CFG。`i_start` 建议先单独拉高一个
时钟，再发送第一拍数据。`i_op` 需要保持到最后一个输出 word。

## 检查

当前电脑没有安装额外工具。可以直接运行：

```powershell
python .\scripts\check_package.py
python .\reference\check_framework.py
```

脚本只做源文件、文件列表、接口和 Python dry-run 检查。Vivado、Verilator
和 C++17 编译需要在目标开发环境中执行。

## 集成边界

当前版本提供 P0 RTL 和控制层边界。RMSNorm 的 FP32 reduction/rsqrt、完整
Attention softmax/V 累加、Janus 生成头矩阵乘、SigLIP、VQ Decoder、权重
量化和 U280 bitstream 仍需要按 `docs/03_deployment.md` 接入。
