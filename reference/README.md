# Janus-Pro-1B FPGA 框架

这是基于 GPLPU1.0 Llama2 Demo 的 Janus-Pro-1B 框架。当前版本不依赖
PyTorch、Transformers、safetensors 或 FPGA 驱动。NumPy dry-run 用于检查模型
维度、算子契约、CFG 双分支、KV Cache 和 SigLIP/VQ 接口。

## 当前实现内容

- Janus-Pro-1B 配置
- 语言主干算子契约
- SigLIP 和 VQ Decoder 的算子契约
- CPU 算子 golden 的基础实现
- 条件/无条件两路 CFG 调度
- 两路 KV Cache 状态
- CPU dry-run 组件
- GPLPU FPGA 后端接入接口
- 权重格式检查和第一阶段量化计划接口

组件中的权重计算使用零值占位，便于没有模型环境时做 shape 检查。真实 Janus
权重、AWQ 转换和 U280 IQ runner 需要在后续接入。

## 不安装依赖时的检查

从工作区根目录运行：

```text
python scripts/check_reference.py
```

也可以运行 CLI：

```text
python reference/run_janus.py --mode text-to-image --image-tokens 4
python reference/run_janus.py --mode image-to-text
```

## 和 GPLPU1.0 的对应关系

| 本框架 | GPLPU1.0 参考 |
|---|---|
| `iq_map.py` | `Llama2_demo/iq_map.py` |
| `backends.py` | `Llama2_demo/llama2_hybrid.py` 的 backend dispatch |
| `runtime.py` | `Llama2_demo/llama2_hybrid.py` 的前向编排 |
| `ops.py` | `Llama2_demo/test/operators.py` 和 `host_ops.py` |
| `weights.py` | `Llama2_demo/llama2.py` 的权重装载逻辑 |
| `GplpuJanusBackend` | `Llama2_demo/board_runners.py` 的 runner 接口 |

## 后续接入顺序

1. 用官方 Janus-Pro-1B 建立 CPU golden。
2. 将 `MockLanguageBackend` 换成 Janus 维度的 GPLPU runner。
3. 先接入 Llama Decode 的 W4 MatMul、RMSNorm、RoPE、Add 和 KV Cache。
4. 接入生成头和图像 Token 对齐器。
5. 将 CFG、采样和 VQ Decoder 保留在 CPU 完成首个闭环。
6. 再迁移 SigLIP 和 VQ Decoder 的卷积、归一化和注意力算子。
