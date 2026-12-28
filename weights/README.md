# Weight conversion boundary

Janus-Pro-1B checkpoint 的语言主干通常以 BF16 dense 权重提供。GPLPU 的
Llama 路径使用 AWQ W4 和 FP16 scale/zero-point 数据布局，两者之间需要单独
完成量化校准和 UR/HBM 物理打包。

本目录暂不放入大体积 checkpoint。建议保留以下中间文件：

```text
original_bf16/
awq_w4/
packed_hbm/
golden_tensors/
```

每个 tensor 需要记录 shape、dtype、量化 group size、scale、zero point、
bank、word stride 和 SMC 分片信息。
