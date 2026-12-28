# TVGen 算子示例

这些命令使用 `--random`，不会写入模型权重。参数只是用来检查调度、数据序列化和 Golden 流程。

```bash
cd control/tvgen
make
./out/janus_tvgen --random --operator janus_rmsnorm --dtype fp16 --output out/rmsnorm
./out/janus_tvgen --random --operator janus_rope --dtype fp16 --output out/rope
./out/janus_tvgen --random --operator janus_attention --dtype fp16 --output out/attention
./out/janus_tvgen --random --operator janus_cfg --dtype fp16 --output out/cfg
./out/janus_tvgen --random --operator janus_siglip_patch --dtype fp16 --output out/siglip_patch
./out/janus_tvgen --random --operator janus_vision_align --dtype fp16 --output out/vision_align
./out/janus_tvgen --random --operator janus_token_embed --dtype int32 --output out/token_embed
./out/janus_tvgen --random --operator janus_vq_decode --dtype int32 --output out/vq_decode
```

默认的 SigLIP 随机图像是 384x384，生成的输入较大。首次调试可以在 JSON 请求的 `parameters` 中把 `image_size`、`patch_size` 和 `vision_width` 改成小尺寸。

`janus_token_embed` 和 `janus_vq_decode` 只生成 token/codebook lookup 的控制流。完整 embedding 权重和 VQ decoder 权重应由权重转换工具写入 `other.bin` 或独立 HBM 文件。
