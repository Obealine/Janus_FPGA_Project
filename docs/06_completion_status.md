# Janus TVGen 补全说明

本次补全将 Janus 控制层从六个模型级算子扩展为完整的主机侧 TVGen 框架。

补入内容包括 GPLPU 的 app、IQ、HAL、低层 op、LSU、math_utils、tools、flists 和 scripts。原始 `GPLPU1.0` 目录没有修改。

Janus 侧新增了四个模型数据通路算子。

- `janus_siglip_patch`
- `janus_vision_align`
- `janus_token_embed`
- `janus_vq_decode`

这四个算子已经遵循 `OpBase`、`compile`、`calculate_golden`、`generate_data`、`fill_random_request` 和 `REGISTER_OP` 契约。它们生成的 IQ 94 以上事件是 Janus 扩展标记，需要在最终 SMI decoder 中映射到实际硬件单元。

RTL 中新增了对应的地址控制器，并加入 `rtl/SMC/janus/janus_rtl.f` 和 `rtl/janus_standalone.f`。
