# Janus FPGA RTL extension

This directory contains the first deployable RTL boundary for Janus-Pro on top
of GPLPU's existing SMC floating-point cells.

## Modules

| Module | Function | Interface width |
|---|---|---:|
| `janus_fp16_vec_add` | 8-lane FP16 add/subtract | 128 bit |
| `janus_fp16_vec_mul` | 8-lane FP16 multiply | 128 bit |
| `janus_rmsnorm` | `x * inv_rms * gamma` | 128 bit |
| `janus_rope` | interleaved complex RoPE | 128 bit |
| `janus_cfg` | classifier-free guidance | 128 bit |
| `janus_kv_cache_ctrl` | synchronous K/V BRAM cache | 128 bit per bank |
| `janus_attention_ctrl` | Q/K/V traversal sequencer | address stream |
| `janus_gen_head_ctrl` | 576-token generation sequencer | token index |
| `janus_stream_top` | bring-up mux for RMSNorm/RoPE/CFG | 128 bit |

All arithmetic modules use the existing GPLPU `fp16_adder_pipeline` and
`fp16_multiplier` cells. The default stream has no backpressure. Keep `i_op`
stable until the corresponding output word is consumed when using
`janus_stream_top`.

## File lists

`janus_rtl.f` is a standalone list for this directory. The main GPLPU list
`../smc_rtl_f.f` also includes every Janus source, so a Vivado project can add
the existing file list without changing `SMC_ALL.sv`.

## Deliberate integration boundary

`janus_rmsnorm` receives `i_inv_rms`. The FP32 reduction and reciprocal-square
root can be scheduled with GPLPU's existing adder tree and `rsqrt` IQ, then the
scalar is broadcast into this FP16 datapath. `janus_attention_ctrl` similarly
owns address traversal while matrix multiply, softmax and V accumulation remain
SMI-IQ streams. This keeps the first RTL addition small enough to synthesize
and gives the control layer a stable interface for the next integration step.
