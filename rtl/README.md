# RTL package

`janus_standalone.f` is an expanded file list with paths relative to `rtl/`.
It includes SMI, SMC, DW AXI support, Janus kernels and the independent top.

```text
SMI -> janus_smi_ctrl -> janus_stream_top -> SMC datapath
```

The copied `SMI/smi_top.v` and `SMC/SMC_ALL.sv` preserve GPLPU's original
full interfaces. The bring-up top uses a smaller stream shell so the Janus P0
kernels can be simulated independently before full AXI/IQ wiring.
