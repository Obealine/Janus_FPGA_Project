`timescale 1ns/1ps
// Independent SMI -> SMC top for Janus bring-up.
// Operation IDs match janus_stream_top:
//   0 RMSNorm, 1 RoPE, 2 CFG.
module janus_smi_smc_top (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         i_start,
    input  wire [1:0]   i_op,
    input  wire         i_valid,
    input  wire         i_last,
    input  wire [127:0] i_a,
    input  wire [127:0] i_b,
    input  wire [127:0] i_c,
    input  wire [15:0]  i_scalar,
    output wire         o_ready,
    output wire         o_valid,
    output wire         o_last,
    output wire [127:0] o_data,
    output wire [39:0]  o_exception_flags,
    output wire         o_busy,
    output wire         o_done
);
    wire [1:0] smi_op;
    wire smi_valid, smi_last, smi_ready, smi_busy;
    wire [127:0] smi_a, smi_b, smi_c;
    wire [15:0] smi_scalar;
    wire smi_frame_done;
    janus_smi_ctrl u_smi_ctrl (
        .clk(clk), .rst_n(rst_n), .i_start(i_start), .i_op(i_op),
        .i_valid(i_valid), .i_last(i_last), .i_a(i_a), .i_b(i_b), .i_c(i_c),
        .i_scalar(i_scalar), .i_ready(smi_ready), .o_op(smi_op),
        .o_valid(smi_valid), .o_last(smi_last), .o_a(smi_a), .o_b(smi_b),
        .o_c(smi_c), .o_scalar(smi_scalar), .o_busy(smi_busy), .o_done(smi_frame_done)
    );
    janus_stream_top u_smc (
        .clk(clk), .rst_n(rst_n), .i_op(smi_op), .i_valid(smi_valid),
        .i_last(smi_last), .i_a(smi_a), .i_b(smi_b), .i_c(smi_c),
        .i_scalar(smi_scalar), .o_ready(smi_ready), .o_valid(o_valid),
        .o_last(o_last), .o_data(o_data), .o_exception_flags(o_exception_flags)
    );
    assign o_ready = smi_ready;
    assign o_busy = smi_busy;
    // Report completion after the SMC pipeline emits the final word.
    assign o_done = o_valid && o_last;
endmodule
