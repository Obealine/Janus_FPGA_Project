`timescale 1ns/1ps
// Small stream adapter for board bring-up and unit-level synthesis.
// i_op 0 = RMSNorm, 1 = RoPE, 2 = CFG.
// The surrounding GPLPU SMC still owns UR/AXI movement.  This adapter is a
// clean integration boundary for a future SMI-IQ reserved-op decoder.
module janus_stream_top (
    input  wire         clk,
    input  wire         rst_n,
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
    output wire [39:0]  o_exception_flags
);
    wire rms_valid, rms_last, rms_ready;
    wire [127:0] rms_data;
    wire [39:0] rms_exc;
    wire rope_valid, rope_last, rope_ready;
    wire [127:0] rope_data;
    wire [39:0] rope_exc;
    wire cfg_valid, cfg_last, cfg_ready;
    wire [127:0] cfg_data;
    wire [39:0] cfg_exc;

    janus_rmsnorm u_rms (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid && i_op == 2'd0), .i_last(i_last),
        .i_x(i_a), .i_gamma(i_b), .i_inv_rms(i_scalar), .o_ready(rms_ready),
        .o_valid(rms_valid), .o_last(rms_last), .o_y(rms_data),
        .o_exception_flags(rms_exc)
    );
    janus_rope u_rope (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid && i_op == 2'd1), .i_last(i_last),
        .i_x(i_a), .i_cos(i_b), .i_sin(i_c), .o_ready(rope_ready),
        .o_valid(rope_valid), .o_last(rope_last), .o_y(rope_data),
        .o_exception_flags(rope_exc)
    );
    janus_cfg u_cfg (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid && i_op == 2'd2), .i_last(i_last),
        .i_cond(i_a), .i_uncond(i_b), .i_guidance_scale(i_scalar), .o_ready(cfg_ready),
        .o_valid(cfg_valid), .o_last(cfg_last), .o_data(cfg_data),
        .o_exception_flags(cfg_exc)
    );
    assign o_ready = (i_op == 2'd0) ? rms_ready :
                     (i_op == 2'd1) ? rope_ready : cfg_ready;
    assign o_valid = (i_op == 2'd0) ? rms_valid :
                     (i_op == 2'd1) ? rope_valid : cfg_valid;
    assign o_last = (i_op == 2'd0) ? rms_last :
                    (i_op == 2'd1) ? rope_last : cfg_last;
    assign o_data = (i_op == 2'd0) ? rms_data :
                    (i_op == 2'd1) ? rope_data : cfg_data;
    assign o_exception_flags = (i_op == 2'd0) ? rms_exc :
                               (i_op == 2'd1) ? rope_exc : cfg_exc;
endmodule
