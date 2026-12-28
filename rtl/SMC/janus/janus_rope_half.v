`timescale 1ns/1ps
// Half-split RoPE datapath used by Llama/Janus.
// rotate_half(x) = cat(-x[..., D/2:], x[..., :D/2]) is supplied on i_x_half
// by the address/shuffle stage. This interface avoids the adjacent-pair
// assumption in janus_rope.v and supports the actual transformer layout.
module janus_rope_half #(
    parameter LANES = 8
) (
    input wire clk,
    input wire rst_n,
    input wire i_valid,
    input wire i_last,
    input wire [127:0] i_x,
    input wire [127:0] i_x_half,
    input wire [127:0] i_cos,
    input wire [127:0] i_sin,
    output wire o_ready,
    output wire o_valid,
    output wire o_last,
    output wire [127:0] o_y,
    output wire [39:0] o_exception_flags
);
    wire ac_valid, ac_last, bs_valid, bs_last;
    wire [127:0] ac_data, bs_data;
    wire [39:0] ac_exc, bs_exc;

    janus_fp16_vec_mul u_cos_mul (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_a(i_x), .i_b(i_cos), .o_ready(o_ready),
        .o_valid(ac_valid), .o_last(ac_last), .o_data(ac_data),
        .o_exception_flags(ac_exc)
    );
    janus_fp16_vec_mul u_sin_mul (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_a(i_x_half), .i_b(i_sin), .o_ready(),
        .o_valid(bs_valid), .o_last(bs_last), .o_data(bs_data),
        .o_exception_flags(bs_exc)
    );
    janus_fp16_vec_add u_rope_add (
        .clk(clk), .rst_n(rst_n), .i_valid(ac_valid & bs_valid),
        .i_last(ac_last), .i_sub(1'b0), .i_a(ac_data), .i_b(bs_data),
        .o_ready(), .o_valid(o_valid), .o_last(o_last), .o_data(o_y),
        .o_exception_flags(o_exception_flags)
    );
endmodule
