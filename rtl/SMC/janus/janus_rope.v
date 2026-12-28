`timescale 1ns/1ps
// Rotary positional embedding for one 128-bit FP16 word.
// Lanes are interleaved [real,imag,real,imag,...].  cos/sin carry the
// matching angle in each lane.  The even-lane sign flip forms
//   real' = real*cos - imag*sin
//   imag' = imag*cos + real*sin
// with two GPLPU vector multipliers and one vector adder.
module janus_rope #(
    parameter LANES = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_valid,
    input  wire                 i_last,
    input  wire [127:0]         i_x,
    input  wire [127:0]         i_cos,
    input  wire [127:0]         i_sin,
    output wire                 o_ready,
    output wire                 o_valid,
    output wire                 o_last,
    output wire [127:0]         o_y,
    output wire [39:0]          o_exception_flags
);
    wire [15:0] x_lane [0:LANES-1];
    wire [15:0] x_swap_lane [0:LANES-1];
    wire [127:0] x_swap_vec;
    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : GEN_ROPE_SWAP
            assign x_lane[g] = i_x[g*16 +: 16];
            if ((g % 2) == 0) begin : GEN_EVEN
                assign x_swap_lane[g] = i_x[(g+1)*16 +: 16];
            end else begin : GEN_ODD
                assign x_swap_lane[g] = i_x[(g-1)*16 +: 16];
            end
            assign x_swap_vec[g*16 +: 16] = x_swap_lane[g];
        end
    endgenerate

    wire         ac_valid, ac_last, bs_valid, bs_last;
    wire [127:0] ac_data, bs_data;
    wire [39:0]  ac_exc, bs_exc;
    janus_fp16_vec_mul u_cos_mul (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_a(i_x), .i_b(i_cos), .o_ready(o_ready),
        .o_valid(ac_valid), .o_last(ac_last), .o_data(ac_data),
        .o_exception_flags(ac_exc)
    );
    janus_fp16_vec_mul u_sin_mul (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_a(x_swap_vec), .i_b(i_sin), .o_ready(),
        .o_valid(bs_valid), .o_last(bs_last), .o_data(bs_data),
        .o_exception_flags(bs_exc)
    );

    wire [127:0] bs_signed;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : GEN_ROPE_SIGN
            // Only the even lane of each complex pair is subtracted.
            assign bs_signed[g*16 +: 16] = ((g % 2) == 0)
                ? (bs_data[g*16 +: 16] ^ 16'h8000)
                : bs_data[g*16 +: 16];
        end
    endgenerate

    janus_fp16_vec_add u_rope_add (
        .clk(clk), .rst_n(rst_n), .i_valid(ac_valid & bs_valid),
        .i_last(ac_last), .i_sub(1'b0), .i_a(ac_data), .i_b(bs_signed),
        .o_ready(), .o_valid(o_valid), .o_last(o_last), .o_data(o_y),
        .o_exception_flags(o_exception_flags)
    );
endmodule
