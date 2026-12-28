`timescale 1ns/1ps
// Classifier-free guidance:
//     y = uncond + guidance_scale * (cond - uncond)
// The module accepts one 128-bit FP16 word per beat and keeps both branches
// in the same fixed-latency schedule used by GPLPU IQ streams.
module janus_cfg #(
    parameter LANES = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_valid,
    input  wire                 i_last,
    input  wire [127:0]         i_cond,
    input  wire [127:0]         i_uncond,
    input  wire [15:0]          i_guidance_scale,
    output wire                 o_ready,
    output wire                 o_valid,
    output wire                 o_last,
    output wire [127:0]         o_data,
    output wire [39:0]          o_exception_flags
);
    wire [127:0] uncond_neg;
    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : GEN_CFG_NEG
            assign uncond_neg[g*16 +: 16] = i_uncond[g*16 +: 16] ^ 16'h8000;
        end
    endgenerate

    wire diff_valid, diff_last;
    wire [127:0] diff_data;
    janus_fp16_vec_add u_diff (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_sub(1'b0), .i_a(i_cond), .i_b(uncond_neg), .o_ready(o_ready),
        .o_valid(diff_valid), .o_last(diff_last), .o_data(diff_data),
        .o_exception_flags()
    );

    reg [127:0] scale_pipe [0:3];
    reg [127:0] uncond_pipe [0:7];
    reg [3:0] scale_valid;
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            scale_valid <= 4'd0;
            for (k = 0; k < 4; k = k + 1) scale_pipe[k] <= 128'd0;
            for (k = 0; k < 8; k = k + 1) uncond_pipe[k] <= 128'd0;
        end else begin
            scale_pipe[0] <= {LANES{i_guidance_scale}};
            scale_pipe[1] <= scale_pipe[0];
            scale_pipe[2] <= scale_pipe[1];
            scale_pipe[3] <= scale_pipe[2];
            scale_valid[0] <= i_valid;
            scale_valid[1] <= scale_valid[0];
            scale_valid[2] <= scale_valid[1];
            scale_valid[3] <= scale_valid[2];
            uncond_pipe[0] <= i_uncond;
            for (k = 1; k < 8; k = k + 1) uncond_pipe[k] <= uncond_pipe[k-1];
        end
    end

    wire prod_valid, prod_last;
    wire [127:0] prod_data;
    janus_fp16_vec_mul u_scale_diff (
        .clk(clk), .rst_n(rst_n), .i_valid(diff_valid & scale_valid[3]),
        .i_last(diff_last), .i_a(diff_data), .i_b(scale_pipe[3]), .o_ready(),
        .o_valid(prod_valid), .o_last(prod_last), .o_data(prod_data),
        .o_exception_flags()
    );

    janus_fp16_vec_add u_guided_add (
        .clk(clk), .rst_n(rst_n), .i_valid(prod_valid), .i_last(prod_last),
        .i_sub(1'b0), .i_a(uncond_pipe[7]), .i_b(prod_data), .o_ready(),
        .o_valid(o_valid), .o_last(o_last), .o_data(o_data),
        .o_exception_flags(o_exception_flags)
    );
endmodule
