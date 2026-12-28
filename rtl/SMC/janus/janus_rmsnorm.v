`timescale 1ns/1ps
// RMSNorm datapath for a 128-bit FP16 word.
//
// The reduction and reciprocal-square-root are deliberately exposed as
// i_inv_rms.  The Llama/Janus scheduler can compute that scalar once per
// hidden vector with an existing FP32 reduction path, then this module keeps
// the high-throughput FPGA path entirely in FP16.  The datapath itself is
// fully pipelined and synthesizable: y = x * i_inv_rms * gamma.
module janus_rmsnorm #(
    parameter LANES = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_valid,
    input  wire                 i_last,
    input  wire [127:0]         i_x,
    input  wire [127:0]         i_gamma,
    input  wire [15:0]          i_inv_rms,
    output wire                 o_ready,
    output wire                 o_valid,
    output wire                 o_last,
    output wire [127:0]         o_y,
    output wire [39:0]          o_exception_flags
);
    wire [127:0] inv_rms_vec = {LANES{i_inv_rms}};
    wire         mul0_valid;
    wire         mul0_last;
    wire [127:0] mul0_data;
    wire [39:0]  mul0_exc;
    wire [127:0] gamma_q1, gamma_q2, gamma_q3, gamma_q4;
    reg  [127:0] gamma_pipe [0:3];
    reg  [3:0]   last_pipe;
    integer k;

    janus_fp16_vec_mul u_scale (
        .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_last(i_last),
        .i_a(i_x), .i_b(inv_rms_vec), .o_ready(o_ready),
        .o_valid(mul0_valid), .o_last(mul0_last), .o_data(mul0_data),
        .o_exception_flags(mul0_exc)
    );

    // Align gamma with the four-cycle first multiply.
    assign gamma_q1 = gamma_pipe[0];
    assign gamma_q2 = gamma_pipe[1];
    assign gamma_q3 = gamma_pipe[2];
    assign gamma_q4 = gamma_pipe[3];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < 4; k = k + 1) gamma_pipe[k] <= 128'd0;
            last_pipe <= 4'd0;
        end else begin
            gamma_pipe[0] <= i_gamma;
            gamma_pipe[1] <= gamma_pipe[0];
            gamma_pipe[2] <= gamma_pipe[1];
            gamma_pipe[3] <= gamma_pipe[2];
            last_pipe[0] <= i_last & i_valid;
            last_pipe[1] <= last_pipe[0];
            last_pipe[2] <= last_pipe[1];
            last_pipe[3] <= last_pipe[2];
        end
    end

    janus_fp16_vec_mul u_gamma (
        .clk(clk), .rst_n(rst_n), .i_valid(mul0_valid), .i_last(last_pipe[3]),
        .i_a(mul0_data), .i_b(gamma_q4), .o_ready(),
        .o_valid(o_valid), .o_last(o_last), .o_data(o_y),
        .o_exception_flags(o_exception_flags)
    );
endmodule
