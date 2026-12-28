`timescale 1ns/1ps
// Janus vector FP16 add/subtract kernel.
// One 128-bit word carries eight little-endian FP16 lanes.
// The module intentionally uses the GPLPU FP16 pipeline cell so that
// rounding, NaN and exception behavior stay identical to the existing SMC.
module janus_fp16_vec_add #(
    parameter LANES = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_valid,
    input  wire                 i_last,
    input  wire                 i_sub,
    input  wire [127:0]         i_a,
    input  wire [127:0]         i_b,
    output wire                 o_ready,
    output reg                  o_valid,
    output reg                  o_last,
    output wire [127:0]         o_data,
    output wire [39:0]          o_exception_flags
);

    wire [15:0] lane_a [0:LANES-1];
    wire [15:0] lane_b [0:LANES-1];
    wire [15:0] lane_sum [0:LANES-1];
    wire [4:0]  lane_exc [0:LANES-1];
    wire [15:0] lane_b_signed [0:LANES-1];
    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : GEN_ADD_LANE
            assign lane_a[g] = i_a[g*16 +: 16];
            assign lane_b[g] = i_b[g*16 +: 16];
            // Sign inversion is exact for FP16 and lets the GPLPU FP16
            // adder cell implement subtraction without a second datapath.
            assign lane_b_signed[g] = i_sub ? {~lane_b[g][15], lane_b[g][14:0]} : lane_b[g];
            fp16_adder_pipeline u_add (
                .i_clk(clk),
                .i_rst_n(rst_n),
                .i_valid(i_valid),
                .i_rounding_mode(3'b000),
                .i_a(lane_a[g]),
                .i_b(lane_b_signed[g]),
                .o_sum(lane_sum[g]),
                .o_exception_flags(lane_exc[g])
            );
            assign o_data[g*16 +: 16] = lane_sum[g];
            assign o_exception_flags[g*5 +: 5] = lane_exc[g];
        end
    endgenerate

    // fp16_adder_pipeline is a fixed four-cycle pipeline.  No backpressure
    // is needed inside the GPLPU IQ data path, so the stream is always ready.
    assign o_ready = 1'b1;
    reg [3:0] valid_pipe;
    reg [3:0] last_pipe;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= 4'b0;
            last_pipe  <= 4'b0;
            o_valid    <= 1'b0;
            o_last     <= 1'b0;
        end else begin
            valid_pipe <= {valid_pipe[2:0], i_valid};
            last_pipe  <= {last_pipe[2:0], i_last & i_valid};
            o_valid    <= valid_pipe[3];
            o_last     <= last_pipe[3];
        end
    end
endmodule
