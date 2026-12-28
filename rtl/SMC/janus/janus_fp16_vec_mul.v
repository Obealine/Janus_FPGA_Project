`timescale 1ns/1ps
// Janus vector FP16 multiply kernel, eight FP16 lanes per 128-bit word.
module janus_fp16_vec_mul #(
    parameter LANES = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_valid,
    input  wire                 i_last,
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
    wire [15:0] lane_prod [0:LANES-1];
    wire [4:0]  lane_exc [0:LANES-1];
    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : GEN_MUL_LANE
            assign lane_a[g] = i_a[g*16 +: 16];
            assign lane_b[g] = i_b[g*16 +: 16];
            fp16_multiplier #(.IEEE_754(1)) u_mul (
                .clk(clk),
                .rst_n(rst_n),
                .valid_i(i_valid),
                .rounding_mode(3'b000),
                .a(lane_a[g]),
                .b(lane_b[g]),
                .valid_o(),
                .result(lane_prod[g]),
                .exception_flags(lane_exc[g])
            );
            assign o_data[g*16 +: 16] = lane_prod[g];
            assign o_exception_flags[g*5 +: 5] = lane_exc[g];
        end
    endgenerate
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
