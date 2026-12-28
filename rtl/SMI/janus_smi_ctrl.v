`timescale 1ns/1ps
// Standalone SMI control shell. It latches an operation ID and forwards a
// framed 128-bit stream into the Janus SMC. The full GPLPU smi_top.v is also
// present in this directory for AXI/IQ integration when the board wrapper is
// ready.
module janus_smi_ctrl (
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
    input  wire         i_ready,
    output reg  [1:0]   o_op,
    output wire         o_valid,
    output wire         o_last,
    output wire [127:0] o_a,
    output wire [127:0] o_b,
    output wire [127:0] o_c,
    output wire [15:0]  o_scalar,
    output reg          o_busy,
    output reg          o_done
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_op <= 2'd0;
            o_busy <= 1'b0;
            o_done <= 1'b0;
        end else begin
            o_done <= 1'b0;
            if (i_start) begin
                o_op <= i_op;
                o_busy <= 1'b1;
            end
            if (o_busy && i_valid && i_last && i_ready) begin
                o_busy <= 1'b0;
                o_done <= 1'b1;
            end
        end
    end
    assign o_valid = o_busy && i_valid;
    assign o_last = i_last;
    assign o_a = i_a;
    assign o_b = i_b;
    assign o_c = i_c;
    assign o_scalar = i_scalar;
endmodule
