`timescale 1ns/1ps
// Generation-head sequencer for Janus image-token decoding.
// It keeps the token counter in RTL and lets the C++ control layer schedule
// the Llama pass, CFG and VQ decode around a simple start/done handshake.
module janus_gen_head_ctrl #(
    parameter IMAGE_TOKENS = 576,
    parameter TOKEN_WIDTH = 10
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  i_start,
    input  wire                  i_token_done,
    input  wire                  i_abort,
    output reg                   o_busy,
    output reg                   o_token_valid,
    output reg  [TOKEN_WIDTH-1:0] o_token_index,
    output reg                   o_token_last,
    output reg                   o_done
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_busy <= 1'b0;
            o_token_valid <= 1'b0;
            o_token_index <= {TOKEN_WIDTH{1'b0}};
            o_token_last <= 1'b0;
            o_done <= 1'b0;
        end else begin
            o_done <= 1'b0;
            if (i_abort) begin
                o_busy <= 1'b0;
                o_token_valid <= 1'b0;
                o_token_last <= 1'b0;
            end else if (i_start && !o_busy) begin
                o_busy <= 1'b1;
                o_token_valid <= 1'b1;
                o_token_index <= {TOKEN_WIDTH{1'b0}};
                o_token_last <= (IMAGE_TOKENS == 1);
            end else if (o_busy && i_token_done) begin
                if (o_token_index == IMAGE_TOKENS-1) begin
                    o_busy <= 1'b0;
                    o_token_valid <= 1'b0;
                    o_token_last <= 1'b0;
                    o_done <= 1'b1;
                end else begin
                    o_token_index <= o_token_index + 1'b1;
                    o_token_valid <= 1'b1;
                    o_token_last <= (o_token_index + 1'b1 == IMAGE_TOKENS-1);
                end
            end
        end
    end
endmodule
