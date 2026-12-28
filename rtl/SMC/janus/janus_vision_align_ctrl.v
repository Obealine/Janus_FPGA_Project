`timescale 1ns/1ps
// Vision-token projection traversal controller. The matrix multiply is
// delegated to GPLPU MatMul while this module produces token/word addresses.
module janus_vision_align_ctrl #(
    parameter TOKENS = 576,
    parameter VISION_WIDTH = 1024,
    parameter HIDDEN_SIZE = 2048
) (
    input wire clk, input wire rst_n, input wire i_start,
    output reg o_busy, output reg o_valid, output reg o_last,
    output reg [31:0] o_token_index, output reg [31:0] o_word_index,
    output reg [31:0] o_input_word_addr, output reg [31:0] o_output_word_addr,
    output reg o_done
);
    localparam IN_WORDS = (VISION_WIDTH + 7) / 8;
    localparam OUT_WORDS = (HIDDEN_SIZE + 7) / 8;
    reg [31:0] token_count, word_count;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_busy <= 1'b0; o_valid <= 1'b0; o_last <= 1'b0; o_done <= 1'b0;
            token_count <= 0; word_count <= 0; o_token_index <= 0; o_word_index <= 0;
            o_input_word_addr <= 0; o_output_word_addr <= 0;
        end else begin
            o_done <= 1'b0; o_valid <= 1'b0; o_last <= 1'b0;
            if (i_start && !o_busy) begin o_busy <= 1'b1; token_count <= 0; word_count <= 0; end
            else if (o_busy) begin
                o_valid <= 1'b1; o_token_index <= token_count; o_word_index <= word_count;
                o_input_word_addr <= token_count * IN_WORDS + word_count;
                o_output_word_addr <= token_count * OUT_WORDS + word_count;
                o_last <= (token_count == TOKENS-1) && (word_count == OUT_WORDS-1);
                if (word_count == OUT_WORDS-1) begin
                    word_count <= 0;
                    if (token_count == TOKENS-1) begin o_busy <= 1'b0; o_done <= 1'b1; end
                    else token_count <= token_count + 1'b1;
                end else word_count <= word_count + 1'b1;
            end
        end
    end
endmodule
