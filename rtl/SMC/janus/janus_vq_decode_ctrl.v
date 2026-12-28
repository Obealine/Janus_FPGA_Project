`timescale 1ns/1ps
// VQ codebook lookup traversal. The pixel decoder consumes the latent stream
// after this controller has completed all image-token lookups.
module janus_vq_decode_ctrl #(
    parameter TOKEN_COUNT = 576,
    parameter CODE_DIM = 8
) (
    input wire clk, input wire rst_n, input wire i_start,
    output reg o_busy, output reg o_valid, output reg o_last,
    output reg [31:0] o_token_index, output reg [31:0] o_word_index,
    output reg o_done
);
    localparam WORDS = (CODE_DIM + 7) / 8;
    reg [31:0] token_count, word_count;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_busy <= 1'b0; o_valid <= 1'b0; o_last <= 1'b0; o_done <= 1'b0;
            token_count <= 0; word_count <= 0; o_token_index <= 0; o_word_index <= 0;
        end else begin
            o_done <= 1'b0; o_valid <= 1'b0; o_last <= 1'b0;
            if (i_start && !o_busy) begin o_busy <= 1'b1; token_count <= 0; word_count <= 0; end
            else if (o_busy) begin
                o_valid <= 1'b1; o_token_index <= token_count; o_word_index <= word_count;
                o_last <= (token_count == TOKEN_COUNT-1) && (word_count == WORDS-1);
                if (word_count == WORDS-1) begin
                    word_count <= 0;
                    if (token_count == TOKEN_COUNT-1) begin o_busy <= 1'b0; o_done <= 1'b1; end
                    else token_count <= token_count + 1'b1;
                end else word_count <= word_count + 1'b1;
            end
        end
    end
endmodule
