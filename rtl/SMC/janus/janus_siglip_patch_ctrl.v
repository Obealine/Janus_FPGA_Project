`timescale 1ns/1ps
// SigLIP patch traversal controller. Projection arithmetic is issued through
// the existing GPLPU MatMul/IQ path. This block owns deterministic patch and
// word addresses for the 384x384 -> 576-token path.
module janus_siglip_patch_ctrl #(
    parameter IMAGE_SIZE = 384,
    parameter PATCH_SIZE = 16,
    parameter CHANNELS = 3,
    parameter ADDR_WIDTH = 24
) (
    input wire clk, input wire rst_n, input wire i_start,
    output reg o_busy, output reg o_valid, output reg o_last,
    output reg [31:0] o_patch_index, output reg [31:0] o_word_index,
    output reg [ADDR_WIDTH-1:0] o_input_word_addr,
    output reg [ADDR_WIDTH-1:0] o_output_word_addr,
    output reg o_done
);
    localparam GRID = IMAGE_SIZE / PATCH_SIZE;
    localparam PATCHES = GRID * GRID;
    localparam IN_WORDS = (CHANNELS * PATCH_SIZE * PATCH_SIZE + 7) / 8;
    localparam OUT_WORDS = 128; // 1024 FP16 vision channels / 8 lanes
    reg [31:0] patch_count;
    reg [31:0] word_count;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_busy <= 1'b0; o_valid <= 1'b0; o_last <= 1'b0; o_done <= 1'b0;
            patch_count <= 0; word_count <= 0;
            o_patch_index <= 0; o_word_index <= 0;
            o_input_word_addr <= 0; o_output_word_addr <= 0;
        end else begin
            o_done <= 1'b0;
            o_valid <= 1'b0;
            o_last <= 1'b0;
            if (i_start && !o_busy) begin
                o_busy <= 1'b1;
                patch_count <= 0;
                word_count <= 0;
            end else if (o_busy) begin
                o_valid <= 1'b1;
                o_patch_index <= patch_count;
                o_word_index <= word_count;
                o_input_word_addr <= patch_count * IN_WORDS + word_count;
                o_output_word_addr <= patch_count * OUT_WORDS + word_count;
                o_last <= (patch_count == PATCHES-1) && (word_count == OUT_WORDS-1);
                if (word_count == OUT_WORDS-1) begin
                    word_count <= 0;
                    if (patch_count == PATCHES-1) begin
                        o_busy <= 1'b0;
                        o_done <= 1'b1;
                    end else patch_count <= patch_count + 1'b1;
                end else word_count <= word_count + 1'b1;
            end
        end
    end
endmodule
