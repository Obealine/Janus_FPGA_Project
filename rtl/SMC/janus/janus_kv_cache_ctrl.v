`timescale 1ns/1ps
// Dual-bank K/V cache controller.  The memory is synchronous and maps
// naturally to Xilinx BRAM/UR by setting WORDS_PER_TOKEN to HIDDEN/8.
// Address = token_index * WORDS_PER_TOKEN + word_index.
module janus_kv_cache_ctrl #(
    parameter KV_MAX = 1024,
    parameter WORDS_PER_TOKEN = 256,
    parameter ADDR_WIDTH = 18
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 i_write_k_valid,
    input  wire                 i_write_v_valid,
    input  wire [ADDR_WIDTH-1:0] i_write_addr,
    input  wire [127:0]         i_write_k_data,
    input  wire [127:0]         i_write_v_data,
    input  wire                 i_read_k_valid,
    input  wire                 i_read_v_valid,
    input  wire [ADDR_WIDTH-1:0] i_read_addr,
    output reg                  o_read_k_valid,
    output reg                  o_read_v_valid,
    output reg  [127:0]         o_read_k_data,
    output reg  [127:0]         o_read_v_data
);
    localparam DEPTH = KV_MAX * WORDS_PER_TOKEN;
    reg [127:0] key_mem [0:DEPTH-1];
    reg [127:0] value_mem [0:DEPTH-1];
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_read_k_valid <= 1'b0;
            o_read_v_valid <= 1'b0;
            o_read_k_data <= 128'd0;
            o_read_v_data <= 128'd0;
        end else begin
            if (i_write_k_valid) key_mem[i_write_addr] <= i_write_k_data;
            if (i_write_v_valid) value_mem[i_write_addr] <= i_write_v_data;
            o_read_k_valid <= i_read_k_valid;
            o_read_v_valid <= i_read_v_valid;
            if (i_read_k_valid) o_read_k_data <= key_mem[i_read_addr];
            if (i_read_v_valid) o_read_v_data <= value_mem[i_read_addr];
        end
    end
endmodule
