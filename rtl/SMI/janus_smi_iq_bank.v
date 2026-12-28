`timescale 1ns/1ps
// Small standalone instruction queue used by the Janus bring-up top.
// It is intentionally compatible with the SMI notion of load -> start ->
// sequential dispatch, while keeping the port list simple for simulation.
module janus_smi_iq_bank #(
    parameter WIDTH = 32,
    parameter DEPTH = 128,
    parameter ADDR_WIDTH = $clog2(DEPTH)
) (
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   i_load_valid,
    input  wire [ADDR_WIDTH-1:0]  i_load_addr,
    input  wire [WIDTH-1:0]       i_load_data,
    input  wire                   i_start,
    input  wire [ADDR_WIDTH:0]    i_length,
    input  wire                   i_stop,
    output wire                   o_valid,
    output wire                   o_last,
    output wire [WIDTH-1:0]       o_data,
    output reg                    o_busy
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [ADDR_WIDTH-1:0] rd_ptr;
    reg [ADDR_WIDTH:0] remaining;
    assign o_valid = o_busy;
    assign o_data = mem[rd_ptr];
    assign o_last = o_busy && (remaining == 1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_ptr <= {ADDR_WIDTH{1'b0}};
            remaining <= {(ADDR_WIDTH+1){1'b0}};
            o_busy <= 1'b0;
        end else begin
            if (i_load_valid) mem[i_load_addr] <= i_load_data;
            if (i_start) begin
                rd_ptr <= {ADDR_WIDTH{1'b0}};
                remaining <= (i_length == 0) ? 1 : i_length;
                o_busy <= 1'b1;
            end else if (i_stop) begin
                o_busy <= 1'b0;
                remaining <= 0;
            end else if (o_busy) begin
                if (remaining <= 1) begin
                    o_busy <= 1'b0;
                    remaining <= 0;
                end else begin
                    rd_ptr <= rd_ptr + 1'b1;
                    remaining <= remaining - 1'b1;
                end
            end
        end
    end
endmodule
