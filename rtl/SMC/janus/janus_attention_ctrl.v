`timescale 1ns/1ps
// Address/phase sequencer for one-token causal attention.
// Datapath arithmetic is delegated to GPLPU IQ streams.  This block owns the
// deterministic Q/K/V traversal and is therefore reusable for prefill and
// decode.  phase 0 emits QK words, phase 1 marks score/softmax completion,
// phase 2 emits V words.
module janus_attention_ctrl #(
    parameter HEAD_DIM = 128,
    parameter KV_MAX = 1024,
    parameter ADDR_WIDTH = 18
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  i_start,
    input  wire                  i_score_done,
    input  wire                  i_value_done,
    output reg                   o_valid,
    output reg  [1:0]            o_phase,
    output reg  [ADDR_WIDTH-1:0] o_q_word_addr,
    output reg  [ADDR_WIDTH-1:0] o_k_word_addr,
    output reg  [ADDR_WIDTH-1:0] o_v_word_addr,
    output reg                   o_done
);
    localparam WORDS_PER_HEAD = (HEAD_DIM + 7) / 8;
    reg [15:0] word_count;
    reg [15:0] token_count;
    reg [1:0] state;
    localparam S_IDLE = 2'd0, S_QK = 2'd1, S_WAIT_SCORE = 2'd2, S_V = 2'd3;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            word_count <= 0;
            token_count <= 0;
            o_valid <= 1'b0;
            o_phase <= 0;
            o_q_word_addr <= 0;
            o_k_word_addr <= 0;
            o_v_word_addr <= 0;
            o_done <= 1'b0;
        end else begin
            o_done <= 1'b0;
            o_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (i_start) begin
                        state <= S_QK;
                        word_count <= 0;
                        token_count <= 0;
                    end
                end
                S_QK: begin
                    o_valid <= 1'b1;
                    o_phase <= 2'd0;
                    o_q_word_addr <= word_count;
                    o_k_word_addr <= token_count * WORDS_PER_HEAD + word_count;
                    if (word_count == WORDS_PER_HEAD-1) begin
                        word_count <= 0;
                        state <= S_WAIT_SCORE;
                    end else begin
                        word_count <= word_count + 1'b1;
                    end
                end
                S_WAIT_SCORE: begin
                    if (i_score_done) begin
                        state <= S_V;
                        word_count <= 0;
                    end
                end
                S_V: begin
                    o_valid <= 1'b1;
                    o_phase <= 2'd2;
                    o_v_word_addr <= token_count * WORDS_PER_HEAD + word_count;
                    if (word_count == WORDS_PER_HEAD-1) begin
                        if (token_count == KV_MAX-1) begin
                            state <= S_IDLE;
                            o_done <= 1'b1;
                        end else begin
                            token_count <= token_count + 1'b1;
                            word_count <= 0;
                            state <= S_QK;
                        end
                    end else begin
                        word_count <= word_count + 1'b1;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
