#include "janus_gen_head_op.h"

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusGenHeadParams parse(const app::AppOperatorRequest& req) {
    JanusGenHeadParams p;
    p.image_tokens = get_u32_param(req, "image_tokens", 576u);
    p.hidden_size = get_u32_param(req, "hidden_size", 2048u);
    p.hidden_bank = static_cast<uint8_t>(get_u32_param(req, "hidden_bank", 0u));
    p.logits_bank = static_cast<uint8_t>(get_u32_param(req, "logits_bank", 1u));
    return p;
}
}

OpInstructionsBase* JanusGenHeadOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_steps = p.image_tokens;
    out->total_elements = p.image_tokens * p.hidden_size;
    // IQ 94 is the first reserved stream. Its 32-bit payload is
    // {token_index[15:0], start/done flags, hidden-bank selector}.
    for (uint32_t token = 0; token < p.image_tokens; ++token) {
        const uint32_t code = (token & 0xFFFFu) | ((token + 1u == p.image_tokens) ? (1u << 16) : 0u);
        add_event(*out, iq::IQ_ID_RESERVED_START, 32, token * 2u, code);
    }
    return out;
}

bool JanusGenHeadOp::calculate_golden(const app::AppOperatorRequest& req,
                                      std::vector<uint8_t>& golden_bin) {
    const size_t count = request_elements(req, 2048u);
    golden_bin = floats_to_fp16(tensor_values(req.para_inputs, "hidden_states", count));
    return true;
}

bool JanusGenHeadOp::generate_data(const app::AppOperatorRequest& req,
                                   std::vector<uint8_t>& input_bin,
                                   std::vector<uint8_t>& other_bin,
                                   std::vector<uint8_t>& alpha_bin) {
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "hidden_states", request_elements(req, 2048u)));
    other_bin.clear();
    alpha_bin.clear();
    return true;
}

void JanusGenHeadOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                         std::uniform_real_distribution<float>& data_dist,
                                         const std::string& dtype_str) {
    fill_basic_request(req, rng, data_dist, dtype_str, {"hidden_states"});
}

REGISTER_OP(JanusGenHeadOp);
}} // namespace aiacc::op
