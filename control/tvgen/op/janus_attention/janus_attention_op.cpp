#include "janus_attention_op.h"

#include <algorithm>
#include <cmath>

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusAttentionParams parse(const app::AppOperatorRequest& req) {
    JanusAttentionParams p;
    p.num_heads = get_u32_param(req, "num_heads", 16u);
    p.head_dim = get_u32_param(req, "head_dim", 128u);
    p.q_len = get_u32_param(req, "q_len", 1u);
    p.kv_len = get_u32_param(req, "kv_len", 1024u);
    p.q_bank = static_cast<uint8_t>(get_u32_param(req, "q_bank", 0u));
    p.k_bank = static_cast<uint8_t>(get_u32_param(req, "k_bank", 1u));
    p.v_bank = static_cast<uint8_t>(get_u32_param(req, "v_bank", 2u));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 3u));
    return p;
}
}

OpInstructionsBase* JanusAttentionOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_steps = p.q_len * p.kv_len;
    out->total_elements = p.q_len * p.num_heads * p.head_dim;
    const uint32_t words_per_head = (p.head_dim + 7u) / 8u;
    uint32_t cycle = 0;
    // Streaming score path: Q*K^T, FP32/FP16 accumulation, then V gather.
    // The softmax/exp IQ is emitted as a reserved stream so it can be mapped
    // to a future polynomial unit without changing the operator API.
    for (uint32_t q = 0; q < p.q_len; ++q) {
        for (uint32_t k = 0; k < p.kv_len; ++k) {
            for (uint32_t w = 0; w < words_per_head; ++w) {
                add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, cycle,
                          ur_read_code(p.q_bank, q * words_per_head + w));
                add_event(*out, iq::IQ_ID_UR_RDATA_1, 17, cycle,
                          ur_read_code(p.k_bank, k * words_per_head + w));
                add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, cycle + 1u, rtovr_code(30));
                add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, cycle + 1u, rtovr_code(31));
                add_event(*out, iq::IQ_ID_FPMUL, 8, cycle + 2u, fpmul_fp16_code());
                add_event(*out, iq::IQ_ID_FP32_ADDTREE_8TO1, 8, cycle + 7u, 1u);
                cycle += 8u;
            }
            add_event(*out, iq::IQ_ID_RESERVED_START + 1u, 32, cycle, k & 0xFFFFu);
            cycle += 2u;
        }
        add_event(*out, iq::IQ_ID_RESERVED_START + 2u, 32, cycle, q & 0xFFFFu);
        cycle += 2u;
    }
    return out;
}

bool JanusAttentionOp::calculate_golden(const app::AppOperatorRequest& req,
                                        std::vector<uint8_t>& golden_bin) {
    const auto p = parse(req);
    const size_t d = p.head_dim;
    const auto q = tensor_values(req.para_inputs, "query", d, 0.0f);
    const auto k = tensor_values(req.para_inputs, "key", static_cast<size_t>(p.kv_len) * d, 0.0f);
    const auto v = tensor_values(req.para_inputs, "value", static_cast<size_t>(p.kv_len) * d, 0.0f);
    std::vector<float> scores(p.kv_len, 0.0f);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
    float max_score = -1.0e30f;
    for (uint32_t t = 0; t < p.kv_len; ++t) {
        float s = 0.0f;
        for (size_t j = 0; j < d; ++j) s += q[j] * k[static_cast<size_t>(t) * d + j];
        scores[t] = s * inv_sqrt_d;
        max_score = std::max(max_score, scores[t]);
    }
    float sum = 0.0f;
    for (float& s : scores) { s = std::exp(s - max_score); sum += s; }
    if (sum == 0.0f) sum = 1.0f;
    std::vector<float> out(d, 0.0f);
    for (uint32_t t = 0; t < p.kv_len; ++t)
        for (size_t j = 0; j < d; ++j) out[j] += (scores[t] / sum) * v[static_cast<size_t>(t) * d + j];
    golden_bin = floats_to_fp16(out);
    return true;
}

bool JanusAttentionOp::generate_data(const app::AppOperatorRequest& req,
                                     std::vector<uint8_t>& input_bin,
                                     std::vector<uint8_t>& other_bin,
                                     std::vector<uint8_t>& alpha_bin) {
    const auto p = parse(req);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "query", p.head_dim, 0.0f));
    other_bin = floats_to_fp16(tensor_values(req.para_inputs, "key", static_cast<size_t>(p.kv_len) * p.head_dim, 0.0f));
    alpha_bin = floats_to_fp16(tensor_values(req.para_inputs, "value", static_cast<size_t>(p.kv_len) * p.head_dim, 0.0f));
    return true;
}

void JanusAttentionOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                           std::uniform_real_distribution<float>& data_dist,
                                           const std::string& dtype_str) {
    const auto p = parse(req);
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = p.head_dim;
    const size_t q_count = p.head_dim;
    const size_t kv_count = static_cast<size_t>(p.kv_len) * p.head_dim;
    for (const auto& name : {std::string("query"), std::string("key"), std::string("value")}) {
        app::AppTensorDesc t;
        t.para_name = name;
        t.para_dtype = app::AppJsonParser::parse_dtype(dtype_str);
        t.para_shape = {static_cast<uint32_t>(name == "query" ? q_count : kv_count)};
        t.para_data_f32.resize(name == "query" ? q_count : kv_count);
        for (float& x : t.para_data_f32) x = data_dist(rng);
        req.para_inputs[name] = t;
    }
}

REGISTER_OP(JanusAttentionOp);
}} // namespace aiacc::op
