#include "janus_kv_cache_op.h"

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusKvCacheParams parse(const app::AppOperatorRequest& req) {
    JanusKvCacheParams p;
    p.kv_max = get_u32_param(req, "kv_max", 1024u);
    p.hidden_size = get_u32_param(req, "hidden_size", 2048u);
    p.token_index = get_u32_param(req, "token_index", 0u);
    p.key_bank = static_cast<uint8_t>(get_u32_param(req, "key_bank", 0u));
    p.value_bank = static_cast<uint8_t>(get_u32_param(req, "value_bank", 1u));
    return p;
}
}

OpInstructionsBase* JanusKvCacheOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_elements = 2u * p.hidden_size;
    out->total_steps = (p.hidden_size + 7u) / 8u;
    const uint32_t words = out->total_steps;
    for (uint32_t w = 0; w < words; ++w) {
        const uint32_t addr = p.token_index * words + w;
        const uint32_t c = w * 3u;
        add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, c, ur_read_code(p.key_bank, w));
        add_event(*out, iq::IQ_ID_UR_RDATA_1, 17, c, ur_read_code(p.value_bank, w));
        add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, c + 1u, ur_write_code(p.key_bank, addr));
        add_event(*out, iq::IQ_ID_UR_WDATA_1, 33, c + 1u, ur_write_code(p.value_bank, addr));
    }
    return out;
}

bool JanusKvCacheOp::calculate_golden(const app::AppOperatorRequest& req,
                                      std::vector<uint8_t>& golden_bin) {
    const size_t count = request_elements(req, 2048u);
    const auto key = tensor_values(req.para_inputs, "key", count, 0.0f);
    const auto value = tensor_values(req.para_inputs, "value", count, 0.0f);
    std::vector<float> out;
    out.reserve(key.size() + value.size());
    out.insert(out.end(), key.begin(), key.end());
    out.insert(out.end(), value.begin(), value.end());
    golden_bin = floats_to_fp16(out);
    return true;
}

bool JanusKvCacheOp::generate_data(const app::AppOperatorRequest& req,
                                   std::vector<uint8_t>& input_bin,
                                   std::vector<uint8_t>& other_bin,
                                   std::vector<uint8_t>& alpha_bin) {
    const size_t count = request_elements(req, 2048u);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "key", count, 0.0f));
    other_bin = floats_to_fp16(tensor_values(req.para_inputs, "value", count, 0.0f));
    alpha_bin.clear();
    return true;
}

void JanusKvCacheOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                         std::uniform_real_distribution<float>& data_dist,
                                         const std::string& dtype_str) {
    fill_basic_request(req, rng, data_dist, dtype_str, {"key", "value"});
}

REGISTER_OP(JanusKvCacheOp);
}} // namespace aiacc::op
