#include "janus_token_embed_op.h"

#include <algorithm>
#include <cstdint>

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusTokenEmbedParams parse(const app::AppOperatorRequest& req) {
    JanusTokenEmbedParams p;
    p.token_count = get_u32_param(req, "token_count", 1u);
    p.vocab_size = get_u32_param(req, "vocab_size", 102400u);
    p.embed_dim = get_u32_param(req, "embed_dim", 2048u);
    p.id_bank = static_cast<uint8_t>(get_u32_param(req, "id_bank", 0u));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 1u));
    return p;
}
const app::AppTensorDesc* find_tensor(const std::map<std::string, app::AppTensorDesc>& tensors,
                                      const std::string& name) {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}
std::vector<int32_t> ids(const app::AppOperatorRequest& req, size_t count) {
    const auto* t = find_tensor(req.para_inputs, "token_ids");
    std::vector<int32_t> out(count, 0);
    if (!t) return out;
    if (!t->para_data_i32.empty()) {
        for (size_t i = 0; i < std::min(count, t->para_data_i32.size()); ++i) out[i] = t->para_data_i32[i];
    } else {
        for (size_t i = 0; i < std::min(count, t->para_data_f32.size()); ++i) out[i] = static_cast<int32_t>(t->para_data_f32[i]);
    }
    return out;
}
std::vector<float> values_or_empty(const app::AppTensorDesc* t) {
    if (!t) return {};
    if (!t->para_data_f32.empty()) return t->para_data_f32;
    std::vector<float> out;
    for (int32_t x : t->para_data_i32) out.push_back(static_cast<float>(x));
    return out;
}
}

OpInstructionsBase* JanusTokenEmbedOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    const uint32_t words = (p.embed_dim + 7u) / 8u;
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_steps = p.token_count * words;
    out->total_elements = p.token_count * p.embed_dim;
    uint32_t cycle = 0;
    for (uint32_t token = 0; token < p.token_count; ++token) {
        add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, cycle,
                  ur_read_code(p.id_bank, token));
        for (uint32_t w = 0; w < words; ++w) {
            add_event(*out, iq::IQ_ID_RESERVED_START + 2u, 32, cycle + 1u,
                      ((token & 0xFFFFu) << 16) | (w & 0xFFFFu));
            add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, cycle + 2u,
                      ur_write_code(p.output_bank, token * words + w));
            cycle += 3u;
        }
    }
    return out;
}

bool JanusTokenEmbedOp::calculate_golden(const app::AppOperatorRequest& req,
                                         std::vector<uint8_t>& golden_bin) {
    const auto p = parse(req);
    const auto token_ids = ids(req, p.token_count);
    const auto* table_desc = find_tensor(req.para_parameters, "embedding");
    const auto table = values_or_empty(table_desc);
    std::vector<float> y(static_cast<size_t>(p.token_count) * p.embed_dim, 0.0f);
    for (uint32_t t = 0; t < p.token_count; ++t) {
        const uint32_t id = token_ids[t] < 0 ? 0u : static_cast<uint32_t>(token_ids[t]);
        const uint32_t safe_id = p.vocab_size ? id % p.vocab_size : 0u;
        if (table.size() >= static_cast<size_t>(p.vocab_size) * p.embed_dim) {
            for (uint32_t e = 0; e < p.embed_dim; ++e)
                y[static_cast<size_t>(t) * p.embed_dim + e] = table[static_cast<size_t>(safe_id) * p.embed_dim + e];
        }
    }
    golden_bin = floats_to_fp16(y);
    return true;
}

bool JanusTokenEmbedOp::generate_data(const app::AppOperatorRequest& req,
                                      std::vector<uint8_t>& input_bin,
                                      std::vector<uint8_t>& other_bin,
                                      std::vector<uint8_t>& alpha_bin) {
    const auto p = parse(req);
    const auto token_ids = ids(req, p.token_count);
    input_bin.clear();
    input_bin.reserve(token_ids.size() * sizeof(int32_t));
    for (int32_t id : token_ids) {
        const uint32_t u = static_cast<uint32_t>(id);
        for (unsigned b = 0; b < 4; ++b) input_bin.push_back(static_cast<uint8_t>(u >> (8u * b)));
    }
    other_bin = floats_to_fp16(values_or_empty(find_tensor(req.para_parameters, "embedding")));
    alpha_bin.clear();
    return true;
}

void JanusTokenEmbedOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                            std::uniform_real_distribution<float>& data_dist,
                                            const std::string& dtype_str) {
    (void)data_dist;
    const auto p = parse(req);
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = 1;
    req.para_dimensions.para_w = p.token_count;
    app::AppTensorDesc t;
    t.para_name = "token_ids";
    t.para_dtype = app::AppDataType::INT32;
    t.para_shape = {p.token_count};
    t.para_data_i32.resize(p.token_count);
    std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(p.vocab_size ? p.vocab_size - 1u : 0u));
    for (int32_t& id : t.para_data_i32) id = dist(rng);
    req.para_inputs["token_ids"] = std::move(t);
}

REGISTER_OP(JanusTokenEmbedOp);
}} // namespace aiacc::op
