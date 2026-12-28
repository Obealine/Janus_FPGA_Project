#include "janus_vision_align_op.h"

#include <algorithm>

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusVisionAlignParams parse(const app::AppOperatorRequest& req) {
    JanusVisionAlignParams p;
    p.tokens = get_u32_param(req, "tokens", 576u);
    p.vision_width = get_u32_param(req, "vision_width", 1024u);
    p.hidden_size = get_u32_param(req, "hidden_size", 2048u);
    p.input_bank = static_cast<uint8_t>(get_u32_param(req, "input_bank", 0u));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 1u));
    return p;
}
const app::AppTensorDesc* find_tensor(const std::map<std::string, app::AppTensorDesc>& tensors,
                                      const std::string& name) {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}
std::vector<float> values_or_empty(const app::AppTensorDesc* t) {
    if (!t) return {};
    if (!t->para_data_f32.empty()) return t->para_data_f32;
    std::vector<float> out;
    for (int32_t x : t->para_data_i32) out.push_back(static_cast<float>(x));
    return out;
}
}

OpInstructionsBase* JanusVisionAlignOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    const uint32_t in_words = (p.vision_width + 7u) / 8u;
    const uint32_t out_words = (p.hidden_size + 7u) / 8u;
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_steps = p.tokens * std::max(in_words, out_words);
    out->total_elements = p.tokens * p.hidden_size;
    uint32_t cycle = 0;
    for (uint32_t token = 0; token < p.tokens; ++token) {
        for (uint32_t w = 0; w < std::max(in_words, out_words); ++w) {
            if (w < in_words)
                add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, cycle,
                          ur_read_code(p.input_bank, token * in_words + w));
            add_event(*out, iq::IQ_ID_RESERVED_START + 1u, 32, cycle + 1u,
                      ((token & 0xFFFFu) << 16) | (w & 0xFFFFu));
            if (w < out_words)
                add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, cycle + 2u,
                          ur_write_code(p.output_bank, token * out_words + w));
            cycle += 3u;
        }
    }
    return out;
}

bool JanusVisionAlignOp::calculate_golden(const app::AppOperatorRequest& req,
                                          std::vector<uint8_t>& golden_bin) {
    const auto p = parse(req);
    const size_t in_count = static_cast<size_t>(p.tokens) * p.vision_width;
    const auto x = tensor_values(req.para_inputs, "vision_tokens", in_count, 0.0f);
    const auto w = values_or_empty(find_tensor(req.para_parameters, "projection"));
    const auto b_raw = values_or_empty(find_tensor(req.para_parameters, "bias"));
    std::vector<float> b(p.hidden_size, 0.0f);
    for (size_t i = 0; i < std::min(b.size(), b_raw.size()); ++i) b[i] = b_raw[i];
    std::vector<float> y(static_cast<size_t>(p.tokens) * p.hidden_size, 0.0f);
    for (uint32_t t = 0; t < p.tokens; ++t) {
        for (uint32_t o = 0; o < p.hidden_size; ++o) {
            float acc = b[o < b.size() ? o : 0];
            if (w.size() >= static_cast<size_t>(p.hidden_size) * p.vision_width) {
                const size_t row = static_cast<size_t>(o) * p.vision_width;
                for (uint32_t k = 0; k < p.vision_width; ++k)
                    acc += w[row + k] * x[static_cast<size_t>(t) * p.vision_width + k];
            } else if (p.vision_width != 0u) {
                acc = x[static_cast<size_t>(t) * p.vision_width + (o % p.vision_width)] +
                      (o < b.size() ? b[o] : 0.0f);
            }
            y[static_cast<size_t>(t) * p.hidden_size + o] = acc;
        }
    }
    golden_bin = floats_to_fp16(y);
    return true;
}

bool JanusVisionAlignOp::generate_data(const app::AppOperatorRequest& req,
                                       std::vector<uint8_t>& input_bin,
                                       std::vector<uint8_t>& other_bin,
                                       std::vector<uint8_t>& alpha_bin) {
    const auto p = parse(req);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "vision_tokens",
        static_cast<size_t>(p.tokens) * p.vision_width, 0.0f));
    other_bin = floats_to_fp16(values_or_empty(find_tensor(req.para_parameters, "projection")));
    alpha_bin = floats_to_fp16(values_or_empty(find_tensor(req.para_parameters, "bias")));
    return true;
}

void JanusVisionAlignOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                             std::uniform_real_distribution<float>& data_dist,
                                             const std::string& dtype_str) {
    const auto p = parse(req);
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = 1;
    req.para_dimensions.para_h = p.tokens;
    req.para_dimensions.para_w = p.vision_width;
    app::AppTensorDesc t;
    t.para_name = "vision_tokens";
    t.para_dtype = app::AppJsonParser::parse_dtype(dtype_str);
    t.para_shape = {1u, p.tokens, p.vision_width};
    t.para_data_f32.resize(static_cast<size_t>(p.tokens) * p.vision_width);
    for (float& v : t.para_data_f32) v = data_dist(rng);
    req.para_inputs["vision_tokens"] = std::move(t);
}

REGISTER_OP(JanusVisionAlignOp);
}} // namespace aiacc::op
