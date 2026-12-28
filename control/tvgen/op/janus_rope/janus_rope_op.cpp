#include "janus_rope_op.h"

#include <cmath>

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusRopeParams parse(const app::AppOperatorRequest& req) {
    JanusRopeParams p;
    p.hidden_size = get_u32_param(req, "hidden_size", req.para_dimensions.para_w ? req.para_dimensions.para_w : 2048u);
    p.position = get_u32_param(req, "position", 0u);
    p.input_bank = static_cast<uint8_t>(get_u32_param(req, "input_bank", 0u));
    p.cos_bank = static_cast<uint8_t>(get_u32_param(req, "cos_bank", 1u));
    p.sin_bank = static_cast<uint8_t>(get_u32_param(req, "sin_bank", 2u));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 3u));
    return p;
}
}

OpInstructionsBase* JanusRopeOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_elements = p.hidden_size;
    out->total_steps = (p.hidden_size + 7u) / 8u;
    for (uint32_t w = 0; w < out->total_steps; ++w) {
        const uint32_t c = w * 18u;
        add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, c, ur_read_code(p.input_bank, w));
        add_event(*out, iq::IQ_ID_UR_RDATA_1, 17, c, ur_read_code(p.cos_bank, w));
        add_event(*out, iq::IQ_ID_UR_RDATA_2, 17, c, ur_read_code(p.sin_bank, w));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 1u, rtovr_code(30));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 1u, rtovr_code(31));
        add_event(*out, iq::IQ_ID_FPMUL, 8, c + 2u, fpmul_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 5u, rtovr_code(30));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 5u, rtovr_code(32));
        add_event(*out, iq::IQ_ID_FPMUL, 8, c + 6u, fpmul_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD, 7, c + 10u, rtovr_code(3));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD + 1u, 7, c + 10u, rtovr_code(4));
        add_event(*out, iq::IQ_ID_FPADD, 10, c + 11u, fpadd_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_UR, 7, c + 16u, rtovr_code(4));
        add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, c + 17u, ur_write_code(p.output_bank, w));
    }
    return out;
}

bool JanusRopeOp::calculate_golden(const app::AppOperatorRequest& req,
                                   std::vector<uint8_t>& golden_bin) {
    const size_t count = request_elements(req, 2048u);
    const auto x = tensor_values(req.para_inputs, "hidden_states", count);
    const auto cosv = tensor_values(req.para_parameters, "cos", count, 1.0f);
    const auto sinv = tensor_values(req.para_parameters, "sin", count, 0.0f);
    std::vector<float> y(count, 0.0f);
    for (size_t i = 0; i < count; i += 2u) {
        const float a = x[i];
        const float b = (i + 1u < count) ? x[i + 1u] : 0.0f;
        const float c = cosv[i];
        const float s = sinv[i];
        y[i] = a * c - b * s;
        if (i + 1u < count) y[i + 1u] = b * c + a * s;
    }
    golden_bin = floats_to_fp16(y);
    return true;
}

bool JanusRopeOp::generate_data(const app::AppOperatorRequest& req,
                                std::vector<uint8_t>& input_bin,
                                std::vector<uint8_t>& other_bin,
                                std::vector<uint8_t>& alpha_bin) {
    const size_t count = request_elements(req, 2048u);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "hidden_states", count));
    other_bin = floats_to_fp16(tensor_values(req.para_parameters, "cos", count, 1.0f));
    alpha_bin = floats_to_fp16(tensor_values(req.para_parameters, "sin", count, 0.0f));
    return true;
}

void JanusRopeOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                      std::uniform_real_distribution<float>& data_dist,
                                      const std::string& dtype_str) {
    fill_basic_request(req, rng, data_dist, dtype_str, {"hidden_states"});
    const size_t count = request_elements(req, 2048u);
    app::AppTensorDesc c;
    c.para_name = "cos";
    c.para_dtype = app::AppDataType::FLOAT16;
    c.para_shape = {static_cast<uint32_t>(count)};
    c.para_data_f32.resize(count);
    app::AppTensorDesc s = c;
    s.para_name = "sin";
    for (size_t i = 0; i < count; ++i) {
        c.para_data_f32[i] = 1.0f;
        s.para_data_f32[i] = 0.0f;
    }
    req.para_parameters["cos"] = c;
    req.para_parameters["sin"] = s;
}

REGISTER_OP(JanusRopeOp);
}} // namespace aiacc::op
