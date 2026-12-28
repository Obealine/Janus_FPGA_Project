#include "janus_rmsnorm_op.h"

#include <algorithm>
#include <cmath>

namespace aiacc { namespace op {
using namespace janus;

namespace {
JanusRmsNormParams parse(const app::AppOperatorRequest& req) {
    JanusRmsNormParams p;
    p.hidden_size = get_u32_param(req, "hidden_size", req.para_dimensions.para_w ? req.para_dimensions.para_w : 2048u);
    p.input_bank = static_cast<uint8_t>(get_u32_param(req, "input_bank", 0));
    p.gamma_bank = static_cast<uint8_t>(get_u32_param(req, "gamma_bank", 1));
    p.inv_rms_bank = static_cast<uint8_t>(get_u32_param(req, "inv_rms_bank", 2));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 3));
    return p;
}
}

OpInstructionsBase* JanusRmsNormOp::compile(const app::AppOperatorRequest& req) {
    const JanusRmsNormParams p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_elements = p.hidden_size;
    out->total_steps = (p.hidden_size + 7u) / 8u;
    for (uint32_t w = 0; w < out->total_steps; ++w) {
        const uint32_t c = w * 16u;
        add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, c, ur_read_code(p.input_bank, p.input_addr + w));
        add_event(*out, iq::IQ_ID_UR_RDATA_1, 17, c, ur_read_code(p.gamma_bank, p.gamma_addr + w));
        add_event(*out, iq::IQ_ID_UR_RDATA_2, 17, c, ur_read_code(p.inv_rms_bank, p.inv_rms_addr));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 1u, rtovr_code(30));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 1u, rtovr_code(32));
        add_event(*out, iq::IQ_ID_FPMUL, 8, c + 2u, fpmul_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 6u, rtovr_code(3));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 6u, rtovr_code(31));
        add_event(*out, iq::IQ_ID_FPMUL, 8, c + 7u, fpmul_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_UR, 7, c + 13u, rtovr_code(3));
        add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, c + 14u, ur_write_code(p.output_bank, p.output_addr + w));
    }
    return out;
}

bool JanusRmsNormOp::calculate_golden(const app::AppOperatorRequest& req,
                                      std::vector<uint8_t>& golden_bin) {
    const size_t count = request_elements(req, 2048u);
    const auto x = tensor_values(req.para_inputs, "hidden_states", count);
    const auto gamma = tensor_values(req.para_parameters, "weight", count, 1.0f);
    const float inv_rms = req.para_parameters.count("inv_rms")
        ? tensor_values(req.para_parameters, "inv_rms", 1u, 1.0f)[0] : 1.0f;
    std::vector<float> y(count, 0.0f);
    for (size_t i = 0; i < count; ++i) y[i] = x[i] * inv_rms * gamma[i];
    golden_bin = floats_to_fp16(y);
    return true;
}

bool JanusRmsNormOp::generate_data(const app::AppOperatorRequest& req,
                                   std::vector<uint8_t>& input_bin,
                                   std::vector<uint8_t>& other_bin,
                                   std::vector<uint8_t>& alpha_bin) {
    const size_t count = request_elements(req, 2048u);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "hidden_states", count));
    other_bin = floats_to_fp16(tensor_values(req.para_parameters, "weight", count, 1.0f));
    alpha_bin = floats_to_fp16(tensor_values(req.para_parameters, "inv_rms", 1u, 1.0f));
    return true;
}

void JanusRmsNormOp::fill_random_request(app::AppOperatorRequest& req,
                                         std::mt19937& rng,
                                         std::uniform_real_distribution<float>& data_dist,
                                         const std::string& dtype_str) {
    fill_basic_request(req, rng, data_dist, dtype_str, {"hidden_states"});
    const size_t count = request_elements(req, 2048u);
    app::AppTensorDesc gamma;
    gamma.para_name = "weight";
    gamma.para_dtype = app::AppDataType::FLOAT16;
    gamma.para_shape = {static_cast<uint32_t>(count)};
    gamma.para_data_f32.assign(count, 1.0f);
    req.para_parameters["weight"] = gamma;
    app::AppTensorDesc inv;
    inv.para_name = "inv_rms";
    inv.para_dtype = app::AppDataType::FLOAT16;
    inv.para_shape = {1};
    inv.para_data_f32 = {1.0f};
    req.para_parameters["inv_rms"] = inv;
}

REGISTER_OP(JanusRmsNormOp);
}} // namespace aiacc::op
