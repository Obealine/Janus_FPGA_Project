#include "janus_cfg_op.h"

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusCfgParams parse(const app::AppOperatorRequest& req) {
    JanusCfgParams p;
    p.elements = get_u32_param(req, "elements", static_cast<uint32_t>(request_elements(req, 2048u)));
    p.guidance_scale = req.para_parameters.count("guidance_scale")
        ? tensor_values(req.para_parameters, "guidance_scale", 1u, 5.0f)[0] : 5.0f;
    p.cond_bank = static_cast<uint8_t>(get_u32_param(req, "cond_bank", 0u));
    p.uncond_bank = static_cast<uint8_t>(get_u32_param(req, "uncond_bank", 1u));
    p.scale_bank = static_cast<uint8_t>(get_u32_param(req, "scale_bank", 2u));
    p.output_bank = static_cast<uint8_t>(get_u32_param(req, "output_bank", 3u));
    return p;
}
}

OpInstructionsBase* JanusCfgOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_elements = p.elements;
    out->total_steps = (p.elements + 7u) / 8u;
    for (uint32_t w = 0; w < out->total_steps; ++w) {
        const uint32_t c = w * 20u;
        add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, c, ur_read_code(p.cond_bank, w));
        add_event(*out, iq::IQ_ID_UR_RDATA_1, 17, c, ur_read_code(p.uncond_bank, w));
        add_event(*out, iq::IQ_ID_UR_RDATA_2, 17, c, ur_read_code(p.scale_bank, 0));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD, 7, c + 1u, rtovr_code(30));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD + 1u, 7, c + 1u, rtovr_code(31));
        add_event(*out, iq::IQ_ID_FPADD, 10, c + 2u, fpadd_fp16_code(true));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 7u, rtovr_code(4));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 7u, rtovr_code(32));
        add_event(*out, iq::IQ_ID_FPMUL, 8, c + 8u, fpmul_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD, 7, c + 13u, rtovr_code(31));
        add_event(*out, iq::IQ_ID_RTOVR_TO_FPADD + 1u, 7, c + 13u, rtovr_code(3));
        add_event(*out, iq::IQ_ID_FPADD, 10, c + 14u, fpadd_fp16_code());
        add_event(*out, iq::IQ_ID_RTOVR_TO_UR, 7, c + 18u, rtovr_code(4));
        add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, c + 19u, ur_write_code(p.output_bank, w));
    }
    return out;
}

bool JanusCfgOp::calculate_golden(const app::AppOperatorRequest& req,
                                  std::vector<uint8_t>& golden_bin) {
    const size_t count = request_elements(req, 2048u);
    const auto cond = tensor_values(req.para_inputs, "cond", count);
    const auto uncond = tensor_values(req.para_inputs, "uncond", count);
    const float scale = req.para_parameters.count("guidance_scale")
        ? tensor_values(req.para_parameters, "guidance_scale", 1u, 5.0f)[0] : 5.0f;
    std::vector<float> out(count, 0.0f);
    for (size_t i = 0; i < count; ++i) out[i] = uncond[i] + scale * (cond[i] - uncond[i]);
    golden_bin = floats_to_fp16(out);
    return true;
}

bool JanusCfgOp::generate_data(const app::AppOperatorRequest& req,
                               std::vector<uint8_t>& input_bin,
                               std::vector<uint8_t>& other_bin,
                               std::vector<uint8_t>& alpha_bin) {
    const size_t count = request_elements(req, 2048u);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "cond", count));
    other_bin = floats_to_fp16(tensor_values(req.para_inputs, "uncond", count));
    alpha_bin = floats_to_fp16(tensor_values(req.para_parameters, "guidance_scale", 1u, 5.0f));
    return true;
}

void JanusCfgOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                     std::uniform_real_distribution<float>& data_dist,
                                     const std::string& dtype_str) {
    fill_basic_request(req, rng, data_dist, dtype_str, {"cond", "uncond"});
    app::AppTensorDesc scale;
    scale.para_name = "guidance_scale";
    scale.para_dtype = app::AppDataType::FLOAT16;
    scale.para_shape = {1};
    scale.para_data_f32 = {5.0f};
    req.para_parameters["guidance_scale"] = scale;
}

REGISTER_OP(JanusCfgOp);
}} // namespace aiacc::op
