#ifndef AIACC_JANUS_CFG_OP_H
#define AIACC_JANUS_CFG_OP_H

#include "../common/janus_op_common.h"

namespace aiacc { namespace op {
struct JanusCfgParams {
    uint32_t elements{2048};
    float guidance_scale{5.0f};
    uint8_t cond_bank{0};
    uint8_t uncond_bank{1};
    uint8_t scale_bank{2};
    uint8_t output_bank{3};
};

class JanusCfgOp : public OpBase {
public:
    std::string get_name() const override { return "janus_cfg"; }
    OpInstructionsBase* compile(const app::AppOperatorRequest& req) override;
    bool calculate_golden(const app::AppOperatorRequest& req, std::vector<uint8_t>& golden_bin) override;
    bool generate_data(const app::AppOperatorRequest& req, std::vector<uint8_t>& input_bin,
                       std::vector<uint8_t>& other_bin, std::vector<uint8_t>& alpha_bin) override;
    void fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                             std::uniform_real_distribution<float>& data_dist,
                             const std::string& dtype_str) override;
};
}} // namespace aiacc::op

#endif
