#ifndef AIACC_JANUS_GEN_HEAD_OP_H
#define AIACC_JANUS_GEN_HEAD_OP_H

#include "../common/janus_op_common.h"

namespace aiacc { namespace op {
struct JanusGenHeadParams {
    uint32_t image_tokens{576};
    uint32_t hidden_size{2048};
    uint8_t hidden_bank{0};
    uint8_t logits_bank{1};
};

class JanusGenHeadOp : public OpBase {
public:
    std::string get_name() const override { return "janus_gen_head"; }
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
