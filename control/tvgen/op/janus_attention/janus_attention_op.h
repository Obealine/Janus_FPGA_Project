#ifndef AIACC_JANUS_ATTENTION_OP_H
#define AIACC_JANUS_ATTENTION_OP_H

#include "../common/janus_op_common.h"

namespace aiacc { namespace op {
struct JanusAttentionParams {
    uint32_t num_heads{16};
    uint32_t head_dim{128};
    uint32_t q_len{1};
    uint32_t kv_len{1024};
    uint8_t q_bank{0};
    uint8_t k_bank{1};
    uint8_t v_bank{2};
    uint8_t output_bank{3};
};

class JanusAttentionOp : public OpBase {
public:
    std::string get_name() const override { return "janus_attention"; }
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
