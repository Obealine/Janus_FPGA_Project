#include "janus_siglip_patch_op.h"

#include <algorithm>
#include <cmath>

namespace aiacc { namespace op {
using namespace janus;
namespace {
JanusSiglipPatchParams parse(const app::AppOperatorRequest& req) {
    JanusSiglipPatchParams p;
    p.image_size = get_u32_param(req, "image_size", 384u);
    p.patch_size = get_u32_param(req, "patch_size", 16u);
    p.channels = get_u32_param(req, "channels", 3u);
    p.vision_width = get_u32_param(req, "vision_width", 1024u);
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
    out.reserve(t->para_data_i32.size());
    for (int32_t x : t->para_data_i32) out.push_back(static_cast<float>(x));
    return out;
}
}

OpInstructionsBase* JanusSiglipPatchOp::compile(const app::AppOperatorRequest& req) {
    const auto p = parse(req);
    const uint32_t grid = p.patch_size ? p.image_size / p.patch_size : 0u;
    const uint32_t patches = grid * grid;
    const uint32_t in_words = (p.channels * p.patch_size * p.patch_size + 7u) / 8u;
    const uint32_t out_words = (p.vision_width + 7u) / 8u;
    auto* out = new JanusOpInstructions();
    out->op_name = get_name();
    out->total_steps = patches * std::max(in_words, out_words);
    out->total_elements = patches * p.vision_width;
    uint32_t cycle = 0;
    for (uint32_t patch = 0; patch < patches; ++patch) {
        for (uint32_t w = 0; w < std::max(in_words, out_words); ++w) {
            if (w < in_words) {
                add_event(*out, iq::IQ_ID_UR_RDATA_0, 17, cycle,
                          ur_read_code(p.input_bank, patch * in_words + w));
            }
            add_event(*out, iq::IQ_ID_RESERVED_START, 32, cycle + 1u,
                      ((patch & 0xFFFFu) << 16) | (w & 0xFFFFu));
            if (w < out_words) {
                add_event(*out, iq::IQ_ID_UR_WDATA_0, 33, cycle + 2u,
                          ur_write_code(p.output_bank, patch * out_words + w));
            }
            cycle += 3u;
        }
    }
    return out;
}

bool JanusSiglipPatchOp::calculate_golden(const app::AppOperatorRequest& req,
                                          std::vector<uint8_t>& golden_bin) {
    const auto p = parse(req);
    const uint32_t grid = p.patch_size ? p.image_size / p.patch_size : 0u;
    const uint32_t patches = grid * grid;
    const size_t patch_values = static_cast<size_t>(p.channels) * p.patch_size * p.patch_size;
    const auto image = tensor_values(req.para_inputs, "image",
                                     static_cast<size_t>(p.channels) * p.image_size * p.image_size);
    const auto projection = values_or_empty(find_tensor(req.para_parameters, "projection"));
    const auto bias_raw = values_or_empty(find_tensor(req.para_parameters, "bias"));
    std::vector<float> bias(p.vision_width, 0.0f);
    for (size_t i = 0; i < std::min(bias.size(), bias_raw.size()); ++i) bias[i] = bias_raw[i];
    std::vector<float> y(static_cast<size_t>(patches) * p.vision_width, 0.0f);
    for (uint32_t py = 0; py < grid; ++py) {
        for (uint32_t px = 0; px < grid; ++px) {
            const uint32_t patch = py * grid + px;
            std::vector<float> patch_x(patch_values, 0.0f);
            size_t q = 0;
            for (uint32_t c = 0; c < p.channels; ++c)
                for (uint32_t dy = 0; dy < p.patch_size; ++dy)
                    for (uint32_t dx = 0; dx < p.patch_size; ++dx) {
                        const size_t src = static_cast<size_t>(c) * p.image_size * p.image_size +
                            static_cast<size_t>(py * p.patch_size + dy) * p.image_size + px * p.patch_size + dx;
                        patch_x[q++] = src < image.size() ? image[src] : 0.0f;
                    }
            for (uint32_t e = 0; e < p.vision_width; ++e) {
                float acc = bias[e < bias.size() ? e : 0];
                if (projection.size() >= static_cast<size_t>(p.vision_width) * patch_values) {
                    const size_t row = static_cast<size_t>(e) * patch_values;
                    for (size_t k = 0; k < patch_values; ++k) acc += projection[row + k] * patch_x[k];
                } else {
                    float mean = 0.0f;
                    for (float v : patch_x) mean += v;
                    acc += patch_x.empty() ? 0.0f : mean / static_cast<float>(patch_x.size());
                }
                y[static_cast<size_t>(patch) * p.vision_width + e] = acc;
            }
        }
    }
    golden_bin = floats_to_fp16(y);
    return true;
}

bool JanusSiglipPatchOp::generate_data(const app::AppOperatorRequest& req,
                                       std::vector<uint8_t>& input_bin,
                                       std::vector<uint8_t>& other_bin,
                                       std::vector<uint8_t>& alpha_bin) {
    const auto p = parse(req);
    input_bin = floats_to_fp16(tensor_values(req.para_inputs, "image",
        static_cast<size_t>(p.channels) * p.image_size * p.image_size));
    other_bin = floats_to_fp16(values_or_empty(find_tensor(req.para_parameters, "projection")));
    alpha_bin = floats_to_fp16(values_or_empty(find_tensor(req.para_parameters, "bias")));
    return true;
}

void JanusSiglipPatchOp::fill_random_request(app::AppOperatorRequest& req, std::mt19937& rng,
                                             std::uniform_real_distribution<float>& data_dist,
                                             const std::string& dtype_str) {
    const auto p = parse(req);
    req.para_dimensions.para_n = 1;
    req.para_dimensions.para_c = p.channels;
    req.para_dimensions.para_h = p.image_size;
    req.para_dimensions.para_w = p.image_size;
    app::AppTensorDesc image;
    image.para_name = "image";
    image.para_dtype = app::AppJsonParser::parse_dtype(dtype_str);
    image.para_shape = {1u, p.channels, p.image_size, p.image_size};
    image.para_data_f32.resize(static_cast<size_t>(p.channels) * p.image_size * p.image_size);
    for (float& v : image.para_data_f32) v = data_dist(rng);
    req.para_inputs["image"] = std::move(image);
}

REGISTER_OP(JanusSiglipPatchOp);
}} // namespace aiacc::op
