#ifndef AIACC_JANUS_OP_COMMON_H
#define AIACC_JANUS_OP_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "op_base.h"
#include "op_instructions_base.h"
#include "op_registry.h"
#include "../../app/app_json_parser.h"
#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"

namespace aiacc {
namespace op {
namespace janus {

struct JanusScheduleEvent {
    uint32_t cycle{0};
    uint32_t code{0};
};

inline uint64_t janus_header41(bool vld, bool jump, uint8_t dly) {
    uint64_t h = 0;
    h |= static_cast<uint64_t>(dly & 0x7u) << 10;
    h |= static_cast<uint64_t>(jump ? 1u : 0u) << 39;
    h |= static_cast<uint64_t>(vld ? 1u : 0u) << 40;
    return h;
}

inline std::vector<uint8_t> janus_pack_instruction(bool vld, bool jump,
                                                   uint8_t dly,
                                                   uint32_t code,
                                                   uint32_t code_bits) {
    const uint32_t total_bits = 41u + code_bits;
    const uint32_t bytes = (total_bits + 7u) / 8u;
    const unsigned __int128 value =
        (static_cast<unsigned __int128>(janus_header41(vld, jump, dly)) << code_bits) |
        (static_cast<unsigned __int128>(code) &
         ((static_cast<unsigned __int128>(1) << code_bits) - 1u));
    std::vector<uint8_t> out(bytes, 0);
    for (uint32_t i = 0; i < bytes; ++i) {
        const uint32_t shift = (bytes - 1u - i) * 8u;
        out[i] = static_cast<uint8_t>((value >> shift) & 0xFFu);
    }
    return out;
}

inline std::vector<uint8_t> janus_schedule_bytes(
    std::vector<JanusScheduleEvent> events, uint32_t code_bits) {
    std::sort(events.begin(), events.end(),
              [](const JanusScheduleEvent& a, const JanusScheduleEvent& b) {
                  return a.cycle < b.cycle;
              });
    std::vector<uint8_t> out;
    int64_t prev = -1;
    for (const auto& e : events) {
        int64_t delay = (prev < 0) ? static_cast<int64_t>(e.cycle)
                                   : static_cast<int64_t>(e.cycle) - prev - 1;
        while (delay > 7) {
            const auto nop = janus_pack_instruction(false, false, 7, 0, code_bits);
            out.insert(out.end(), nop.begin(), nop.end());
            delay -= 8;
        }
        const auto inst = janus_pack_instruction(true, false,
                                                 static_cast<uint8_t>(std::max<int64_t>(0, delay)),
                                                 e.code, code_bits);
        out.insert(out.end(), inst.begin(), inst.end());
        prev = static_cast<int64_t>(e.cycle);
    }
    if (!events.empty()) {
        const auto end = janus_pack_instruction(true, true, 0, 0, code_bits);
        out.insert(out.end(), end.begin(), end.end());
    }
    return out;
}

inline uint32_t ur_read_code(uint8_t bank, uint32_t addr) {
    return 1u | ((static_cast<uint32_t>(bank) & 0x7u) << 1) |
           ((addr & 0xFFu) << 4);
}

inline uint32_t ur_write_code(uint8_t bank, uint32_t addr, uint16_t wbe = 0xFFFFu) {
    return 1u | ((static_cast<uint32_t>(bank) & 0x7u) << 1) |
           ((addr & 0xFFu) << 4) |
           ((static_cast<uint32_t>(wbe) & 0xFFFFu) << 12);
}

inline uint32_t rtovr_code(uint8_t source) {
    return 1u | ((static_cast<uint32_t>(source) & 0x3Fu) << 1);
}

inline uint32_t fpmul_fp16_code() {
    // valid=1, src_precision=0, dst_precision=0, smc_id_en=31
    return 1u | (31u << 3);
}

inline uint32_t fpadd_fp16_code(bool is_sub = false) {
    // valid=1, FP16 source/destination, optional subtract, smc_id_en=31
    return 1u | (is_sub ? (1u << 4) : 0u) | (31u << 5);
}

struct JanusOpInstructions : public OpInstructionsBase {
    std::string op_name;
    uint32_t total_steps{0};
    uint32_t total_elements{0};
    std::map<uint32_t, uint32_t> code_bits;
    std::map<uint32_t, std::vector<JanusScheduleEvent>> streams;

    std::vector<IqInstructionFile> get_iq_files() const override {
        std::vector<IqInstructionFile> files;
        for (const auto& kv : streams) {
            if (kv.second.empty()) continue;
            const uint32_t bits = code_bits.count(kv.first) ? code_bits.at(kv.first) : 7u;
            IqInstructionFile file;
            file.para_iq_id = kv.first;
            file.para_iq_name = "janus_" + iq::get_iq_name(kv.first);
            file.para_width_bits = 41u + bits;
            file.para_data = janus_schedule_bytes(kv.second, bits);
            files.push_back(std::move(file));
        }
        return files;
    }

    std::string get_operator_name() const override { return op_name; }
    uint32_t get_total_steps() const override { return total_steps; }
    uint32_t get_total_elements() const override { return total_elements; }

    std::vector<uint8_t> serialize() const override {
        std::vector<uint8_t> out;
        for (const auto& file : get_iq_files())
            out.insert(out.end(), file.para_data.begin(), file.para_data.end());
        return out;
    }
};

inline void add_event(JanusOpInstructions& inst, uint32_t iq_id,
                      uint32_t bits, uint32_t cycle, uint32_t code) {
    inst.code_bits[iq_id] = bits;
    inst.streams[iq_id].push_back({cycle, code});
}

inline uint32_t get_u32_param(const app::AppOperatorRequest& req,
                              const std::string& key, uint32_t def) {
    const auto it = req.para_parameters.find(key);
    if (it == req.para_parameters.end()) return def;
    if (!it->second.para_data_i32.empty()) return static_cast<uint32_t>(it->second.para_data_i32[0]);
    if (!it->second.para_data_f32.empty()) return static_cast<uint32_t>(it->second.para_data_f32[0]);
    return def;
}

inline const app::AppTensorDesc* first_tensor(
    const std::map<std::string, app::AppTensorDesc>& tensors,
    const std::string& preferred) {
    const auto it = tensors.find(preferred);
    if (it != tensors.end()) return &it->second;
    return tensors.empty() ? nullptr : &tensors.begin()->second;
}

inline std::vector<float> tensor_values(const std::map<std::string, app::AppTensorDesc>& tensors,
                                        const std::string& preferred,
                                        size_t count, float fill = 0.0f) {
    std::vector<float> out(count, fill);
    const auto* desc = first_tensor(tensors, preferred);
    if (!desc) return out;
    if (!desc->para_data_f32.empty()) {
        for (size_t i = 0; i < std::min(count, desc->para_data_f32.size()); ++i) out[i] = desc->para_data_f32[i];
    } else {
        for (size_t i = 0; i < std::min(count, desc->para_data_i32.size()); ++i) out[i] = static_cast<float>(desc->para_data_i32[i]);
    }
    return out;
}

inline void append_fp16(std::vector<uint8_t>& out, float value) {
    const uint16_t h = app::float32_to_float16(value);
    out.push_back(static_cast<uint8_t>(h & 0xFFu));
    out.push_back(static_cast<uint8_t>(h >> 8));
}

inline std::vector<uint8_t> floats_to_fp16(const std::vector<float>& values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * 2u);
    for (float v : values) append_fp16(out, v);
    return out;
}

inline size_t request_elements(const app::AppOperatorRequest& req, size_t fallback = 8u) {
    const auto& d = req.para_dimensions;
    const size_t n = static_cast<size_t>(d.para_n) * d.para_c * d.para_h * d.para_w;
    return n == 0 ? fallback : n;
}

inline void fill_basic_request(app::AppOperatorRequest& req, std::mt19937& rng,
                               std::uniform_real_distribution<float>& dist,
                               const std::string& dtype,
                               const std::vector<std::string>& names) {
    req.para_dimensions.para_n = req.para_dimensions.para_n ? req.para_dimensions.para_n : 1;
    req.para_dimensions.para_c = req.para_dimensions.para_c ? req.para_dimensions.para_c : 1;
    req.para_dimensions.para_h = req.para_dimensions.para_h ? req.para_dimensions.para_h : 1;
    req.para_dimensions.para_w = req.para_dimensions.para_w ? req.para_dimensions.para_w : 8;
    const size_t count = request_elements(req, 8u);
    for (const auto& name : names) {
        app::AppTensorDesc t;
        t.para_name = name;
        t.para_dtype = app::AppJsonParser::parse_dtype(dtype);
        t.para_shape = {static_cast<uint32_t>(count)};
        t.para_data_f32.resize(count);
        for (float& v : t.para_data_f32) v = dist(rng);
        req.para_inputs[name] = t;
    }
}

inline void emit_elementwise_fp16_chain(JanusOpInstructions& out,
                                        size_t words,
                                        uint8_t input_bank,
                                        uint8_t output_bank,
                                        uint32_t source_a,
                                        uint32_t source_b,
                                        uint32_t result_source,
                                        uint32_t cycle_base = 0) {
    constexpr uint32_t kWordBytes = 16u;
    for (size_t w = 0; w < words; ++w) {
        const uint32_t c = cycle_base + static_cast<uint32_t>(w) * 16u;
        add_event(out, iq::IQ_ID_UR_RDATA_0, 17, c, ur_read_code(input_bank, static_cast<uint32_t>(w)));
        add_event(out, iq::IQ_ID_UR_RDATA_1, 17, c, ur_read_code(static_cast<uint8_t>(input_bank + 1u), static_cast<uint32_t>(w)));
        add_event(out, iq::IQ_ID_RTOVR_TO_FPMUL, 7, c + 1u, rtovr_code(static_cast<uint8_t>(source_a)));
        add_event(out, iq::IQ_ID_RTOVR_TO_FPMUL + 1u, 7, c + 1u, rtovr_code(static_cast<uint8_t>(source_b)));
        add_event(out, iq::IQ_ID_FPMUL, 8, c + 2u, fpmul_fp16_code());
        add_event(out, iq::IQ_ID_RTOVR_TO_UR, 7, c + 8u, rtovr_code(static_cast<uint8_t>(result_source)));
        add_event(out, iq::IQ_ID_UR_WDATA_0, 33, c + 9u,
                  ur_write_code(output_bank, static_cast<uint32_t>(w)));
    }
    (void)kWordBytes;
}

} // namespace janus
} // namespace op
} // namespace aiacc

#endif
