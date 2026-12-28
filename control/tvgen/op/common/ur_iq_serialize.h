#ifndef AIACC_UR_IQ_SERIALIZE_H
#define AIACC_UR_IQ_SERIALIZE_H

#include <cstdint>
#include <functional>
#include <vector>

namespace aiacc { namespace op { namespace ur_iq_serialize {
inline int32_t iq_target_dly_from_abs(int32_t previous_abs, int32_t target_abs) {
    return previous_abs < 0 ? target_abs : target_abs - previous_abs - 1;
}
inline uint32_t serialize_code(uint32_t code, uint32_t bits) {
    return bits >= 32u ? code : code & ((1u << bits) - 1u);
}
inline std::vector<uint8_t> make_instruction(uint32_t valid, uint32_t jump,
    uint32_t, uint32_t, uint32_t, uint32_t dly, uint32_t, uint32_t,
    uint32_t, uint32_t code, uint32_t code_bits) {
    const uint32_t bytes = (41u + code_bits + 7u) / 8u;
    unsigned __int128 value = 0;
    value |= static_cast<unsigned __int128>(dly & 7u) << code_bits + 10u;
    value |= static_cast<unsigned __int128>(jump & 1u) << code_bits + 39u;
    value |= static_cast<unsigned __int128>(valid & 1u) << code_bits + 40u;
    value |= static_cast<unsigned __int128>(serialize_code(code, code_bits));
    std::vector<uint8_t> out(bytes, 0);
    for (uint32_t i = 0; i < bytes; ++i)
        out[bytes - 1u - i] = static_cast<uint8_t>(value >> (i * 8u));
    return out;
}
inline void emit_dummy_for_long_delay(uint32_t& total_delay, const std::function<void()>& emit) {
    while (total_delay > 7u) { emit(); total_delay -= 8u; }
}
inline std::vector<uint8_t> serialize_ur_wdata_inst(uint32_t valid, uint32_t jump,
    uint32_t a, uint32_t b, uint32_t c, uint32_t dly, uint32_t d, uint32_t e,
    uint32_t f, uint32_t code) {
    return make_instruction(valid, jump, a, b, c, dly, d, e, f, code, 28u);
}
}}} // namespace aiacc::op::ur_iq_serialize

#endif
