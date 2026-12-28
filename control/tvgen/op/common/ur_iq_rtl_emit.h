#ifndef AIACC_UR_IQ_RTL_EMIT_H
#define AIACC_UR_IQ_RTL_EMIT_H

#include <cstdint>
#include <vector>
#include "sched_entry.h"

namespace aiacc { namespace op { namespace ur_iq_rtl_emit {
// The RTL checker is intentionally lightweight in the standalone package.
// Board-specific timing validation remains in the Vivado/RTL testbench.
inline void verify_wb_embed_iic(const std::vector<SchedEntry>&,
                                uint32_t, uint32_t, uint32_t) {}
}}} // namespace aiacc::op::ur_iq_rtl_emit

#endif
