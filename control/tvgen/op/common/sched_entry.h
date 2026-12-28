#ifndef AIACC_SCHED_ENTRY_H
#define AIACC_SCHED_ENTRY_H

#include <cstdint>

namespace aiacc { namespace op {
// Absolute issue cycle and instruction payload used by the Newton-division
// scheduler. Kept in the common layer so the copied GPLPU backend is standalone.
struct SchedEntry {
    uint32_t abs_cycle{0};
    uint32_t code{0};
};
}} // namespace aiacc::op

#endif
