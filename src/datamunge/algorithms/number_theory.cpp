/// @file number_theory.cpp
/// @brief Baby-step giant-step, element order and primitive roots (wrapper over
///        datamunge/algorithms/number_theory.h).

#include <datamunge/algorithms/number_theory.h>
#include <datamunge/algorithms/number_theory.hpp>
#include <datamunge/base/bridge.hpp>

#include <cstdint>
#include <vector>

namespace datamunge::algorithms {

DiscreteLog baby_step_giant_step(std::uint64_t base, std::uint64_t target, std::uint64_t p) {
    datamunge_algorithms_DiscreteLog r{};
    base::check(datamunge_algorithms_baby_step_giant_step(base, target, p, &r));
    return DiscreteLog{r.exists, r.exponent};
}

BsgsTrace baby_step_giant_step_trace(std::uint64_t base, std::uint64_t target, std::uint64_t p,
                                     std::uint64_t order, std::uint64_t table_size, bool record) {
    datamunge_algorithms_BsgsTrace c{};
    base::check(datamunge_algorithms_baby_step_giant_step_trace(base, target, p, order, table_size, record, &c));
    base::Handle<datamunge_algorithms_BsgsTrace, datamunge_algorithms_BsgsTrace_free> owned(&c);
    BsgsTrace out;
    out.exists      = c.exists;
    out.exponent    = c.exponent;
    out.order       = c.order;
    out.table_size  = c.table_size;
    out.baby_steps  = c.baby_steps;
    out.giant_steps = c.giant_steps;
    out.giant_index = c.giant_index;
    out.baby_index  = c.baby_index;
    if (c.baby_count) out.baby.assign(c.baby, c.baby + c.baby_count);
    if (c.giant_count) out.giant.assign(c.giant, c.giant + c.giant_count);
    return out;
}

std::uint64_t element_order(std::uint64_t g, std::uint64_t p) {
    std::uint64_t out = 0;
    base::check(datamunge_algorithms_element_order(g, p, &out));
    return out;
}

std::uint64_t primitive_root(std::uint64_t p) {
    std::uint64_t out = 0;
    base::check(datamunge_algorithms_primitive_root(p, &out));
    return out;
}

} // namespace datamunge::algorithms
