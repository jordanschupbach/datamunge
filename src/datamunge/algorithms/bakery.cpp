/// @file bakery.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/bakery.h).

#include <datamunge/algorithms/bakery.h>
#include <datamunge/algorithms/bakery.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

datamunge_algorithms_BakeryModelOptions c_options(const BakeryModelOptions& o) {
    return {o.processes, o.use_choosing, o.max_ticket};
}

datamunge_algorithms_BakeryLock* create_lock(std::size_t threads) {
    datamunge_algorithms_BakeryLock* lock = nullptr;
    base::check(datamunge_algorithms_BakeryLock_create(threads, &lock));
    return lock;
}

}  // namespace

BakeryLock::BakeryLock(std::size_t threads) : lock_(create_lock(threads)) {}

void BakeryLock::lock(std::size_t id) { base::check(datamunge_algorithms_BakeryLock_lock(lock_.get(), id)); }

void BakeryLock::unlock(std::size_t id) { base::check(datamunge_algorithms_BakeryLock_unlock(lock_.get(), id)); }

BakeryCheck bakery_model_check(const BakeryModelOptions& options) {
    const auto o = c_options(options);
    struct Owner {
        datamunge_algorithms_BakeryCheck c{};
        ~Owner() { datamunge_algorithms_BakeryCheck_free(&c); }
    } owner;
    base::check(datamunge_algorithms_bakery_model_check(&o, &owner.c));
    const auto& c = owner.c;
    BakeryCheck out;
    out.states           = c.states;
    out.transitions      = c.transitions;
    out.cut_by_bound     = c.cut_by_bound;
    out.mutual_exclusion = c.mutual_exclusion;
    out.max_critical     = c.max_critical;
    for (std::size_t k = 0; k < c.counterexample_size; ++k)
        out.counterexample.push_back({c.counterexample[k].process, c.counterexample[k].action});
    return out;
}

BakerySimulation bakery_simulate(const BakeryModelOptions& options, std::size_t steps, std::uint64_t seed) {
    const auto o = c_options(options);
    struct Owner {
        datamunge_algorithms_BakerySimulation c{};
        ~Owner() { datamunge_algorithms_BakerySimulation_free(&c); }
    } owner;
    base::check(datamunge_algorithms_bakery_simulate(&o, steps, seed, &owner.c));
    const auto&       c = owner.c;
    const std::size_t n = c.processes;
    BakerySimulation  out;
    out.phase.reserve(c.steps);
    out.number.reserve(c.steps);
    for (std::size_t t = 0; t < c.steps; ++t) {
        std::vector<BakeryPhase> ph(n);
        for (std::size_t k = 0; k < n; ++k) ph[k] = static_cast<BakeryPhase>(c.phase[t * n + k]);
        out.phase.push_back(std::move(ph));
        out.number.emplace_back(c.number + t * n, c.number + (t + 1) * n);
    }
    out.entries.assign(c.entries, c.entries + n);
    out.order.assign(c.order, c.order + c.order_size);
    out.violations = c.violations;
    return out;
}

}  // namespace datamunge::algorithms
