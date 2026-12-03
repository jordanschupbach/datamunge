/// @file banker.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/banker.h).

#include <datamunge/algorithms/banker.h>
#include <datamunge/algorithms/banker.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {

std::uint64_t banker_count_safe_sequences(const std::vector<std::vector<int>>& allocation,
                                          const std::vector<std::vector<int>>& max_demand,
                                          const std::vector<int>&              available) {
    const std::size_t n = allocation.size(), m = available.size();
    std::uint64_t     out = 0;
    if (n > 24) {
        base::check(datamunge_algorithms_banker_count_safe_sequences(nullptr, nullptr, available.data(), n, m, &out));
        return out;
    }
    if (max_demand.size() != n) throw std::invalid_argument("banker_count_safe_sequences: shape mismatch");
    for (std::size_t i = 0; i < n; ++i)
        if (allocation[i].size() != m || max_demand[i].size() != m)
            throw std::invalid_argument("banker_count_safe_sequences: shape mismatch");
    const auto alloc = detail::banker_flatten(allocation, n, m);
    const auto claim = detail::banker_flatten(max_demand, n, m);
    base::check(datamunge_algorithms_banker_count_safe_sequences(alloc.data(), claim.data(), available.data(), n, m,
                                                                 &out));
    return out;
}

std::vector<std::size_t> deadlocked_processes(const std::vector<std::vector<int>>& allocation,
                                              const std::vector<std::vector<int>>& requests,
                                              const std::vector<int>&              available) {
    const std::size_t n = allocation.size(), m = available.size();
    const auto        alloc = detail::banker_flatten(allocation, n, m);
    const auto        req   = detail::banker_flatten(requests, n, m);
    std::vector<std::size_t> stuck(n);
    std::size_t              size = 0;
    base::check(datamunge_algorithms_deadlocked_processes(alloc.data(), req.data(), available.data(), n, m,
                                                          stuck.data(), &size));
    stuck.resize(size);
    return stuck;
}

AllocationRun simulate_resource_allocation(const std::vector<std::vector<int>>& max_demand,
                                           const std::vector<int>& total, AllocationPolicy policy,
                                           std::size_t max_steps, std::uint64_t seed) {
    const std::size_t n = max_demand.size(), m = total.size();
    const auto c_policy = policy == AllocationPolicy::Banker ? DATAMUNGE_ALGORITHMS_ALLOCATION_BANKER
                                                             : DATAMUNGE_ALGORITHMS_ALLOCATION_GRANT_IF_AVAILABLE;
    datamunge_algorithms_AllocationRun c{};
    for (std::size_t i = 0; i < n; ++i)
        if (max_demand[i].size() != m) {
            // Claims of the rows before the malformed one are checked first, as in a row-by-row scan.
            const auto head = detail::banker_flatten(max_demand, i, m);
            base::check(datamunge_algorithms_simulate_resource_allocation(head.data(), total.data(), i, m, c_policy, 0,
                                                                          seed, &c));
            throw std::invalid_argument("simulate_resource_allocation: shape mismatch");
        }
    const auto claim = detail::banker_flatten(max_demand, n, m);
    base::check(datamunge_algorithms_simulate_resource_allocation(claim.data(), total.data(), n, m, c_policy,
                                                                  max_steps, seed, &c));
    AllocationRun run;
    run.deadlocked    = c.deadlocked;
    run.steps         = c.steps;
    run.jobs_finished = c.jobs_finished;
    run.grants        = c.grants;
    run.denials       = c.denials;
    run.blocked       = c.blocked;
    run.utilisation   = c.utilisation;
    return run;
}

}  // namespace datamunge::algorithms
