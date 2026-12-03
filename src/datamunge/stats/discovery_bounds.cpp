/// @file discovery_bounds.cpp
/// @brief Storey q-values and Simes discovery bounds (wrappers over the C API in discovery_bounds.h).

#include <datamunge/stats/discovery_bounds.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/discovery_bounds.h>

#include <utility>

namespace datamunge::stats {

std::vector<StoreyQValueFit> storey_qvalues(const std::vector<double>& p,
                                           const std::vector<double>& thresholds, bool add_one) {
    const std::size_t n = p.size(), k = thresholds.size();
    std::vector<double> fractions(k), q(k * n);
    base::check(datamunge_stats_storey_qvalues(p.data(), n, thresholds.data(), k, add_one ? 1 : 0,
                                               fractions.data(), q.data()));
    std::vector<StoreyQValueFit> result;
    result.reserve(k);
    for (std::size_t t = 0; t < k; ++t)
        result.push_back(StoreyQValueFit{thresholds[t], fractions[t],
                                         std::vector<double>(q.begin() + static_cast<std::ptrdiff_t>(t * n),
                                                             q.begin() + static_cast<std::ptrdiff_t>((t + 1) * n))});
    return result;
}

SimesDiscoveryBounds::SimesDiscoveryBounds(std::vector<double> p, double alpha)
    : p_(std::move(p)), alpha_(alpha), nonrejected_size_(0) {
    datamunge_stats_SimesDiscoveryBounds state{};
    base::check(datamunge_stats_SimesDiscoveryBounds_init(p_.data(), p_.size(), alpha_, &state));
    nonrejected_size_ = state.nonrejected_size;
}

std::size_t SimesDiscoveryBounds::lower_bound(const std::vector<std::size_t>& indices) const {
    const datamunge_stats_SimesDiscoveryBounds state{p_.data(), p_.size(), alpha_, nonrejected_size_};
    std::size_t out = 0;
    base::check(datamunge_stats_SimesDiscoveryBounds_lower_bound(&state, indices.data(), indices.size(), &out));
    return out;
}

} // namespace datamunge::stats
