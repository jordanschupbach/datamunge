/// @file isotonic_regression.cpp
/// @brief Weighted pool-adjacent-violators fit (wrappers over the C API in isotonic_regression.h).

#include <datamunge/stats/isotonic_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/isotonic_regression.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace datamunge::stats {

// IsotonicBlock is layout-compatible with the C block, so predict() passes the blocks without copying.
static_assert(sizeof(IsotonicBlock) == sizeof(datamunge_stats_IsotonicBlock) &&
              std::is_standard_layout_v<IsotonicBlock> &&
              offsetof(IsotonicBlock, first_x) == offsetof(datamunge_stats_IsotonicBlock, first_x) &&
              offsetof(IsotonicBlock, last_x) == offsetof(datamunge_stats_IsotonicBlock, last_x) &&
              offsetof(IsotonicBlock, level) == offsetof(datamunge_stats_IsotonicBlock, level) &&
              offsetof(IsotonicBlock, observations) == offsetof(datamunge_stats_IsotonicBlock, observations));

IsotonicModel fit_isotonic(const std::vector<double>& x, const std::vector<double>& response,
    const IsotonicOptions& options) {
    if (response.size() != x.size())
        throw std::invalid_argument("isotonic regression: invalid data, weights or direction");
    datamunge_stats_IsotonicModel c{};
    base::check(datamunge_stats_fit_isotonic(x.data(), response.data(), x.size(),
                                             static_cast<datamunge_stats_IsotonicDirection>(options.direction),
                                             options.weights.data(), options.weights.size(), &c));
    IsotonicModel result;
    result.blocks_.reserve(c.block_count);
    for (std::size_t i = 0; i < c.block_count; ++i)
        result.blocks_.push_back({c.blocks[i].first_x, c.blocks[i].last_x, c.blocks[i].level, c.blocks[i].observations});
    result.fitted_.assign(c.fitted, c.fitted + c.fitted_count);
    datamunge_stats_IsotonicModel_free(&c);
    return result;
}

double IsotonicModel::predict(double x) const {
    double out = 0.0;
    base::check(datamunge_stats_isotonic_predict(reinterpret_cast<const datamunge_stats_IsotonicBlock*>(blocks_.data()),
                                                 blocks_.size(), x, &out));
    return out;
}

std::vector<double> IsotonicModel::predict(const std::vector<double>& x) const {
    std::vector<double> result;
    result.reserve(x.size());
    for (double value : x)
        result.push_back(predict(value));
    return result;
}

} // namespace datamunge::stats
