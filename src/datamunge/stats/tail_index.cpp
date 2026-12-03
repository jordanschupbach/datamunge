/// @file tail_index.cpp
/// @brief Tail-index estimators (wrappers over the C API in tail_index.h).
#include <datamunge/stats/tail_index.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tail_index.h>

namespace datamunge::stats {

/// @brief Conversions between the C and C++ records.
namespace {
/// @brief C++ estimate from the C record.
TailIndexEstimate from_c(const datamunge_stats_TailIndexEstimate& e) {
    return {e.k, e.threshold, e.estimate, e.standard_error, e.lower, e.upper};
}
/// @brief C method from the C++ enumerator.
datamunge_stats_TailIndexMethod to_c(TailIndexMethod method) {
    return static_cast<datamunge_stats_TailIndexMethod>(method);
}
} // namespace

TailIndexEstimate tail_index(const std::vector<double>& data, std::size_t k, TailIndexMethod method,
                             double confidence) {
    datamunge_stats_TailIndexEstimate e{};
    base::check(datamunge_stats_tail_index(data.data(), data.size(), k, to_c(method), confidence, &e));
    return from_c(e);
}

std::vector<TailIndexEstimate> tail_index_path(const std::vector<double>& data, TailIndexMethod method,
                                               std::size_t k_min, std::size_t k_max, double confidence) {
    datamunge_stats_TailIndexEstimate* e = nullptr;
    std::size_t count = 0;
    base::check(datamunge_stats_tail_index_path(data.data(), data.size(), to_c(method), k_min, k_max, confidence,
                                                &e, &count));
    struct Release {
        datamunge_stats_TailIndexEstimate* p;
        ~Release() { datamunge_free(p); }
    } release{e};
    std::vector<TailIndexEstimate> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        out.push_back(from_c(e[i]));
    return out;
}

double weissman_quantile(const std::vector<double>& data, std::size_t k, double p) {
    double out = 0;
    base::check(datamunge_stats_weissman_quantile(data.data(), data.size(), k, p, &out));
    return out;
}

} // namespace datamunge::stats
