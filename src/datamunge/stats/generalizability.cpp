/// @file generalizability.cpp
/// @brief G-study variance components and D-studies (wrappers over the C API in generalizability.h).
#include <datamunge/stats/generalizability.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/generalizability.h>

namespace datamunge::stats {

GStudy g_study(const std::vector<double>& scores, const std::vector<std::size_t>& levels) {
    datamunge_stats_GStudy c{};
    base::check(datamunge_stats_g_study(scores.data(), scores.size(), levels.data(), levels.size(), &c));
    GStudy g;
    g.levels.assign(c.levels, c.levels + c.level_count);
    g.grand_mean = c.grand_mean;
    g.components.reserve(c.component_count);
    for (std::size_t i = 0; i < c.component_count; ++i) {
        const auto& v = c.components[i];
        VarianceComponent vc;
        vc.factors.assign(v.factors, v.factors + v.factor_count);
        vc.df = v.df;
        vc.sum_of_squares = v.sum_of_squares;
        vc.mean_square = v.mean_square;
        vc.raw_variance = v.raw_variance;
        vc.variance = v.variance;
        vc.standard_error = v.standard_error;
        vc.percent = v.percent;
        g.components.push_back(std::move(vc));
    }
    datamunge_stats_GStudy_free(&c);
    return g;
}

DStudy d_study(const GStudy& g, const std::vector<double>& facet_sizes) {
    // Borrowed C view of the C++ study (no copies of the factor lists).
    std::vector<datamunge_stats_VarianceComponent> components;
    components.reserve(g.components.size());
    for (const auto& vc : g.components)
        components.push_back({const_cast<std::size_t*>(vc.factors.data()), vc.factors.size(), vc.df,
                              vc.sum_of_squares, vc.mean_square, vc.raw_variance, vc.variance, vc.standard_error,
                              vc.percent});
    const datamunge_stats_GStudy c{const_cast<std::size_t*>(g.levels.data()), g.levels.size(), g.grand_mean,
                                   components.data(), components.size()};
    datamunge_stats_DStudy out{};
    base::check(datamunge_stats_d_study(&c, facet_sizes.data(), facet_sizes.size(), &out));
    DStudy d;
    d.facet_sizes = facet_sizes;
    d.universe_variance = out.universe_variance;
    d.relative_error = out.relative_error;
    d.absolute_error = out.absolute_error;
    d.generalizability = out.generalizability;
    d.dependability = out.dependability;
    d.relative_sem = out.relative_sem;
    d.absolute_sem = out.absolute_sem;
    return d;
}

} // namespace datamunge::stats
