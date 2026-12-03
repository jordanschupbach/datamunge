/// @file hausman_test.cpp
/// @brief C++ wrapper over the C Hausman test (datamunge/stats/hausman_test.h).

#include <datamunge/stats/hausman_test.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/hausman_test.h>

namespace datamunge::stats {
namespace {
/// @brief Borrowed C view of one model (term views owned here).
struct EstimatesView {
    std::vector<datamunge_text>      terms; ///< Term views.
    datamunge_stats_HausmanEstimates view{}; ///< The C view.
    /// @brief Views @p fit.
    explicit EstimatesView(const HausmanEstimates& fit) {
        terms.reserve(fit.terms.size());
        for (const auto& t : fit.terms) terms.push_back(base::text(t));
        view = {terms.data(), terms.size(), fit.coefficients.data(), fit.coefficients.size(),
                {fit.covariance.data().data(), fit.covariance.rows(), fit.covariance.cols(),
                 static_cast<std::ptrdiff_t>(fit.covariance.cols()), 1}};
    }
};
} // namespace

HausmanTestResult hausman_test(const HausmanEstimates& fixed_effects,
    const HausmanEstimates& random_effects, double relative_tolerance) {
    const EstimatesView fe(fixed_effects), re(random_effects);
    struct Guard {
        datamunge_stats_HausmanTestResult r{};
        ~Guard() { datamunge_stats_HausmanTestResult_free(&r); }
    } g;
    base::check(datamunge_stats_hausman_test(&fe.view, &re.view, relative_tolerance, &g.r));
    const std::size_t n = g.r.count;
    HausmanTestResult result{};
    result.statistic = g.r.statistic;
    result.df = g.r.df;
    result.p_value = g.r.p_value;
    for (std::size_t i = 0; i < n; ++i) result.terms.push_back(fixed_effects.terms[g.r.fixed_index[i]]);
    result.difference.assign(g.r.difference, g.r.difference + n);
    result.covariance_difference = linalg::DenseMatrix<double>(n, n);
    std::copy(g.r.covariance_difference, g.r.covariance_difference + n * n, result.covariance_difference.data().begin());
    result.untested_difference.assign(g.r.untested_difference, g.r.untested_difference + n);
    return result;
}

} // namespace datamunge::stats
