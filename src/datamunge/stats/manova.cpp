/// @file manova.cpp
/// @brief C++ wrappers over the C MANOVA (datamunge/stats/manova.h).

#include <datamunge/stats/manova.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/manova.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts one C criterion.
MANOVACriterion to_cpp(const datamunge_stats_MANOVACriterion& c) {
    MANOVACriterion result{c.statistic, std::nullopt};
    if (c.has_reference)
        result.reference = MANOVAFReference{c.reference.statistic, c.reference.df_numerator,
            c.reference.df_denominator, c.reference.p_value};
    return result;
}

/// @brief Runs a C MANOVA and converts (and releases) its result.
template <class F> MANOVAResult run(F&& call) {
    datamunge_stats_MANOVAResult r{};
    base::check(call(&r));
    const base::Handle<datamunge_stats_MANOVAResult, datamunge_stats_MANOVAResult_clear> guard(&r);
    const auto p = r.dimension;
    MANOVAResult result{};
    result.hypothesis = linalg::DenseMatrix<double>(p, p);
    result.error = linalg::DenseMatrix<double>(p, p);
    for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) {
            result.hypothesis(i, j) = r.hypothesis[i * p + j];
            result.error(i, j) = r.error[i * p + j];
        }
    result.roots.assign(r.roots, r.roots + r.roots_size);
    result.hypothesis_df = r.hypothesis_df;
    result.error_df = r.error_df;
    result.pillai = to_cpp(r.pillai);
    result.wilks = to_cpp(r.wilks);
    result.hotelling_lawley = to_cpp(r.hotelling_lawley);
    result.roy = to_cpp(r.roy);
    return result;
}

} // namespace

MANOVAResult manova(const linalg::DenseMatrix<double>& response, const linalg::DenseMatrix<double>& full_design,
    const linalg::DenseMatrix<double>& reduced_design) {
    return run([&](datamunge_stats_MANOVAResult* out) {
        return datamunge_stats_manova(view(response), view(full_design), view(reduced_design), out);
    });
}

MANOVAResult one_way_manova(const linalg::DenseMatrix<double>& response, const std::vector<std::int64_t>& group) {
    return run([&](datamunge_stats_MANOVAResult* out) {
        return datamunge_stats_one_way_manova(view(response), group.data(), group.size(), out);
    });
}

} // namespace datamunge::stats
