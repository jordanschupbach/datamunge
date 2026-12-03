/// @file repeated_measures_anova.cpp
/// @brief C++ wrappers over the C repeated-measures F tests (datamunge/stats/repeated_measures_anova.h).

#include <datamunge/stats/repeated_measures_anova.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/repeated_measures_anova.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts one C F test.
RepeatedMeasuresFTest to_cpp(const datamunge_stats_RepeatedMeasuresFTest& t) {
    return {t.epsilon, t.df_numerator, t.df_denominator, t.p_value};
}

/// @brief Converts the C result.
RepeatedMeasuresANOVAResult to_cpp(const datamunge_stats_RepeatedMeasuresANOVAResult& r) {
    RepeatedMeasuresANOVAResult result{r.f_statistic, to_cpp(r.uncorrected), to_cpp(r.greenhouse_geisser), std::nullopt};
    if (r.has_huynh_feldt) result.huynh_feldt = to_cpp(r.huynh_feldt);
    return result;
}

} // namespace

RepeatedMeasuresANOVAResult repeated_measures_anova(const linalg::DenseMatrix<double>& response) {
    datamunge_stats_RepeatedMeasuresANOVAResult r{};
    base::check(datamunge_stats_repeated_measures_anova(view(response), &r));
    return to_cpp(r);
}

RepeatedMeasuresANOVAResult repeated_measures_anova(const linalg::DenseMatrix<double>& response,
    const linalg::DenseMatrix<double>& full_subject_design, const linalg::DenseMatrix<double>& reduced_subject_design,
    const linalg::DenseMatrix<double>& within_contrasts) {
    datamunge_stats_RepeatedMeasuresANOVAResult r{};
    base::check(datamunge_stats_repeated_measures_anova_designs(view(response), view(full_subject_design),
        view(reduced_subject_design), view(within_contrasts), &r));
    return to_cpp(r);
}

} // namespace datamunge::stats
