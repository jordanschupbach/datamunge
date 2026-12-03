/// @file lm_specification.cpp
/// @brief Auxiliary-regression diagnostics for fitted linear models (C++ wrappers over
///        datamunge/stats/lm_specification.h).

#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/lm_specification.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/random/random.hpp>

#include <string>

namespace datamunge::stats {

/// @brief Model views and result conversion.
namespace {

/// @brief Owns a C test result until it is converted.
struct ResultOwner {
    datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init(); ///< The result.
    ~ResultOwner() { datamunge_stats_HypothesisTestResult_clear(&r); }
};

/// @brief Copies a C test result.
/// @param r The C result.
/// @return The C++ result.
HypothesisTestResult result_of(const datamunge_stats_HypothesisTestResult& r) {
    HypothesisTestResult out;
    out.statistic   = r.statistic;
    out.parameter1  = r.parameter1;
    out.parameter2  = r.parameter2;
    out.p_value     = r.p_value;
    out.estimate1   = r.estimate1;
    out.alternative = static_cast<Alternative>(r.alternative);
    out.method      = r.method ? r.method : "";
    return out;
}

} // namespace

/// @brief Borrowed C view of a model's fitted quantities.
/// @param design Weighted dense design (used when @p sparse is empty).
/// @param sparse Sparse design or empty.
/// @param n Fitted rows.
/// @param p Coefficients.
/// @param residuals Residuals.
/// @param weights Weights (empty for OLS).
/// @param response Weighted response.
/// @param fitted Fitted values.
/// @return The view.
static datamunge_stats_LmSpecificationModel specification_model(
    const linalg::DenseMatrix<double>& design, const std::optional<linalg::SparseCSR<double>>& sparse, std::size_t n,
    std::size_t p, const std::vector<double>& residuals, const std::vector<double>& weights,
    const std::vector<double>& response, const std::vector<double>& fitted) {
    datamunge_stats_LmSpecificationModel m{};
    m.design.rows = n;
    m.design.cols = p;
    if (sparse) {
        m.design.row_ptr = sparse->row_ptr.data();
        m.design.col_idx = sparse->col_idx.data();
        m.design.values  = sparse->values.data();
    } else {
        m.design.dense = design.data().data();
    }
    m.residuals = residuals.data();
    m.weights   = weights.empty() ? nullptr : weights.data();
    m.response  = response.data();
    m.fitted    = fitted.data();
    return m;
}

/// @brief The C view of this model.
#define DATAMUNGE_LM_SPEC_MODEL()                                                                                 \
    specification_model(design_matrix_, sparse_design_matrix_, observations(), rank(), residuals_, weights_, \
                        response_, fitted_)

std::vector<long double> LM::scaled_working_residuals() const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    std::vector<long double> values(observations());
    base::check(datamunge_stats_lm_scaled_working_residuals(&model, values.data()));
    return values;
}

linalg::DenseMatrix<long double> LM::augmented_working_design(std::size_t additional_columns) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    /// @brief Owns the C matrix.
    struct Owner {
        long double* d = nullptr; ///< Row-major values.
        ~Owner() { datamunge_free(d); }
    } owner;
    base::check(datamunge_stats_lm_augmented_working_design(&model, additional_columns, &owner.d));
    const auto cols = rank() + additional_columns;
    linalg::DenseMatrix<long double> design(observations(), cols);
    for (std::size_t i = 0; i < observations(); ++i)
        for (std::size_t j = 0; j < cols; ++j) design(i, j) = owner.d[i * cols + j];
    return design;
}

HypothesisTestResult LM::breusch_pagan(const linalg::DenseMatrix<double>& variance_predictors, bool studentized) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    ResultOwner owner;
    base::check(datamunge_stats_lm_breusch_pagan(&model, variance_predictors.data().data(), variance_predictors.rows(),
                                                 variance_predictors.cols(), studentized ? 1 : 0, &owner.r));
    return result_of(owner.r);
}

HypothesisTestResult LM::white_heteroscedasticity(const linalg::DenseMatrix<double>& variance_predictors) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    ResultOwner owner;
    base::check(datamunge_stats_lm_white_heteroscedasticity(&model, variance_predictors.data().data(),
                                                            variance_predictors.rows(), variance_predictors.cols(),
                                                            &owner.r));
    return result_of(owner.r);
}

HypothesisTestResult LM::ramsey_reset(const std::vector<unsigned>& powers) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    ResultOwner owner;
    base::check(datamunge_stats_lm_ramsey_reset(&model, powers.data(), powers.size(), &owner.r));
    return result_of(owner.r);
}

HypothesisTestResult LM::durbin_watson(random::RandomGenerator& rng, std::size_t simulations,
                                     Alternative alternative) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    ResultOwner owner;
    datamunge_status status = DATAMUNGE_OK;
    {
        random::RandomSource source(rng);
        status = datamunge_stats_lm_durbin_watson(&model, source.get(), simulations,
                                                  static_cast<datamunge_stats_Alternative>(alternative), &owner.r);
    }
    base::check(status);
    return result_of(owner.r);
}

HypothesisTestResult LM::breusch_godfrey(std::size_t lags, bool use_f) const {
    const auto model = DATAMUNGE_LM_SPEC_MODEL();
    ResultOwner owner;
    base::check(datamunge_stats_lm_breusch_godfrey(&model, lags, use_f ? 1 : 0, &owner.r));
    return result_of(owner.r);
}

#undef DATAMUNGE_LM_SPEC_MODEL

} // namespace datamunge::stats
