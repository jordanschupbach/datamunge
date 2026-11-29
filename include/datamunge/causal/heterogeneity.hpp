#pragma once
/// @file heterogeneity.hpp
/// @brief Heterogeneous treatment effects from doubly robust pseudo-outcomes: subgroup averages
/// and the best linear projection of the conditional average treatment effect.

#include <datamunge/causal/aipw.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Doubly robust pseudo-outcomes \f$\psi_i\f$ of a cross-fitted AIPW fit, whose mean is
/// the ATE and whose conditional mean given covariates is the CATE.
/// @param fit Output of cross_fitted_aipw().
/// @return ate + influence for each unit.
/// @par Example
/// @code
/// dm::causal::AipwResult r;
/// r.ate = 2;
/// r.influence = {0.5, -0.5};
/// std::println("{} {}", dm::causal::aipw_pseudo_outcomes(r)[0], dm::causal::aipw_pseudo_outcomes(r)[1]); // 2.5 1.5
/// @endcode
/// @see cross_fitted_aipw(), subgroup_effects(), best_linear_projection()
[[nodiscard]] std::vector<double> aipw_pseudo_outcomes(const AipwResult& fit);

/// @brief Average treatment effect within one subgroup.
struct SubgroupEffect {
    std::string group;       ///< Subgroup label.
    std::size_t size{};      ///< Units in the subgroup.
    double estimate{};       ///< Mean pseudo-outcome.
    double standard_error{}; ///< SD of the pseudo-outcomes over sqrt(size).
    double lower{};          ///< Lower normal confidence limit.
    double upper{};          ///< Upper normal confidence limit.
};

/// @brief Subgroup average treatment effects: the mean of the doubly robust pseudo-outcomes within
/// each subgroup, with normal intervals.
///
/// With cross-fitted nuisances, each subgroup mean is a doubly robust estimate of the subgroup ATE,
/// with the same first-order insensitivity to nuisance errors as the overall AIPW estimate.
/// Subgroups are returned in order of first appearance.
/// @param pseudo_outcome Pseudo-outcome of each unit (see aipw_pseudo_outcomes()).
/// @param group Subgroup label of each unit.
/// @param confidence Interval level in (0, 1).
/// @return One effect per subgroup.
/// @throws std::invalid_argument For mismatched lengths, a subgroup with fewer than two units, or
///         a level outside (0, 1).
/// @par Example
/// @code
/// const auto s = dm::causal::subgroup_effects({1, 3, 5, 7}, {"a", "a", "b", "b"});
/// std::println("{} {} {}", s[0].estimate, s[1].estimate, s[1].standard_error); // 2 6 1
/// @endcode
/// @see best_linear_projection(), plot_heterogeneous_effects()
[[nodiscard]] std::vector<SubgroupEffect> subgroup_effects(const std::vector<double>& pseudo_outcome,
                                                           const std::vector<std::string>& group,
                                                           double confidence = 0.95);

/// @brief Best linear projection of the CATE on covariates, with per-unit fitted effects.
struct LinearCate {
    std::vector<double> coefficients;    ///< Intercept followed by one slope per covariate.
    std::vector<double> standard_errors; ///< HC1 heteroskedasticity-robust standard errors.
    std::vector<double> cate;            ///< Fitted CATE \f$x_i^\top\hat\beta\f$ of each unit.
    std::vector<double> cate_lower;      ///< Lower pointwise confidence limit of each unit's CATE.
    std::vector<double> cate_upper;      ///< Upper pointwise confidence limit of each unit's CATE.
};

/// @brief Best linear projection of the conditional average treatment effect: least-squares
/// regression of doubly robust pseudo-outcomes on covariates.
///
/// The projection \f$\beta=\arg\min_b E[(\tau(X)-X^\top b)^2]\f$ is a well-defined summary of
/// heterogeneity even when the CATE is not linear, and regressing cross-fitted pseudo-outcomes on
/// X estimates it at the root-n rate with HC1 standard errors (Semenova and Chernozhukov 2021).
/// Per-unit intervals are pointwise, from the robust covariance.
/// @param pseudo_outcome Pseudo-outcome of each unit.
/// @param covariates n × p effect modifiers (an intercept is added).
/// @param confidence Interval level in (0, 1).
/// @return Coefficients, standard errors and fitted effects.
/// @throws std::invalid_argument For mismatched sizes, too few units, or a level outside (0, 1).
/// @throws std::runtime_error If the covariates are collinear.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 2, 3});
/// const auto b = dm::causal::best_linear_projection({1, 3, 5, 7}, x);
/// std::println("{:.1f} {:.1f}", b.coefficients[0], b.coefficients[1]); // 1.0 2.0
/// @endcode
/// @par References
/// - V. Semenova and V. Chernozhukov (2021). "Debiased machine learning of conditional average
///   treatment effects and other causal functions". *The Econometrics Journal* 24(2), 264-289.
///   doi:10.1093/ectj/utaa027
/// - E. H. Kennedy (2023). "Towards optimal doubly robust estimation of heterogeneous causal
///   effects". *Electronic Journal of Statistics* 17(2), 3008-3049. doi:10.1214/23-EJS2157
/// @see subgroup_effects(), plot_heterogeneous_effects()
[[nodiscard]] LinearCate best_linear_projection(const std::vector<double>& pseudo_outcome,
                                                const linalg::DenseMatrix<double>& covariates,
                                                double confidence = 0.95);

} // namespace datamunge::causal
