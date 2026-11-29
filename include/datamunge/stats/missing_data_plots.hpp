#pragma once
/// @file missing_data_plots.hpp
/// @brief Missing-data figures: the missingness pattern matrix with pattern counts, and observed
/// against imputed distributions across imputations.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/missing_data.hpp>
#include <datamunge/stats/multiple_imputation.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Missingness pattern matrix: one row per distinct pattern (most frequent at the top),
/// one column per variable ordered by its number of missing values, with observed cells blue and
/// missing cells red.
///
/// Row labels give the number of rows with each pattern and the number of variables it misses;
/// column labels give each variable's missing count. This is the display of `mice::md.pattern`.
/// @param data Data with NaN for missing values.
/// @param names Column names (empty: "V1", …).
/// @return The plot.
/// @throws std::invalid_argument For an empty matrix or a name count that does not match.
/// @par Example
/// @code
/// const double na = std::numeric_limits<double>::quiet_NaN();
/// const auto p = dm::stats::plot_missing_pattern(dm::linalg::DenseMatrix<double>(3, 2, {1, 2, na, 3, 4, 5}));
/// std::println("{}", p.subtitle_text()); // 2 patterns; 2 of 3 rows complete; 16.7% of cells missing
/// @endcode
/// @par References
/// - S. van Buuren (2018). *Flexible Imputation of Missing Data*, 2nd ed. Chapman & Hall/CRC,
///   section 4.1 (`mice::md.pattern`).
/// @see missing_patterns(), mice_impute()
[[nodiscard]] graphics::RPlot plot_missing_pattern(const linalg::DenseMatrix<double>& data,
                                                   const std::vector<std::string>& names = {});

/// @brief Observed against imputed distributions of one incomplete column: the kernel density of
/// the observed values (blue, thick) and of the imputed values in each completed dataset (red,
/// thin), with the values themselves as a strip below.
///
/// Under MCAR the curves should agree; under MAR they may legitimately differ, but imputed values
/// outside the plausible range (negative counts, impossible tails) indicate a poor imputation
/// model. Gaussian kernels use Silverman's rule of thumb for each curve.
/// @param data The incomplete data passed to mice_impute().
/// @param result Output of mice_impute().
/// @param column Column to display.
/// @param name Variable name for the axis.
/// @return The plot.
/// @throws std::invalid_argument For a column out of range, a column without missing or without
///         observed values, or completed datasets of the wrong shape.
/// @par Example
/// @code
/// const double na = std::numeric_limits<double>::quiet_NaN();
/// dm::linalg::DenseMatrix<double> d(8, 2, {1, 2, 2, na, 3, 5, 4, 7, 5, na, 6, 11, 7, 13, 8, 16});
/// dm::random::SplitMix64 rng(1);
/// const auto r = dm::stats::mice_impute(d, rng, {.imputations = 3, .iterations = 2});
/// std::println("{}", dm::stats::plot_imputed_distributions(d, r, 1, "y").title_text()); // Observed and imputed y
/// @endcode
/// @par References
/// - S. van Buuren (2018), section 6.6 (`mice::densityplot`).
/// - A. Abayomi, A. Gelman and M. Levy (2008). "Diagnostics for multivariate imputations".
///   *JRSS C* 57(3), 273-291. doi:10.1111/j.1467-9876.2007.00613.x
/// @see mice_impute()
[[nodiscard]] graphics::RPlot plot_imputed_distributions(const linalg::DenseMatrix<double>& data, const MiceResult& result,
                                                         std::size_t column, const std::string& name = "");

} // namespace datamunge::stats
