#pragma once
/// @file jackknife_analysis.hpp
/// @brief Native statistic bridges and actual leave-one-out jackknife graphics.
#include <cmath>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/jackknife.hpp>
#include <datamunge/vector.hpp>
#include <format>
#include <limits>
#include <stdexcept>
namespace datamunge::stats {
/// @brief Native univariate statistics used by the worked jackknife experiments.
/// Mean/median/sample SD delegate to canonical vector operations; population
/// variance is sample SD squared times (n-1)/n, with finite singleton variance zero.
/// @par Example
/// @code
/// std::print("{:.0f}\n",dm::stats::jackknife_statistic(dm::stats::JackknifeStatistic::Median)({1,2,8})); // 2
/// @endcode
/// @see jackknife_statistic()
enum class JackknifeStatistic {
  Mean,               ///< Canonical arithmetic mean.
  PopulationVariance, ///< Variance with denominator n, singleton finite value gives zero.
  SampleVariance,     ///< Canonical sample SD squared, denominator n-1.
  Median              ///< Canonical median, midpoint of two middle values for even count.
};
/// @brief Return an owned callback bridging a named statistic to native vector operations.
/// Closure captures only the native callback. Mean and variance borrow the vector
/// and take O(n) time and constant scratch space. Median takes O(n) average time
/// and O(n) temporary space. Native
/// empty/insufficient-size/nonfinite rules apply (typically NaN); the checked
/// jackknife separately requires finite input/callback returns. Variance squares
/// can overflow double; such nonfinite callback results are rejected by jackknife.
/// Population singleton returns zero only for a finite value. Thread safety follows
/// native operations; there is no shared state or mutation of caller values.
/// @param kind One valid named statistic, rejected otherwise before callback creation.
/// @return Owned stateless numeric callback, usable with jackknife or Bootstrap.
/// @throws std::invalid_argument On an unknown enum value.
/// @throws std::bad_alloc On callback/native-vector allocation failure.
/// @par Example
/// @code
/// const auto f=dm::stats::jackknife_statistic(dm::stats::JackknifeStatistic::PopulationVariance);
/// std::print("{:.6f}\n",f({1,2,3})); // 0.666667
/// @endcode
/// @see JackknifeStatistic, jackknife()
SampleStatistic jackknife_statistic(JackknifeStatistic kind);
/// @brief Draw one actual leave-one-out result and its algebraic pseudo-value.
/// Shows only the selected original observation, full estimate, actual deletion
/// statistic and pseudo-value. Validates visited finite fields and result counts,
/// not callback provenance. No fit replay, sample mutation or retained references.
/// Constant graphic primitive/label count; complete input count admission precedes
/// visited value reads. This cap is not a byte/RAM quota.
/// @param sample Borrowed complete original observations.
/// @param result Borrowed actual delete-one result.
/// @param deleted Deleted observation index, default 0.
/// @param max_elements Complete input display ceiling, default 10000; zero disables.
/// @return Owned fitted native concept Diagram.
/// @throws std::out_of_range On absent deleted index.
/// @throws std::invalid_argument On size mismatch or nonfinite displayed fields.
/// @throws std::length_error On enabled complete input ceiling.
/// @throws std::bad_alloc On graphics allocation failure.
/// @par Example
/// @code
/// const std::vector<double> x{1,2,4};
/// const auto r=dm::stats::jackknife(x,dm::stats::jackknife_statistic(dm::stats::JackknifeStatistic::Mean));
/// std::print("{}\n",dm::stats::jackknife_deletion_diagram(x,r,2).to_svg().empty()); // false
/// @endcode
/// @see jackknife()
graphics::Diagram jackknife_deletion_diagram(
    const std::vector<double>& sample,
    const JackknifeResult&     result,
    std::size_t                deleted      = 0,
    std::size_t                max_elements = 10000);
/// @brief Plot actual leave-one-out statistic against the deleted observation value.
/// Uses owned result values, with a horizontal full-estimate reference. Validates
/// complete counts and finite plotted values before graphics, but does not
/// rerun callbacks or certify edited-history provenance. No mutation, retained
/// input references or shared state. O(n) validation, owned points and storage.
/// @param sample Borrowed complete original observations.
/// @param result Borrowed same-input actual deletion result.
/// @param max_elements Complete display point cap, default 10000; zero disables.
/// @return Owned native scatter/reference plot, ready for labels/title/save_svg().
/// @throws std::invalid_argument On empty/count/nonfinite displayed values.
/// @throws std::length_error On enabled complete display quota.
/// @throws std::bad_alloc On graphics allocation failure.
/// @par Example
/// @code
/// const std::vector<double> x{1,2,4};
/// const auto r=dm::stats::jackknife(x,dm::stats::jackknife_statistic(dm::stats::JackknifeStatistic::Mean));
/// std::print("{}\n",dm::stats::jackknife_influence_plot(x,r).to_svg().empty()); // false
/// @endcode
/// @see jackknife_deletion_diagram()
graphics::RPlot jackknife_influence_plot(
    const std::vector<double>& sample,
    const JackknifeResult&     result,
    std::size_t                max_elements = 10000);
} // namespace datamunge::stats
