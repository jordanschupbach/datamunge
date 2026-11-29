#pragma once

/// @file changepoint.hpp
/// @brief Penalized multiple changepoint detection by PELT (pruned exact linear time).

#include <cstddef>
#include <optional>
#include <vector>

namespace datamunge::stats {

/// @brief Segment cost (twice the negative maximized log likelihood), as R's `changepoint` package.
/// @par Example
/// @code
/// const auto c = dm::stats::ChangeCost::normal_mean;
/// std::println("{}", c == dm::stats::ChangeCost::poisson); // false
/// @endcode
enum class ChangeCost {
    normal_mean,          ///< Change in mean, known noise variance: \f$\sum(x-\bar x)^2/\sigma^2\f$ (`cpt.mean`).
    normal_variance,      ///< Change in variance about a fixed mean: \f$m(\ln2\pi+\ln\hat\sigma^2+1)\f$ (`cpt.var`).
    normal_mean_variance, ///< Change in both: as above with segment means (`cpt.meanvar`).
    poisson,              ///< Change in a Poisson rate, counts: \f$2S\ln(m/S)\f$ with segment sum S (`test.stat = "Poisson"`).
    exponential,          ///< Change in an exponential rate, positive data: \f$2m\ln(S/m)\f$ (`test.stat = "Exponential"`).
};

/// @brief Penalty per added changepoint. With \f$d\f$ parameters changing at each changepoint
/// (2 for normal_mean_variance, otherwise 1), these are `changepoint`'s `penalty` choices.
/// @par Example
/// @code
/// const auto p = dm::stats::ChangePenalty::mbic;
/// std::println("{}", p == dm::stats::ChangePenalty::bic); // false
/// @endcode
enum class ChangePenalty {
    mbic,         ///< Modified BIC (Zhang and Siegmund): \f$(d+2)\ln n\f$ plus \f$\ln m\f$ for each segment of length m.
    bic,          ///< \f$(d+1)\ln n\f$.
    aic,          ///< \f$2(d+1)\f$.
    hannan_quinn, ///< \f$2(d+1)\ln\ln n\f$.
    manual,       ///< `penalty_value`.
    none,         ///< Zero (every admissible split).
};

/// @brief Options for pelt_changepoints().
/// @par Example
/// @code
/// const dm::stats::PeltOptions options{.cost = dm::stats::ChangeCost::normal_mean_variance};
/// std::println("{}", options.min_segment_length); // 0
/// @endcode
struct PeltOptions {
    ChangeCost cost{ChangeCost::normal_mean};      ///< Segment model.
    ChangePenalty penalty{ChangePenalty::mbic};    ///< Penalty rule.
    double penalty_value{0};                       ///< Penalty for ChangePenalty::manual.
    std::size_t min_segment_length{0};             ///< Minimum segment length (0: 1 for normal_mean, otherwise 2).
    double noise_variance{1};                      ///< Known \f$\sigma^2\f$ for normal_mean (R assumes 1).
    std::optional<double> known_mean{};            ///< Fixed mean for normal_variance (default: the overall mean).
};

/// @brief Segmentation found by PELT.
/// @par Example
/// @code
/// const dm::stats::ChangepointResult r;
/// std::println("{}", r.changepoints.size()); // 0
/// @endcode
struct ChangepointResult {
    /// Zero-based index of the first observation of each new segment, increasing. Equal to R's
    /// `cpts()` (the one-based last index of each segment but the final one).
    std::vector<std::size_t> changepoints;
    std::vector<double> means;     ///< Mean of each segment.
    std::vector<double> variances; ///< Maximum-likelihood variance (divisor m) of each segment.
    double penalty{};              ///< Penalty per changepoint that was used.
    double cost{};                 ///< Minimized total: segment costs plus penalties (with R's \f$-\beta\f$ offset).
};

/// @brief Optimal penalized segmentation by PELT, as R's `changepoint::cpt.mean`, `cpt.var` and
/// `cpt.meanvar` with `method = "PELT"`.
///
/// Minimizes \f$\sum_{j}\big[C(x_{\tau_{j-1}+1:\tau_j})+\beta\big]\f$ over all segmentations with
/// segments of at least the minimum length, by optimal partitioning with Killick, Fearnhead and
/// Eckley's pruning: a candidate last changepoint \f$\tau\f$ is dropped once
/// \f$F(\tau)+C(x_{\tau+1:t})>F(t)\f$, which is exact for these costs. Expected cost is linear
/// in n when the number of changepoints grows with n. The normal mean cost assumes the noise
/// variance given in the options; scale the data (for example by a MAD estimate from first
/// differences) when it is unknown.
/// @param x Series (finite; nonnegative integers for poisson, positive for exponential).
/// @param options Cost, penalty, minimum segment length and known parameters.
/// @return Changepoints, per-segment means and variances, the penalty and the minimized cost.
/// @throws std::invalid_argument For empty or invalid data, a negative or nonfinite manual penalty,
/// a minimum segment length of 1 for a variance cost, or a nonpositive noise variance.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int t = 0; t < 300; ++t)
///     x.push_back((t < 100 ? 0.0 : t < 200 ? 3.0 : 1.0) + ((t * 37) % 11 - 5) / 5.0);
/// const auto r = dm::stats::pelt_changepoints(x);
/// std::println("{} {}", r.changepoints[0], r.changepoints[1]); // 100 200
/// @endcode
/// @par References
/// - R. Killick, P. Fearnhead and I. A. Eckley (2012). "Optimal detection of changepoints with a
///   linear computational cost." JASA 107(500), 1590-1598. doi:10.1080/01621459.2012.737745
/// - N. R. Zhang and D. O. Siegmund (2007). "A modified Bayes information criterion with
///   applications to the analysis of comparative genomic hybridization data." Biometrics 63(1),
///   22-32. doi:10.1111/j.1541-0420.2006.00662.x
[[nodiscard]] ChangepointResult pelt_changepoints(const std::vector<double>& x, const PeltOptions& options = {});

/// @brief One optimal segmentation on a penalty path.
/// @par Example
/// @code
/// const dm::stats::ChangepointPathStep s;
/// std::println("{}", s.changes); // 0
/// @endcode
struct ChangepointPathStep {
    double penalty_low{};   ///< Smallest penalty in the searched range for which this segmentation is optimal.
    double penalty_high{};  ///< Largest such penalty.
    std::size_t changes{};  ///< Number of changepoints m.
    double cost{};          ///< Unpenalized cost Q (sum of the segment costs).
    std::vector<std::size_t> changepoints; ///< The changepoints, as in ChangepointResult.
};

/// @brief Finds every optimal segmentation for penalties in a range, by CROPS.
///
/// For a penalty \f$\beta\f$ PELT minimizes \f$Q_m+m\beta\f$ over segmentations with m changes,
/// so the optimal m is a decreasing step function of \f$\beta\f$ and each segmentation is optimal on
/// an interval. CROPS (changepoints for a range of penalties) finds them all with few PELT runs:
/// given optimal segmentations at \f$\beta_0<\beta_1\f$ with \f$m_0>m_1+1\f$, it runs PELT at the
/// crossing \f$\beta=(Q_{m_1}-Q_{m_0})/(m_0-m_1)\f$; if that run gives \f$m_1\f$ changes, no other
/// segmentation is optimal in between, and otherwise it recurses on both halves. Plotting
/// \f$Q_m\f$ against m shows the "elbow" beyond which extra changes buy little.
/// @param x The series.
/// @param options Cost and minimum segment length; the penalty rule is ignored (manual penalties
///        are used).
/// @param min_penalty Smallest penalty (nonnegative).
/// @param max_penalty Largest penalty (above min_penalty).
/// @return The optimal segmentations, most changes (smallest penalties) first.
/// @throws std::invalid_argument For an invalid range, or as pelt_changepoints().
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 0; i < 300; ++i) x.push_back((i >= 100) + (i >= 200) * 2.0 + 0.3 * std::sin(1.7 * i));
/// const auto path = dm::stats::changepoint_penalty_path(x, {}, 1, 1000);
/// std::println("{} {} {:.1f}", path.size(), path[0].changes, path[0].penalty_high); // 3 2 50.0
/// @endcode
/// @par References
/// - K. Haynes, I. A. Eckley and P. Fearnhead (2017). "Computationally efficient changepoint
///   detection for a range of penalties". *Journal of Computational and Graphical Statistics*
///   26(1), 134-143. doi:10.1080/10618600.2015.1116445
/// @see pelt_changepoints()
[[nodiscard]] std::vector<ChangepointPathStep> changepoint_penalty_path(const std::vector<double>& x,
                                                                        const PeltOptions& options,
                                                                        double min_penalty, double max_penalty);

} // namespace datamunge::stats
