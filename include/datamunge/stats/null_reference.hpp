#pragma once
/// @file null_reference.hpp
/// @brief Null reference distributions of common test statistics, with tail probabilities and
/// critical values, including the exact signed-rank and rank-sum distributions.

#include <datamunge/stats/hypothesis_test_result.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief The null distribution of a test statistic: a standard normal, Student t, chi-square or
/// F law, or a discrete distribution given by its support and probabilities.
///
/// Normal, t and the rank distributions are symmetric, and two-sided tests use both tails. Chi-
/// square and F statistics measure departure in one direction (larger is more extreme), so
/// for them a two-sided alternative is read as the upper tail, as in ANOVA and goodness-of-fit
/// tests.
/// @par Example
/// @code
/// const auto v = dm::stats::NullReference::signed_rank(3);
/// std::println("{} {:.3f}", v.support.size(), v.mass[3]); // 7 0.250
/// @endcode
/// @par References
/// - E. L. Lehmann (2006). *Nonparametrics: Statistical Methods Based on Ranks*, revised ed.
///   Springer, chapters 1-3.
/// @see reference_p_value(), reference_critical_values(), test_reference_plot()
struct NullReference {
    /// @brief Family of the reference.
    enum class Family {
        normal,      ///< Standard normal (z statistics).
        student_t,   ///< Student t with df1 degrees of freedom.
        chi_squared, ///< Chi-square with df1 degrees of freedom.
        f,           ///< F with df1 and df2 degrees of freedom.
        discrete,    ///< Probabilities `mass` on increasing values `support`.
    };
    Family family{Family::normal}; ///< Family.
    double df1{};                  ///< First degrees of freedom (t, chi-square, F).
    double df2{};                  ///< Second degrees of freedom (F).
    std::vector<double> support;   ///< Increasing support points (discrete only).
    std::vector<double> mass;      ///< Probability of each support point (discrete only).
    bool symmetric{true};          ///< Whether two-sided tests use both tails.

    /// @brief Standard normal reference.
    /// @return The reference.
    /// @par Example
    /// @code
    /// std::println("{}", dm::stats::NullReference::standard_normal().symmetric); // true
    /// @endcode
    static NullReference standard_normal();
    /// @brief Student t reference.
    /// @param df Positive degrees of freedom.
    /// @return The reference.
    /// @throws std::invalid_argument For nonpositive df.
    /// @par Example
    /// @code
    /// std::println("{}", dm::stats::NullReference::t(3).df1); // 3
    /// @endcode
    static NullReference t(double df);
    /// @brief Chi-square reference (upper-tail).
    /// @param df Positive degrees of freedom.
    /// @return The reference.
    /// @throws std::invalid_argument For nonpositive df.
    /// @par Example
    /// @code
    /// std::println("{}", dm::stats::NullReference::chi_squared(2).symmetric); // false
    /// @endcode
    static NullReference chi_squared(double df);
    /// @brief F reference (upper-tail).
    /// @param df1 Positive numerator degrees of freedom.
    /// @param df2 Positive denominator degrees of freedom.
    /// @return The reference.
    /// @throws std::invalid_argument For nonpositive df.
    /// @par Example
    /// @code
    /// std::println("{}", dm::stats::NullReference::f(2, 6).df2); // 6
    /// @endcode
    static NullReference f(double df1, double df2);
    /// @brief Exact null distribution of the Wilcoxon signed-rank statistic V (sum of the ranks
    /// of positive differences) for n untied nonzero differences, on 0, ..., n(n+1)/2.
    /// @param n Number of differences (1 to 1000).
    /// @return The discrete reference.
    /// @throws std::invalid_argument For n outside 1 to 1000.
    /// @par Example
    /// @code
    /// std::println("{:.4f}", dm::stats::NullReference::signed_rank(4).mass[0]); // 0.0625
    /// @endcode
    static NullReference signed_rank(std::size_t n);
    /// @brief Exact null distribution of the Mann–Whitney statistic U = (rank sum of the first
    /// sample) − m(m+1)/2 for untied samples of sizes m and n, on 0, ..., mn.
    /// @param m First sample size.
    /// @param n Second sample size (m n at most 250000).
    /// @return The discrete reference.
    /// @throws std::invalid_argument For an empty sample or m n above 250000.
    /// @par Example
    /// @code
    /// std::println("{:.2f}", dm::stats::NullReference::rank_sum(3, 3).mass[0]); // 0.05
    /// @endcode
    static NullReference rank_sum(std::size_t m, std::size_t n);

    /// @brief Probability of a value at most x.
    /// @param x Value.
    /// @return P(T ≤ x).
    /// @par Example
    /// @code
    /// std::println("{:.2f}", dm::stats::NullReference::standard_normal().cdf(0)); // 0.50
    /// @endcode
    [[nodiscard]] double cdf(double x) const;
    /// @brief Probability of a value at least x.
    /// @param x Value.
    /// @return P(T ≥ x).
    /// @par Example
    /// @code
    /// std::println("{:.2f}", dm::stats::NullReference::standard_normal().upper_tail(0)); // 0.50
    /// @endcode
    [[nodiscard]] double upper_tail(double x) const;
    /// @brief Density (continuous) or probability mass (discrete; 0 off the support).
    /// @param x Value.
    /// @return The density or mass at x.
    /// @par Example
    /// @code
    /// std::println("{:.4f}", dm::stats::NullReference::standard_normal().density(0)); // 0.3989
    /// @endcode
    [[nodiscard]] double density(double x) const;
};

/// @brief P-value of an observed statistic against a null reference.
///
/// Less and Greater use the lower and upper tails. TwoSided doubles the smaller tail (capped at 1)
/// for symmetric references and uses the upper tail for chi-square and F.
/// @param reference The null reference.
/// @param statistic Observed statistic.
/// @param alternative Tail.
/// @return The p-value.
/// @throws std::invalid_argument For a nonfinite statistic.
/// @par Example
/// @code
/// const auto t = dm::stats::t_test_one_sample({1, 2, 3, 4});
/// std::println("{:.5f}", dm::stats::reference_p_value(dm::stats::NullReference::t(3), t.statistic)); // 0.03047
/// @endcode
/// @see NullReference, reference_critical_values()
[[nodiscard]] double reference_p_value(const NullReference& reference, double statistic,
                                       Alternative alternative = Alternative::TwoSided);

/// @brief Boundaries of the rejection region of a level-α test.
///
/// Returns (lower, upper) such that the test rejects when T ≤ lower or T ≥ upper; an unused side
/// is −∞ or +∞. Two-sided symmetric tests put α/2 in each tail. For discrete references the
/// boundaries are support points and the attained size is at most α.
/// @param reference The null reference.
/// @param alpha Level in (0, 1).
/// @param alternative Tail.
/// @return The lower and upper critical values.
/// @throws std::invalid_argument For α outside (0, 1).
/// @par Example
/// @code
/// const auto [lo, hi] = dm::stats::reference_critical_values(dm::stats::NullReference::standard_normal(), 0.05);
/// std::println("{:.3f} {:.3f}", lo, hi); // -1.960 1.960
/// @endcode
/// @see reference_p_value(), test_reference_plot()
[[nodiscard]] std::pair<double, double> reference_critical_values(const NullReference& reference, double alpha,
                                                                  Alternative alternative = Alternative::TwoSided);

} // namespace datamunge::stats
