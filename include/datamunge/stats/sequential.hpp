#pragma once

/// @file sequential.hpp
/// @brief Sequential simple-hypothesis testing and time-uniform inference for a bounded mean.

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/sequential.h>

#include <cstddef>
#include <optional>

namespace datamunge::stats {

/// @brief Decision reached by a sequential probability ratio test.
/// @par Example
/// @code
/// const auto decision = dm::stats::SequentialDecision::Continue;
/// std::print("{}\n", decision == dm::stats::SequentialDecision::Continue); // true
/// @endcode
/// @see SequentialProbabilityRatioTest
enum class SequentialDecision {
  Continue,          ///< The likelihood ratio is between the boundaries.
  AcceptNull,        ///< The lower likelihood boundary has been reached.
  AcceptAlternative, ///< The upper likelihood boundary has been reached.
};

/// @brief Wald's sequential probability ratio test for two simple hypotheses.
///
/// Accepts log-likelihood increments in favor of the alternative. For error
/// targets alpha and beta, the log boundaries are log(beta/(1-alpha)) and
/// log((1-beta)/alpha). These calibrate nominal errors approximately in the
/// presence of stopping overshoot. The first decision to stop is absorbing.
/// @par Example
/// @code
/// dm::stats::SequentialProbabilityRatioTest test(.05, .2);
/// const auto decision = test.observe(4);
/// std::print("{}\n", decision == dm::stats::SequentialDecision::AcceptAlternative); // true
/// @endcode
/// @par References
/// - Wald (1945), Sequential Tests of Statistical Hypotheses, doi:10.1214/aoms/1177731118.
/// @see BoundedMeanConfidenceSequence
class SequentialProbabilityRatioTest {
public:
  /// @brief Sets Wald's decision boundaries and a zero starting log likelihood ratio.
  /// @param alpha Nominal type-I error, positive and less than 1.
  /// @param beta Nominal type-II error, positive and less than 1, with alpha + beta < 1.
  /// @throws std::invalid_argument Invalid error targets.
  /// @par Example
  /// @code
  /// const dm::stats::SequentialProbabilityRatioTest test(.05, .2);
  /// std::print("{:.3f}\n", test.upper_boundary()); // 2.773
  /// @endcode
  SequentialProbabilityRatioTest(double alpha, double beta) {
    base::check(datamunge_stats_SequentialProbabilityRatioTest_init(&state_, alpha, beta));
  }

  /// @brief Adds one log likelihood increment while the test is open.
  /// @param log_likelihood_ratio Log of alternative likelihood divided by null likelihood.
  /// Infinite contributions are allowed when one likelihood is zero.
  /// @return The current decision. Valid increments after stopping leave it unchanged.
  /// @throws std::invalid_argument NaN increment.
  /// @par Example
  /// @code
  /// dm::stats::SequentialProbabilityRatioTest test(.05, .2);
  /// const auto decision = test.observe(-2);
  /// std::print("{}\n", decision == dm::stats::SequentialDecision::AcceptNull); // true
  /// @endcode
  SequentialDecision observe(double log_likelihood_ratio) {
    datamunge_stats_SequentialDecision out{};
    base::check(datamunge_stats_SequentialProbabilityRatioTest_observe(&state_, log_likelihood_ratio, &out));
    return static_cast<SequentialDecision>(out);
  }

  /// @brief Reads the cumulative log likelihood ratio through the current observation.
  /// @return Current log likelihood ratio, frozen at stopping.
  [[nodiscard]] double log_likelihood_ratio() const noexcept {
    return static_cast<double>(state_.log_likelihood_ratio);
  }

  /// @brief Reads the lower stopping boundary.
  /// @return Log likelihood threshold for accepting the null.
  [[nodiscard]] double lower_boundary() const noexcept { return state_.lower_boundary; }

  /// @brief Reads the upper stopping boundary.
  /// @return Log likelihood threshold for accepting the alternative.
  [[nodiscard]] double upper_boundary() const noexcept { return state_.upper_boundary; }

  /// @brief Reads whether the test has stopped and which boundary was reached.
  /// @return Current sequential decision.
  [[nodiscard]] SequentialDecision decision() const noexcept {
    return static_cast<SequentialDecision>(state_.decision);
  }

private:
  datamunge_stats_SequentialProbabilityRatioTest state_{}; ///< Boundaries, widened evidence and decision.
};

/// @brief Current window of a time-uniform confidence sequence for a mean.
/// @par Example
/// @code
/// dm::stats::BoundedMeanConfidenceSequence sequence(0, 1);
/// std::print("{}\n", sequence.current().size); // 0
/// @endcode
/// @see BoundedMeanConfidenceSequence
struct BoundedMeanInterval {
  std::size_t size;               ///< Number of observations incorporated.
  std::optional<double> estimate; ///< Current sample mean, absent before the first observation.
  double lower;                   ///< Lower time-uniform confidence bound.
  double upper;                   ///< Upper time-uniform confidence bound.
};

/// @brief Time-uniform confidence sequence for a constant conditional mean of bounded data.
///
/// Applies a two-sided normal mixture to Hoeffding's sub-Gaussian process.
/// For observations in the declared range with a common conditional mean
/// given the past, the probability that any reported interval misses that
/// mean is at most 1 minus the confidence level. State uses O(1) storage.
/// @par Example
/// @code
/// dm::stats::BoundedMeanConfidenceSequence sequence(0, 1);
/// std::print("{:.1f}\n", *sequence.observe(.5).estimate); // 0.5
/// @endcode
/// @par References
/// - Howard et al. (2021), Time-uniform, nonparametric, nonasymptotic confidence
///   sequences, doi:10.1214/20-AOS1991.
/// @see SequentialProbabilityRatioTest
class BoundedMeanConfidenceSequence {
public:
  /// @brief Initializes the sequence with the full permitted range.
  /// @param lower Known finite lower bound on each observation.
  /// @param upper Known finite upper bound on each observation, greater than lower.
  /// @param confidence_level Simultaneous coverage in (0,1), default .95.
  /// @param mixture_precision Positive finite precision of the normal mixture on the
  /// unit-range scale, default 1.
  /// @throws std::invalid_argument Invalid bounds, confidence or precision.
  /// @par Example
  /// @code
  /// const dm::stats::BoundedMeanConfidenceSequence sequence(2, 3);
  /// std::print("{:.0f}\n", sequence.current().lower); // 2
  /// @endcode
  BoundedMeanConfidenceSequence(double lower, double upper, double confidence_level = .95,
                                double mixture_precision = 1) {
    base::check(datamunge_stats_BoundedMeanConfidenceSequence_init(&state_, lower, upper, confidence_level,
                                                                   mixture_precision));
  }

  /// @brief Incorporates one observation and returns the updated interval.
  /// @param value Finite observation in the declared closed range.
  /// @return Updated owned interval.
  /// @throws std::invalid_argument Observation outside the declared range or nonfinite.
  /// @throws std::overflow_error Count exceeds the representable range.
  /// @par Example
  /// @code
  /// dm::stats::BoundedMeanConfidenceSequence sequence(0, 1);
  /// std::print("{}\n", sequence.observe(1).size); // 1
  /// @endcode
  BoundedMeanInterval observe(double value) {
    datamunge_stats_BoundedMeanInterval out{};
    base::check(datamunge_stats_BoundedMeanConfidenceSequence_observe(&state_, value, &out));
    return convert(out);
  }

  /// @brief Reads the interval after all observations received so far.
  /// @return Current interval, or the full range and an absent estimate at time zero.
  [[nodiscard]] BoundedMeanInterval current() const noexcept {
    return convert(datamunge_stats_BoundedMeanConfidenceSequence_current(&state_));
  }

private:
  /// @brief Converts the C interval.
  static BoundedMeanInterval convert(const datamunge_stats_BoundedMeanInterval& c) noexcept {
    return {c.size, c.has_estimate ? std::optional<double>(c.estimate) : std::nullopt, c.lower, c.upper};
  }

  datamunge_stats_BoundedMeanConfidenceSequence state_{}; ///< Bounds, precision, penalty, count and mean.
};

} // namespace datamunge::stats
