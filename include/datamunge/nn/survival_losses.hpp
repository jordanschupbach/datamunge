#pragma once

/// @file survival_losses.hpp
/// @brief Differentiable objectives for right-censored survival models.

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Mean negative Cox partial log likelihood with Breslow ties.
///
/// Uses the inclusive risk set at each event time. Normalizes by the
/// number of events, returning zero when all observations are censored.
/// The explicit risk-set matrix costs O(N²) space and time.
/// @param risk Predicted log risk, shape [N], N>0.
/// @param time Finite observed event or censoring times, shape [N].
/// @param event Binary event indicators, shape [N].
/// @return Differentiable scalar loss.
/// @throws std::invalid_argument Invalid tensor geometry.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto loss = n::cox_partial_nll(n::zeros({2}), n::tensor({1.,2.}), n::tensor({1.,0.}));
/// // log(2)
/// @endcode
/// @par References
/// - Cox (1972), Regression Models and Life-Tables. doi:10.1111/j.2517-6161.1972.tb00899.x
Tensor cox_partial_nll(const Tensor& risk, const Tensor& time, const Tensor& event);

/// @brief Likelihood and ranking contributions to a discrete competing-risk loss.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto result =
/// n::deep_hit_loss(n::full({2,2},.5),n::tensor({1.,2.}),n::tensor({1,0},{2},n::DType::Int64),1,1);
/// auto total = result.nll + .2 * result.ranking;
/// @endcode
/// @see deep_hit_loss()
struct DeepHitLoss {
  Tensor nll;     ///< Mean negative log probability of the observed event or censoring set.
  Tensor ranking; ///< Mean exponential ranking penalty over comparable pairs.
};

/// @brief Compute DeepHit likelihood and cause-specific ranking loss.
///
/// Each event uses its cause and discretized observed time. A censored row
/// uses probability strictly after its bin, including the beyond-horizon bin.
/// Ranking evaluates a subject's event cause and bin against every subject
/// with strictly later observation time. Empty comparable sets contribute zero.
/// @param mass Normalized joint probabilities [N,causes*bins+1], cause-major, tail last.
/// @param time Nonnegative finite observation times [N], floored to unit bins and clipped at
/// bins-1.
/// @param cause Integer labels [N], zero for censoring and 1..causes for events.
/// @param causes Positive count of competing event causes.
/// @param bins Positive count of event bins per cause.
/// @return Live loss components, with ranking temperature 0.25.
/// @throws std::invalid_argument Invalid geometry or labels.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto result = n::deep_hit_loss(n::full({1,2},.5), n::zeros({1}),
/// n::tensor({0},{1},n::DType::Int64),1,1);
/// // Negative log likelihood is log(2), ranking is zero.
/// @endcode
/// @par References
/// - Lee et al. (2018), DeepHit: A Deep Learning Approach to Survival Analysis
///   With Competing Risks. https://doi.org/10.1609/aaai.v32i1.11842
/// @see DeepHitLoss, cox_partial_nll()
DeepHitLoss
deep_hit_loss(const Tensor& mass, const Tensor& time, const Tensor& cause, int causes, int bins);
} // namespace datamunge::nn
