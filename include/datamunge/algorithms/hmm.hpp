#include <datamunge/algorithms/viterbi.hpp>
#pragma once

/// \file hmm.hpp
/// \brief Discrete (finite-alphabet) hidden Markov model inference: the Viterbi,
///        forward-backward, and Baum-Welch algorithms.
///
/// A hidden Markov model (HMM) describes a doubly stochastic process. A hidden
/// state \f$q_t\f$ evolves as a first-order Markov chain over \f$N\f$ states with
/// initial distribution \f$\pi_i = P(q_1 = i)\f$ and transition matrix
/// \f$A_{ij} = P(q_{t+1}=j \mid q_t=i)\f$. Each state emits one of \f$M\f$ discrete
/// observation symbols according to \f$B_{ik} = P(o_t = k \mid q_t = i)\f$. Only the
/// emitted symbols \f$O = o_1\dots o_T\f$ are observed; the state path is hidden.
///
/// The three classical problems (Rabiner 1989) and their solutions here are:
///   1. Decoding: given \f$\lambda=(\pi,A,B)\f$ and \f$O\f$, find the single most
///      likely hidden path \f$\arg\max_Q P(Q\mid O,\lambda)\f$ -- Viterbi.
///   2. Evaluation / smoothing: compute \f$P(O\mid\lambda)\f$ and the per-time state
///      posteriors \f$\gamma_t(i)=P(q_t=i\mid O,\lambda)\f$ -- forward-backward.
///   3. Learning: given only observation sequences, re-estimate \f$\lambda\f$ to
///      locally maximize their likelihood -- Baum-Welch (an EM algorithm).
///
/// Numerical strategy. Viterbi works in log space so a product of \f$T\f$ small
/// probabilities never underflows. The forward-backward pass uses Rabiner's
/// per-time-step *scaling*: each column of the forward variable is normalized to
/// sum to one and the reciprocals are accumulated, giving \f$\log P(O\mid\lambda)\f$
/// as \f$-\sum_t\log c_t\f$. Finite-precision limits still apply; see forward_backward().
/// Baum-Welch drives its E-step from the
/// same scaled recursions.

#include <cmath>
#include <cstddef>
#include <datamunge/algorithms/forward_backward.hpp>
#include <datamunge/algorithms/hmm.h>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

/// Result of Baum-Welch training.
struct BaumWelchResult {
  HiddenMarkovModel   model;                  ///< Re-estimated parameters.
  std::vector<double> log_likelihood_history; ///< Total log-likelihood after each iteration.
  std::size_t         iterations = 0;         ///< Number of EM iterations actually run.
};

namespace detail {

inline void check_observations(const HiddenMarkovModel& hmm, const std::vector<std::size_t>& obs) {
  const std::size_t m = hmm.num_symbols();
  for (const std::size_t o : obs)
    if (o >= m)
      throw std::out_of_range("hmm: observation symbol out of range");
}

} // namespace detail

/// \brief Baum-Welch (EM) parameter re-estimation from one or more observation sequences.
///
/// Starting from an initial guess \f$\lambda^{(0)}\f$, each iteration runs the scaled forward-backward
/// pass on every sequence (E-step) to form the responsibilities \f$\gamma_t(i)\f$ and pair-posteriors
/// \f$\xi_t(i,j)=P(q_t=i,q_{t+1}=j\mid O,\lambda)\f$, then re-estimates (M-step)
/// \f[
///   \pi_i = \overline{\gamma_1(i)},\quad
///   A_{ij} = \frac{\sum_t \xi_t(i,j)}{\sum_t \gamma_t(i)},\quad
///   B_{ik} = \frac{\sum_{t: o_t=k}\gamma_t(i)}{\sum_t \gamma_t(i)},
/// \f]
/// summed over all sequences. The total log-likelihood \f$\sum_s\log P(O^{(s)}\mid\lambda)\f$ is
/// non-decreasing and the loop stops when its increase drops below \p tol or \p max_iterations is hit.
/// Baum-Welch converges to a *local* optimum; the result depends on the initial model.
///
/// \param sequences       Training observation sequences (symbols in \f$\{0,\dots,M-1\}\f$).
/// \param initial_model   Starting parameters; also fixes \f$N\f$ and \f$M\f$.
/// \param max_iterations  Iteration cap.
/// \param tolerance       Stop when the log-likelihood gain is below this.
inline BaumWelchResult baum_welch(
    const std::vector<std::vector<std::size_t>>& sequences,
    HiddenMarkovModel                            initial_model,
    std::size_t                                  max_iterations = 100,
    double                                       tolerance      = 1e-6) {
  BaumWelchResult out;
  out.model = std::move(initial_model);
  auto& h   = out.model;
  std::vector<double*>     transition, emission;
  std::vector<std::size_t> transition_widths, emission_widths;
  for (auto& row : h.transition) {
    transition.push_back(row.data());
    transition_widths.push_back(row.size());
  }
  for (auto& row : h.emission) {
    emission.push_back(row.data());
    emission_widths.push_back(row.size());
  }
  datamunge_algorithms_BaumWelchModel model{h.initial.data(),    h.initial.size(),         transition.data(),
                                            transition_widths.data(), transition.size(), emission.data(),
                                            emission_widths.data(),   emission.size()};
  std::vector<const std::size_t*> seq;
  std::vector<std::size_t>        len;
  seq.reserve(sequences.size());
  len.reserve(sequences.size());
  for (const auto& obs : sequences) {
    seq.push_back(obs.data());
    len.push_back(obs.size());
  }
  datamunge_algorithms_BaumWelchRun c{};
  base::check(datamunge_algorithms_baum_welch(seq.data(), len.data(), seq.size(), &model, max_iterations, tolerance, &c));
  base::Handle<datamunge_algorithms_BaumWelchRun, datamunge_algorithms_BaumWelchRun_free> owned(&c);
  out.log_likelihood_history.assign(c.log_likelihood_history, c.log_likelihood_history + c.history_count);
  out.iterations = c.iterations;
  return out;
}

} // namespace datamunge::algorithms
