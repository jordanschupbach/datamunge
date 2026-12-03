/** @file gaussian_hmm.h
 *  @brief Gaussian-emission hidden Markov models (quantile start, Baum-Welch fitting, state
 *         posteriors, Viterbi decoding) and sampling from a discrete HMM.
 *
 *  Matrices are row-major: transition[i * K + j] = P(q_{t+1} = j | q_t = i) and posteriors
 *  [t * K + i] = P(q_t = i | x).
 *
 *  C++: datamunge/algorithms/gaussian_hmm.hpp wraps this API (gaussian_hmm_initial,
 *  baum_welch_gaussian, gaussian_hmm_posteriors, gaussian_hmm_viterbi, sample_hmm).
 *
 *  Reference: L. R. Rabiner (1989), A tutorial on hidden Markov models and selected applications
 *  in speech recognition, Proc. IEEE 77(2), 257-286.
 */
#ifndef DATAMUNGE_ALGORITHMS_GAUSSIAN_HMM_H
#define DATAMUNGE_ALGORITHMS_GAUSSIAN_HMM_H

#include <datamunge/algorithms/forward_backward.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Gaussian HMM parameters with K states.
 *
 *  As an input it is borrowed; models produced by this API own their arrays (one block) and
 *  are released with datamunge_algorithms_GaussianHmm_free(). */
typedef struct datamunge_algorithms_GaussianHmm {
  size_t states;      /**< K. */
  double* initial;    /**< pi (K). */
  double* transition; /**< A (K x K, row-major). */
  double* mean;       /**< mu (K). */
  double* sd;         /**< sigma (K). */
} datamunge_algorithms_GaussianHmm;

/** @brief Fitting options (C++ GaussianHmmOptions). */
typedef struct datamunge_algorithms_GaussianHmmOptions {
  size_t max_iterations; /**< Iteration cap (default 500). */
  double tolerance;      /**< Stop when the log-likelihood gain is below this (default 1e-8). */
  double min_sd;         /**< Floor on each standard deviation (default 1e-3). */
  bool independent;      /**< Force equal transition rows (i.i.d. mixture; default false). */
} datamunge_algorithms_GaussianHmmOptions;

/** @brief Fit result. Release with datamunge_algorithms_GaussianHmmFit_free(). */
typedef struct datamunge_algorithms_GaussianHmmFit {
  datamunge_algorithms_GaussianHmm model; /**< Fitted parameters (owned). */
  double* log_likelihood_history;          /**< Log-likelihood entering each iteration. */
  size_t history_count;                    /**< Entries (equals iterations). */
  double log_likelihood;                   /**< Log-likelihood of the final model. */
  size_t iterations;                       /**< EM iterations run. */
  size_t parameters;                       /**< Free parameters. */
} datamunge_algorithms_GaussianHmmFit;

/** @brief A sampled discrete-HMM path. Release with datamunge_algorithms_HmmSample_free(). */
typedef struct datamunge_algorithms_HmmSample {
  size_t* states;       /**< Hidden states (T). */
  size_t* observations; /**< Emitted symbols (T). */
  size_t size;          /**< T. */
} datamunge_algorithms_HmmSample;

/** @brief The C++ default options. @return {500, 1e-8, 1e-3, false}. */
DATAMUNGE_C_API datamunge_algorithms_GaussianHmmOptions datamunge_algorithms_GaussianHmmOptions_default(void);

/** @brief Releases a library-owned model and zeroes it (NULL is ignored). @param m The model. */
DATAMUNGE_C_API void datamunge_algorithms_GaussianHmm_free(datamunge_algorithms_GaussianHmm* m);

/** @brief Releases a fit and zeroes it (NULL is ignored). @param f The fit. */
DATAMUNGE_C_API void datamunge_algorithms_GaussianHmmFit_free(datamunge_algorithms_GaussianHmmFit* f);

/** @brief Releases a sample and zeroes it (NULL is ignored). @param s The sample. */
DATAMUNGE_C_API void datamunge_algorithms_HmmSample_free(datamunge_algorithms_HmmSample* s);

/** @brief Starting model: means at the (i + 1/2)/K quantiles, common sd, uniform pi, 0.8 diagonal.
 *  @param x Series.  @param n Its length.  @param K States.  @param out Receives an owned model.
 *  @return DATAMUNGE_INVALID_ARGUMENT "gaussian_hmm_initial: need data and K > 0"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_hmm_initial(const double* x, size_t n, size_t K,
                                                                           datamunge_algorithms_GaussianHmm* out);

/** @brief Baum-Welch fit of @p x from @p initial.
 *  @param x Series.  @param n Its length.  @param initial Starting model (borrowed).
 *  @param options Options (NULL = defaults).  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("GaussianHmm: inconsistent sizes" for K = 0,
 *          "baum_welch_gaussian: need at least two observations"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_baum_welch_gaussian(
    const double* x, size_t n, const datamunge_algorithms_GaussianHmm* initial,
    const datamunge_algorithms_GaussianHmmOptions* options, datamunge_algorithms_GaussianHmmFit* out);

/** @brief State posteriors of @p x.
 *  @param model Model.  @param x Series.  @param n Its length.
 *  @param out Caller buffer of n * K values.  @param log_likelihood Receives log p(x) when non-NULL.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("GaussianHmm: inconsistent sizes",
 *          "gaussian_hmm_posteriors: empty series"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_hmm_posteriors(
    const datamunge_algorithms_GaussianHmm* model, const double* x, size_t n, double* out, double* log_likelihood);

/** @brief Most likely state path (Viterbi in log space; ties keep the first state).
 *  @param model Model.  @param x Series.  @param n Its length.  @param out Caller buffer of n states.
 *  @return DATAMUNGE_INVALID_ARGUMENT "GaussianHmm: inconsistent sizes"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_hmm_viterbi(const datamunge_algorithms_GaussianHmm* model,
                                                                           const double* x, size_t n, size_t* out);

/** @brief Samples T states and symbols from a discrete HMM with a MersenneTwister64(seed) stream.
 *
 *  Each draw is a cumulative-weight roulette over one uniform01() value; a row with fewer than
 *  two weights yields 0 without a draw.
 *  @param model Model.  @param T Length.  @param seed Seed.  @param out Receives the sample.
 *  @return DATAMUNGE_INVALID_ARGUMENT "sample_hmm: state has no transition or emission row"
 *          (out-of-range rows were undefined behaviour in the original C++); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sample_hmm(const datamunge_algorithms_HiddenMarkovModel* model,
                                                                 size_t T, uint64_t seed,
                                                                 datamunge_algorithms_HmmSample* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAUSSIAN_HMM_H */
