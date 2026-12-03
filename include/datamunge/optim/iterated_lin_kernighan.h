/** @file iterated_lin_kernighan.h
 *  @brief Iterated Lin-Kernighan search for symmetric travelling-salesman cycles: sequential
 *         positive-gain edge exchanges plus double-bridge kicks.
 *
 *  Draws come from MT19937-64 seeded with the options' seed: a Fisher-Yates shuffle over
 *  uniform_u64() (random.h) replaces std::shuffle for the starting tour and uniform_u64() the
 *  kick cuts; small tours are kicked with datamunge_optim_sample_two_opt().
 *  C++: datamunge/optim/iterated_lin_kernighan.hpp (iterated_lin_kernighan) wraps this API.
 *
 *  Reference: Lin and Kernighan (1973), An Effective Heuristic Algorithm for the
 *  Traveling-Salesman Problem; Martin, Otto and Felten (1991), large-step Markov chains.
 */
#ifndef DATAMUNGE_OPTIM_ITERATED_LIN_KERNIGHAN_H
#define DATAMUNGE_OPTIM_ITERATED_LIN_KERNIGHAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of iterated Lin-Kernighan (C++ LinKernighanOptions). */
typedef struct datamunge_optim_LinKernighanOptions {
  size_t   evaluations;     /**< Positive budget of full tour scores. Default 1000. */
  uint64_t seed;            /**< MT19937-64 seed of the starting tour and kicks. Default 42. */
  size_t   max_depth;       /**< Maximum sequential exchanges, at least 2. Default 5. */
  size_t   candidate_limit; /**< Positive nearest continuation edges per step. Default 8. */
} datamunge_optim_LinKernighanOptions;

/** @brief Result of iterated Lin-Kernighan (C++ LinKernighanResult). */
typedef struct datamunge_optim_LinKernighanResult {
  size_t* tour;                /**< Earliest best tour (library-allocated, @p size cities). */
  size_t  size;                /**< Cities in @p tour. */
  double  length;              /**< Its cycle length. */
  size_t  evaluations;         /**< Full tour scores. */
  size_t  kicks;               /**< Scored random perturbations. */
  size_t  deepest_improvement; /**< Largest accepted improving exchange depth, 0 if none. */
} datamunge_optim_LinKernighanResult;

/** @brief The documented defaults of datamunge_optim_LinKernighanOptions. */
DATAMUNGE_C_API datamunge_optim_LinKernighanOptions datamunge_optim_LinKernighanOptions_default(void);

/** @brief Releases the tour of @p result (accepts NULL) and empties it. */
DATAMUNGE_C_API void datamunge_optim_LinKernighanResult_free(datamunge_optim_LinKernighanResult* result);

/** @brief Runs iterated Lin-Kernighan on a symmetric cost matrix.
 *  @param distances Row pointers of the n x n costs.  @param sizes Row lengths.  @param n Rows.
 *  @param initial Starting permutation, or NULL/0 for a shuffled one.  @param initial_size Its length.
 *  @param options Controls.  @param out Receives the result; release with
 *         datamunge_optim_LinKernighanResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the tour-cost validation messages, "Invalid
 *          iterated Lin–Kernighan dimensions or controls", "Wrong initial tour length", "Initial
 *          tour must be a permutation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_iterated_lin_kernighan(
    const double* const* distances, const size_t* sizes, size_t n, const size_t* initial, size_t initial_size,
    const datamunge_optim_LinKernighanOptions* options, datamunge_optim_LinKernighanResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ITERATED_LIN_KERNIGHAN_H */
