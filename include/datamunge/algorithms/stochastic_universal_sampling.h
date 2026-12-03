/** @file stochastic_universal_sampling.h
 *  @brief Stochastic universal sampling (Baker 1987) with one xorshift offset and widened pointers.
 *
 *  Weights are scaled by their maximum and accumulated in long double; n equally spaced pointers
 *  start at one SelRng unit draw times the spacing total/n.
 *
 *  C++: datamunge/algorithms/stochastic_universal_sampling.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_STOCHASTIC_UNIVERSAL_SAMPLING_H
#define DATAMUNGE_ALGORITHMS_STOCHASTIC_UNIVERSAL_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Size policies; zero disables a cap (C++ defaults 1000000 each). */
typedef struct datamunge_algorithms_SUSOptions {
  size_t max_population; /**< Weight count cap. */
  size_t max_picks;      /**< Output index count cap. */
  size_t max_records;    /**< Captured pointer record cap. */
} datamunge_algorithms_SUSOptions;

/** @brief One pointer (trace only). */
typedef struct datamunge_algorithms_SUSPointer {
  size_t pick;          /**< Zero-based pointer index. */
  long double position; /**< Pointer in the normalized cumulative interval. */
  size_t selected;      /**< Selected population row. */
} datamunge_algorithms_SUSPointer;

/** @brief Selection and diagnostics. Release with datamunge_algorithms_SUSRun_free(). */
typedef struct datamunge_algorithms_SUSRun {
  size_t* indices;                         /**< Selected rows (pick_count entries). */
  size_t pick_count;                       /**< Number of picks. */
  size_t population;                       /**< Number of weights m. */
  size_t* counts;                          /**< Picks per row (m entries). */
  long double* cumulative;                 /**< Scaled cumulative weights (m entries). */
  long double* expected;                   /**< n*scaled/total per row (m entries). */
  double unit_offset;                      /**< The single unit draw (zero for no picks). */
  long double spacing;                     /**< total/n (zero for no picks). */
  size_t random_words;                     /**< Raw draws: 1 for positive picks. */
  size_t boundary_advances;                /**< Cumulative-bucket advances. */
  datamunge_algorithms_SUSPointer* pointers; /**< Pointer records (trace only). */
  size_t pointer_count;                    /**< Number of records. */
} datamunge_algorithms_SUSRun;

/** @brief Returns the default policies. */
DATAMUNGE_C_API datamunge_algorithms_SUSOptions datamunge_algorithms_SUSOptions_default(void);

/** @brief Draws @p n rows by stochastic universal sampling.
 *  @param fitness Finite nonnegative weights.  @param m Their number.  @param n Picks.
 *  @param seed SelRng seed (0 uses the fallback seed).  @param options Policies (NULL for defaults).
 *  @param capture Nonzero to record pointers.  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SUS: negative picks", "SUS: finite nonnegative
 *          weights", "SUS: positive total"); DATAMUNGE_LENGTH_ERROR ("SUS: complete geometry");
 *          DATAMUNGE_OVERFLOW ("SUS: lost positive weight", "SUS: cumulative precision", "SUS:
 *          spacing", "SUS: zero interval selected"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sus_run(const double* fitness, size_t m, int n, uint64_t seed,
                                                              const datamunge_algorithms_SUSOptions* options,
                                                              int capture, datamunge_algorithms_SUSRun* out);

/** @brief Releases everything @p run owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_SUSRun_free(datamunge_algorithms_SUSRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STOCHASTIC_UNIVERSAL_SAMPLING_H */
