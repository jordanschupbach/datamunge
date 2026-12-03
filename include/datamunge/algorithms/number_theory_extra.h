/** @file number_theory_extra.h
 *  @brief Exact bounded Fermat difference-of-squares splitting with optional trial history.
 *
 *  For odd n the search starts at a = ceil(sqrt(n)) and tests whether a^2 - n is a perfect
 *  square, incrementing a until a square is found or the trial budget ends. Every odd n reaches
 *  its trivial pair (1, n) at a = (n + 1) / 2, so the search always terminates. Even inputs
 *  return the factor two without square tests.
 *
 *  C++: datamunge/algorithms/number_theory_extra.hpp (fermat_factor, fermat_factor_work,
 *  fermat_factor_trace, fermat_stop_name) wraps this API.
 *
 *  Reference: Fermat's factorization method; see Knuth, TAOCP Vol. 2, Section 4.5.4.
 */
#ifndef DATAMUNGE_ALGORITHMS_NUMBER_THEORY_EXTRA_H
#define DATAMUNGE_ALGORITHMS_NUMBER_THEORY_EXTRA_H

#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reason a bounded Fermat search stopped (values match the C++ FermatStop). */
typedef enum datamunge_algorithms_FermatStop {
  DATAMUNGE_ALGORITHMS_FERMAT_STOP_EVEN = 0,         /**< Even input; factor two, no square tests. */
  DATAMUNGE_ALGORITHMS_FERMAT_STOP_FACTOR = 1,       /**< A square test found a proper split. */
  DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR = 2, /**< Reached factors one and n. */
  DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIAL_LIMIT = 3   /**< Trial budget ended before a square. */
} datamunge_algorithms_FermatStop;

/** @brief Result and work counts of one bounded Fermat search. */
typedef struct datamunge_algorithms_FermatOutcome {
  uint64_t n;               /**< Original input (at least two). */
  uint64_t returned_factor; /**< Proper smaller factor, two for even input, or n if unsplit. */
  uint64_t cofactor;        /**< Complementary factor; zero only at the trial limit. */
  uint64_t start_a;         /**< Ceiling square root for odd inputs; zero for even. */
  uint64_t last_a;          /**< Last tested a; zero for even inputs. */
  uint64_t last_b;          /**< Floor root of the last difference; zero for even inputs. */
  bool proper_split;        /**< Both factors strictly greater than one. */
  datamunge_algorithms_FermatStop stop; /**< Termination branch. */
  size_t trials;            /**< Difference-of-squares tests, including a successful one. */
  size_t increments;        /**< Moves between tested values of a. */
} datamunge_algorithms_FermatOutcome;

/** @brief One square test. */
typedef struct datamunge_algorithms_FermatStep {
  uint64_t a;                                /**< Tested a. */
  datamunge_algorithms_uint128 difference;   /**< Exact a^2 - n. */
  uint64_t b;                                /**< Floor square root of difference. */
  bool square;                               /**< Whether b^2 equals difference. */
} datamunge_algorithms_FermatStep;

/** @brief Outcome plus every square test. Release with datamunge_algorithms_FermatTrace_free(). */
typedef struct datamunge_algorithms_FermatTrace {
  datamunge_algorithms_FermatOutcome outcome; /**< Search outcome. */
  datamunge_algorithms_FermatStep* rows;      /**< Trial records in execution order. */
  size_t row_count;                           /**< Number of records. */
  size_t captured_entries;                    /**< Admitted records (equals row_count). */
} datamunge_algorithms_FermatTrace;

/** @brief Releases a trace's records and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FermatTrace_free(datamunge_algorithms_FermatTrace* trace);

/** @brief Bounded Fermat search without history.
 *  @param n Input, at least two.
 *  @param max_trials Positive square-test budget (C++ default 5000000).
 *  @param out Receives the outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fermat requires n>=2 and a positive trial
 *          budget"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_factor_work(uint64_t n, size_t max_trials,
                                                                         datamunge_algorithms_FermatOutcome* out);

/** @brief Bounded Fermat search recording every square test.
 *  @param n Input, at least two.
 *  @param max_trials Positive square-test budget (C++ default 5000000).
 *  @param max_entries Record cap (C++ default 1000000); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_fermat_factor_work(); DATAMUNGE_LENGTH_ERROR ("Fermat capture
 *          record limit exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_factor_trace(uint64_t n, size_t max_trials,
                                                                          size_t max_entries,
                                                                          datamunge_algorithms_FermatTrace* out);

/** @brief Stable lowercase name of a stop reason ("even", "factor", "trivial pair", "trial limit",
 *         or "unknown").
 *  @param stop The reason.
 *  @return A static NUL-terminated string. */
DATAMUNGE_C_API const char* datamunge_algorithms_fermat_stop_name(datamunge_algorithms_FermatStop stop);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NUMBER_THEORY_EXTRA_H */
