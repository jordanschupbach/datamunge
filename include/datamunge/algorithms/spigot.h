/** @file spigot.h
 *  @brief Factorial-base (Sale) spigot for the decimal digits of e, with an exact rational
 *         certificate of the emitted prefix.
 *
 *  C++: datamunge/algorithms/spigot.hpp wraps this API (datamunge::algorithms::spigot_e_run,
 *  spigot_e_trace, spigot_e).
 *
 *  Reference: A. H. J. Sale (1968), The calculation of e to many significant digits,
 *  The Computer Journal 11(2), 229-230.
 */
#ifndef DATAMUNGE_ALGORITHMS_SPIGOT_H
#define DATAMUNGE_ALGORITHMS_SPIGOT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Digit, work and capture policies (zero disables a policy). */
typedef struct datamunge_algorithms_SpigotOptions {
  size_t max_digits;         /**< Requested fractional digits (default 4096). */
  size_t max_column_updates; /**< Mixed-radix column visits (default 20000000). */
  size_t max_history_values; /**< Captured digit records plus copied column values (default 1000000). */
} datamunge_algorithms_SpigotOptions;

/** @brief The default policies (4096 digits, 20000000 updates, 1000000 history values).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SpigotOptions datamunge_algorithms_SpigotOptions_default(void) {
  datamunge_algorithms_SpigotOptions o = {4096, 20000000, 1000000};
  return o;
}

/** @brief One emitted digit of a trace. */
typedef struct datamunge_algorithms_SpigotDigit {
  size_t index; /**< Zero-based emitted fractional digit. */
  int digit;    /**< Carry leaving column two. */
} datamunge_algorithms_SpigotDigit;

/** @brief Result of a run. Release the members with datamunge_algorithms_SpigotRun_free(). */
typedef struct datamunge_algorithms_SpigotRun {
  char* digits;          /**< NUL-terminated "2." followed by the fractional digits. */
  size_t digits_size;    /**< Length of @c digits (requested digits + 2). */
  size_t columns;        /**< Highest mixed-radix column (requested digits + 20). */
  size_t column_updates; /**< Inner column visits. */
  bool certified;        /**< The exact rational floors agree with the emitted digits. */
  size_t frequencies[10]; /**< Counts of each decimal digit, including the leading 2. */
  datamunge_algorithms_SpigotDigit* history; /**< Emitted digits (trace only; else NULL). */
  size_t history_count;                      /**< Number of history entries. */
  int* history_remainders; /**< Factorial-base state after each digit: entry j is
                                @c history_remainders[j * (columns + 1) .. + columns]
                                (slots 0 and 1 unused). */
} datamunge_algorithms_SpigotRun;

/** @brief Releases a run's members and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SpigotRun_free(datamunge_algorithms_SpigotRun* run);

/** @brief Emits and certifies @p n_digits truncated fractional digits of e.
 *  @param n_digits Requested fractional digits (nonnegative).
 *  @param options Policies.
 *  @param capture Whether to record the state after every digit.
 *  @param[out] out The run (release with datamunge_algorithms_SpigotRun_free()); untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("spigot: negative digits");
 *          DATAMUNGE_LENGTH_ERROR ("spigot: digits", "spigot: work capacity", "spigot: work policy",
 *          "spigot: history"); DATAMUNGE_RUNTIME_ERROR ("spigot: nondecimal carry",
 *          "spigot: unresolved exact prefix certificate"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_spigot_e_run(int n_digits,
                                                                   const datamunge_algorithms_SpigotOptions* options,
                                                                   bool capture, datamunge_algorithms_SpigotRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SPIGOT_H */
