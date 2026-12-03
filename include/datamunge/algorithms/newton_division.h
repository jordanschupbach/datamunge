/** @file newton_division.h
 *  @brief Scaled finite floating division by Newton-Raphson reciprocal updates.
 *
 *  Normalizes both operands with frexp, seeds 48/17 - 32/17 m_d, applies at most 60 shared
 *  reciprocal updates (newton_reciprocal.h) and rescales.
 *
 *  C++: datamunge/algorithms/newton_division.hpp wraps this API (datamunge::algorithms::newton_raphson_division,
 *  newton_division_run, newton_division_trace, newton_division_demo_pairs, newton_division_check).
 */
#ifndef DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_H
#define DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_H

#include <datamunge/algorithms/newton_reciprocal.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Maximum reciprocal updates per division. */
#define DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_MAX_UPDATES 60
/** @brief Number of demo pairs. */
#define DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT 4

/** @brief Result and scaling metadata (C++ NewtonDivisionRun). */
typedef struct datamunge_algorithms_NewtonDivisionRun {
  double quotient;             /**< Rescaled quotient. */
  double numerator_mantissa;   /**< frexp mantissa of |numerator|. */
  double denominator_mantissa; /**< frexp mantissa of |denominator|. */
  int numerator_exponent;      /**< frexp exponent of the numerator. */
  int denominator_exponent;    /**< frexp exponent of the denominator. */
  double seed;                 /**< Initial reciprocal. */
  double reciprocal;           /**< Final reciprocal. */
  size_t updates;              /**< Reciprocal updates (at most 60). */
  bool stationary;             /**< Stopping test passed. */
  bool zero_shortcut;          /**< Numerator was zero. */
  bool underflowed;            /**< Nonzero numerator rounded to zero. */
  bool subnormal;              /**< Quotient is subnormal. */
} datamunge_algorithms_NewtonDivisionRun;

/** @brief Division with its reciprocal updates (C++ NewtonDivisionTrace). */
typedef struct datamunge_algorithms_NewtonDivisionTrace {
  double numerator;                          /**< Original numerator. */
  double denominator;                        /**< Original denominator. */
  datamunge_algorithms_NewtonDivisionRun run; /**< Result. */
  datamunge_algorithms_NewtonReciprocalStep steps[DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_MAX_UPDATES]; /**< Updates. */
  size_t step_count;                         /**< Number of updates. */
  size_t captured_entries;                   /**< 3 + updates. */
} datamunge_algorithms_NewtonDivisionTrace;

/** @brief One numerator/denominator pair. */
typedef struct datamunge_algorithms_NewtonDivisionPair {
  double numerator;   /**< Numerator. */
  double denominator; /**< Denominator. */
} datamunge_algorithms_NewtonDivisionPair;

/** @brief Accuracy study against built-in division (C++ NewtonDivisionCheck). */
typedef struct datamunge_algorithms_NewtonDivisionCheck {
  size_t checked;            /**< Comparisons. */
  double max_relative_error; /**< Largest relative error. */
  size_t worst_index;        /**< First index of the largest error. */
} datamunge_algorithms_NewtonDivisionCheck;

/** @brief numerator / denominator.
 *  @return DATAMUNGE_INVALID_ARGUMENT for non-finite operands or a zero divisor, DATAMUNGE_OVERFLOW for a
 *          non-finite quotient. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_raphson_division(double numerator, double denominator,
                                                                              double* out);

/** @brief Division with metadata (errors as datamunge_algorithms_newton_raphson_division()). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_division_run(double numerator, double denominator,
                                                                          datamunge_algorithms_NewtonDivisionRun* out);

/** @brief Division with update records.
 *  @param max_entries Capture cap (3 + updates); zero disables.
 *  @return As datamunge_algorithms_newton_raphson_division(), plus DATAMUNGE_LENGTH_ERROR for the cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_division_trace(
    double numerator, double denominator, size_t max_entries, datamunge_algorithms_NewtonDivisionTrace* out);

/** @brief Writes the four demo pairs (1/3, -7/1024, 5/1e-9, 22/7). */
DATAMUNGE_C_API void datamunge_algorithms_newton_division_demo_pairs(
    datamunge_algorithms_NewtonDivisionPair out[DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT]);

/** @brief Compares @p samples random MT19937-64 divisions with built-in division.
 *  @return DATAMUNGE_LENGTH_ERROR for more than 1000000 samples. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_division_check(
    size_t samples, uint64_t seed, datamunge_algorithms_NewtonDivisionCheck* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_H */
