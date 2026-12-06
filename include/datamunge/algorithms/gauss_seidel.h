/** @file gauss_seidel.h
 *  @brief Forward Gauss–Seidel with quantified work and optional actual histories (C++:
 * gauss_seidel.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_GAUSS_SEIDEL_H
#define DATAMUNGE_ALGORITHMS_GAUSS_SEIDEL_H

#include <datamunge/algorithms/conjugate_gradient.h>

DATAMUNGE_C_BEGIN

/** @brief Actual dense arithmetic work, including the initial residual. */
typedef struct datamunge_algorithms_GaussSeidelWork {
  size_t coordinate_updates;    /**< Completed assignments. */
  size_t off_diagonal_products; /**< Ordered multiply-subtract terms in updates. */
  size_t divisions;             /**< Coordinate divisions. */
  size_t residual_products;     /**< Terms in the actual post-sweep matrix products. */
  size_t residual_evaluations;  /**< Initial norm plus completed residual evaluations. */
} datamunge_algorithms_GaussSeidelWork;

/** @brief Full solve result and optional history accounting. */
typedef struct datamunge_algorithms_GaussSeidelRun {
  datamunge_algorithms_IterativeSolution
      solution; /**< Owned final solution; free with datamunge_algorithms_IterativeSolution_free().
                 */
  datamunge_algorithms_GaussSeidelWork work;             /**< Actual work. */
  size_t                               captured_entries; /**< Actual logical full history size. */
} datamunge_algorithms_GaussSeidelRun;

/** @brief Initial state, coordinate event or completed sweep in order. */
typedef enum datamunge_algorithms_GaussSeidelEventKind {
  DATAMUNGE_GAUSS_SEIDEL_INITIAL,    /**< Initial zero iterate and residual. */
  DATAMUNGE_GAUSS_SEIDEL_COORDINATE, /**< One in-place coordinate assignment. */
  DATAMUNGE_GAUSS_SEIDEL_SWEEP       /**< Completed sweep and recomputed residual. */
} datamunge_algorithms_GaussSeidelEventKind;

/** @brief Actual update or sweep. Views are borrowed for the duration of observation. */
typedef struct datamunge_algorithms_GaussSeidelEvent {
  datamunge_algorithms_GaussSeidelEventKind kind; /**< Kind of observation. */
  int                sweep;                  /**< One-based sweep, or zero for the initial event. */
  size_t             row;                    /**< Updated coordinate for update events. */
  long double        numerator;              /**< Widened update numerator. */
  double             previous;               /**< Previous rounded coordinate for update events. */
  double             value;                  /**< New rounded coordinate for update events. */
  double             residual;               /**< Initial or completed-sweep residual. */
  datamunge_cvec_f64 before;                 /**< Before-update vector for update events. */
  datamunge_cvec_f64 x;                      /**< Current vector after the observed event. */
  datamunge_algorithms_GaussSeidelWork work; /**< Cumulative work. */
} datamunge_algorithms_GaussSeidelEvent;

/** @brief Receive a native Gauss–Seidel event.
 *  @param userdata Observer context.
 *  @param event Borrowed event.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_GaussSeidelObserver)(
    void*                                        userdata,
    const datamunge_algorithms_GaussSeidelEvent* event);

/** @brief Select optional Gauss–Seidel history admission and events. */
typedef enum datamunge_algorithms_GaussSeidelCapture {
  DATAMUNGE_GAUSS_SEIDEL_NONE,     /**< Solve only. */
  DATAMUNGE_GAUSS_SEIDEL_RESIDUAL, /**< Initial and post-sweep residuals with an online count cap.
                                    */
  DATAMUNGE_GAUSS_SEIDEL_HISTORY   /**< Full events with a conservative whole-request entry cap. */
} datamunge_algorithms_GaussSeidelCapture;

/** @brief Forecast full history entries for the complete requested budget.
 *  @param n Number of coordinates.
 *  @param iterations Nonnegative sweep budget.
 *  @param out Receives the conservative entry count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_gauss_seidel_history_entries(size_t n, int iterations, size_t* out);

/** @brief Execute actual forward Gauss–Seidel with a zero starting iterate.
 *  @param a Finite square matrix with a nonzero diagonal.
 *  @param b Borrowed RHS view.
 *  @param iterations Nonnegative sweep budget.
 *  @param tolerance Finite nonnegative absolute tolerance.
 *  @param capture History mode.
 *  @param cap History budget in units selected by capture; zero is unlimited.
 *  @param observe Optional event callback.
 *  @param userdata Observer context.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY, or an observer error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_seidel_run(
    datamunge_algorithms_IterativeMatrix     a,
    datamunge_cvec_f64                       b,
    int                                      iterations,
    double                                   tolerance,
    datamunge_algorithms_GaussSeidelCapture  capture,
    size_t                                   cap,
    datamunge_algorithms_GaussSeidelObserver observe,
    void*                                    userdata,
    datamunge_algorithms_GaussSeidelRun*     out);

DATAMUNGE_C_END
#endif
