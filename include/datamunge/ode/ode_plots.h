/** @file ode_plots.h
 *  @brief ODE figures in C: solution components, phase portraits, step histories,
 *         work-precision and convergence diagrams, and absolute-stability regions, written into
 *         plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors and callback failures pass through.
 *
 *  C++: datamunge/ode/ode_plots.hpp (`plot_ode_solution()`, `plot_phase_portrait()`,
 *  `plot_step_history()`, `plot_work_precision()`, `observed_order()`, `plot_convergence_order()`,
 *  `stability_function()`, `plot_stability_regions()`; the C++ wrapper lays out the step history).
 */
#ifndef DATAMUNGE_ODE_ODE_PLOTS_H
#define DATAMUNGE_ODE_ODE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/ode/ode_solver.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An exact solution y(t).
 *  @param user The caller's pointer.
 *  @param t The time.
 *  @param out Receives the state (callee-owned, valid until the next call).
 *  @param n Receives its dimension.
 *  @return DATAMUNGE_OK, or a failure that stops the caller. */
typedef datamunge_status (*datamunge_ode_ExactSolution)(void* user, double t, const double** out, size_t* n);

/** @brief Each solution component against t, with an optional exact solution drawn under it.
 *  @param p The plot to write into.
 *  @param t,n Sample times.
 *  @param y,n_y One state view per sample.
 *  @param names,n_names Component names (none: y0, y1, ...).
 *  @param exact,user Optional exact solution (NULL for none).
 *  @param title The plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_ode_solution: need at least two samples",
 *          "... ragged states", "... one name per component", "... exact solution has the wrong
 *          dimension", verb errors), DATAMUNGE_NO_MEMORY, or the callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_ode_solution(datamunge_plot_PlotBuilder* p, const double* t,
                                                                size_t n, const datamunge_cvec_f64* y, size_t n_y,
                                                                const datamunge_text* names, size_t n_names,
                                                                datamunge_ode_ExactSolution exact, void* user,
                                                                datamunge_text title);

/** @brief Options of datamunge_ode_plot_phase_portrait() (C++ `PhasePortraitOptions`). */
typedef struct datamunge_ode_PhasePortraitOptions {
  double x_range[2];                     /**< Window in the first state. */
  double y_range[2];                     /**< Window in the second state. */
  size_t arrows;                         /**< Arrows per side of the field grid (at least 2). */
  bool nullclines;                       /**< Draw the curves where each derivative vanishes. */
  const datamunge_cvec_f64* const* trajectories; /**< Trajectories: each an array of state views. */
  const size_t* trajectory_sizes;        /**< Number of states of each trajectory. */
  size_t n_trajectories;                 /**< Number of trajectories. */
  datamunge_text names[2];               /**< State names. */
  double time;                           /**< Time passed to the field. */
  datamunge_text title;                  /**< Plot title. */
} datamunge_ode_PhasePortraitOptions;

/** @brief Defaults: window [-3, 3]^2, 17 arrows, nullclines, no trajectories, names "x" and "y",
 *         time 0, title "Phase portrait". */
DATAMUNGE_C_API datamunge_ode_PhasePortraitOptions datamunge_ode_PhasePortraitOptions_default(void);

/** @brief Direction field of a planar system with nullclines, trajectories and a count of
 *         candidate equilibria.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_phase_portrait: window must be
 *          increasing", "... need at least 2 arrows per side", "... the field must be
 *          two-dimensional and finite", "... trajectories need at least two two-dimensional
 *          states", verb errors), DATAMUNGE_NO_MEMORY, or the callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_phase_portrait(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_ode_RHS* rhs,
                                                                  const datamunge_ode_PhasePortraitOptions* options);

/** @brief The panels of the C++ plot_step_history() figure: log step size of each attempt
 *         (accepted and rejected) and, when any RK45 trial is recorded, its scaled error.
 *  @param steps Builder of the step-size panel.
 *  @param errors Builder of the error panel (written only when *any_error is set).
 *  @param attempts,n The attempts.
 *  @param start,end The integration interval.
 *  @param function_evaluations The solution's callback count.
 *  @param any_error Receives whether an RK45 trial was recorded.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_step_history: the trace has no attempts",
 *          verb and tick errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_step_history(datamunge_plot_PlotBuilder* steps,
                                                                datamunge_plot_PlotBuilder* errors,
                                                                const datamunge_ode_ODEAttempt* attempts, size_t n,
                                                                double start, double end,
                                                                size_t function_evaluations, bool* any_error);

/** @brief One method's cost and error (C++ `WorkPrecisionSeries`). */
typedef struct datamunge_ode_WorkPrecisionSeries {
  datamunge_text name; /**< Legend name. */
  const double* work;  /**< Cost per setting, positive. */
  size_t n_work;       /**< Number of costs. */
  const double* error; /**< Error per setting, positive. */
  size_t n_error;      /**< Number of errors. */
} datamunge_ode_WorkPrecisionSeries;

/** @brief Error against cost on log-log axes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_work_precision: no series", "... work and
 *          error must match", "... values must be positive", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_work_precision(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_ode_WorkPrecisionSeries* series,
                                                                  size_t n, datamunge_text title);

/** @brief Least-squares slope of log error on log step.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("observed_order: need at least two matching
 *          points", "observed_order: values must be positive", "observed_order: step sizes must
 *          differ"). */
DATAMUNGE_C_API datamunge_status datamunge_ode_observed_order(const double* steps, size_t n_steps,
                                                             const double* errors, size_t n_errors, double* out);

/** @brief One method's step sizes and errors (C++ `ConvergenceSeries`). */
typedef struct datamunge_ode_ConvergenceSeries {
  datamunge_text name;   /**< Legend name. */
  const double* step;    /**< Step sizes, positive. */
  size_t n_step;         /**< Number of steps. */
  const double* error;   /**< Errors, positive. */
  size_t n_error;        /**< Number of errors. */
  double expected_order; /**< Theoretical order, drawn as a reference slope when positive. */
} datamunge_ode_ConvergenceSeries;

/** @brief Error against step size on log-log axes with fitted orders.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_convergence_order: no series",
 *          observed_order() errors, verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_convergence_order(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_ode_ConvergenceSeries* series,
                                                                     size_t n, datamunge_text title);

/** @brief Stability function R(z) of a one-step method at z = re + i im.
 *  @param method A datamunge_ode_StepMethod value.
 *  @param out_re,out_im Receive R(z).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("stability_function: only one-step methods have
 *          a stability function here"). */
DATAMUNGE_C_API datamunge_status datamunge_ode_stability_function(int method, double re, double im, double* out_re,
                                                                 double* out_im);

/** @brief A stability function R(z).
 *  @param user The caller's pointer.
 *  @param re,im The point z.
 *  @param out_re,out_im Receive R(z).
 *  @return DATAMUNGE_OK, or a failure that stops the caller. */
typedef datamunge_status (*datamunge_ode_ComplexFunction)(void* user, double re, double im, double* out_re,
                                                         double* out_im);

/** @brief A named stability function (C++ `StabilityFunction`). */
typedef struct datamunge_ode_StabilityFunction {
  datamunge_text name;             /**< Legend name. */
  datamunge_ode_ComplexFunction R; /**< The function. */
  void* user;                      /**< Passed to R. */
} datamunge_ode_StabilityFunction;

/** @brief Boundaries |R(z)| = 1 over a window of the complex plane (the first region shaded), with
 *         each method's stability interval on the negative real axis.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_stability_regions: no methods", "...
 *          window must be increasing", "... need at least 20 samples per side", verb errors),
 *          DATAMUNGE_NO_MEMORY, or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_ode_plot_stability_regions(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_ode_StabilityFunction* methods,
                                                                     size_t n, const double re_range[2],
                                                                     const double im_range[2], size_t grid,
                                                                     datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ODE_ODE_PLOTS_H */
