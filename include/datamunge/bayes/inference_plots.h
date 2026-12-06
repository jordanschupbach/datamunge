/** @file inference_plots.h
 *  @brief Native diagnostic panels for variational inference, SMC, importance weights and quadrature.
 *
 *  C++: datamunge/bayes/inference_plots.hpp. The plot builders borrow all inputs for the call.
 *  Builders may retain partial layers if an error occurs.
 */
#ifndef DATAMUNGE_BAYES_INFERENCE_PLOTS_H
#define DATAMUNGE_BAYES_INFERENCE_PLOTS_H

#include <datamunge/bayes/inla_diagnostics.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Draws the variational ELBO evaluation trace.
 *  @param plot Destination builder.
 *  @param history ELBO history, possibly empty.
 *  @param iterations Completed iterations.
 *  @param converged Whether the convergence criterion was met.
 *  @param elbo Final estimate to annotate.
 *  @param eval_every Number of iterations between evaluations.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  History {-4, -3} and spacing 10 place the two ELBO evaluations at iterations 10 and 20. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_variational_elbo(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 history, size_t iterations, bool converged, double elbo, size_t eval_every);

/** @brief Draws one variational marginal, with an optional reference density and SD ratio.
 *  @param plot Destination builder.
 *  @param draws Variational draws, one row view per draw.
 *  @param draw_count Number of draw views, at least two.
 *  @param reference Reference draws, or NULL when @p reference_count is zero.
 *  @param reference_count Number of reference rows.
 *  @param parameter Column index shared by the draws.
 *  @param name Parameter name used on the title and axis.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a density or builder error.
 *  @par Example
 *  Plot column zero of three draws {-1}, {0}, {1} with no reference rows. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_variational_marginal(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* draws, size_t draw_count, const datamunge_cvec_f64* reference,
    size_t reference_count, size_t parameter, datamunge_text name);

/** @brief Borrowed diagnostics at one sequential Monte Carlo stage. */
typedef struct datamunge_bayes_SmcPlotStage {
  double temperature;         /**< Inverse temperature reached. */
  double ess;                 /**< ESS before any resampling. */
  double acceptance_rate;     /**< Mean acceptance rate of the move step. */
  double scale;               /**< Proposal scale of that step. */
  bool resampled;             /**< Whether resampling occurred. */
  datamunge_cvec_sz ancestors; /**< Parent index per particle; a different size means identity. */
} datamunge_bayes_SmcPlotStage;

/** @brief Draws the schedule, ESS, move diagnostics and genealogy on four builders.
 *  @param panels Four builders in schedule, ESS, move and genealogy order.
 *  @param stages Stage diagnostics.
 *  @param stage_count Positive number of stages.
 *  @param particle_count Positive number of particles per stage.
 *  @param log_evidence Final log evidence to annotate.
 *  @param resample_threshold ESS fraction to draw as the resampling reference line.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input or a bad parent index,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  With one stage, four particles and an empty ancestor view, all four prior particles survive. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_smc(datamunge_plot_PlotBuilder panels[4],
    const datamunge_bayes_SmcPlotStage* stages, size_t stage_count, size_t particle_count,
    double log_evidence, double resample_threshold);

/** @brief Draws normalized importance weights and the fitted Pareto tail.
 *  @param weights Destination of the normalized weight panel.
 *  @param tail Destination of the tail panel.
 *  @param log_ratios At least 25 finite log ratios.
 *  @param relative_efficiency Relative sampling efficiency used for ESS.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or an error from PSIS or a builder.
 *  @par Example
 *  A vector of 25 zero log ratios gives equal raw weights of 1/25.
 *  @see datamunge_bayes_pareto_smoothed_importance_sampling() */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_importance_weights(datamunge_plot_PlotBuilder* weights,
    datamunge_plot_PlotBuilder* tail, datamunge_cvec_f64 log_ratios, double relative_efficiency);

/** @brief Draws the highest-density cells of a grid posterior marginal.
 *  @param plot Destination builder.
 *  @param grid Evaluation coordinates (at least two).
 *  @param density Marginal densities on the grid.
 *  @param name Coordinate name.
 *  @param mean Mean estimate to annotate, or NaN if unavailable.
 *  @param sd Standard deviation to annotate, or NaN if unavailable.
 *  @param mass Posterior mass to shade, in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error.
 *  @par Example
 *  For grid {-1, 0, 1}, density {.1, .8, .1} and mass .5, the central cell is shaded. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_grid_marginal(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 grid, datamunge_cvec_f64 density, datamunge_text name, double mean, double sd, double mass);

/** @brief Draws highest-density contours for the first two coordinates of a grid posterior.
 *  @param plot Destination builder.
 *  @param grid Two coordinate grids.
 *  @param marginals Two marginal densities, used to choose the displayed domain.
 *  @param density Joint density with one row per x coordinate and one cell per y coordinate.
 *  @param density_rows Number of joint-density rows.
 *  @param names The two coordinate names.
 *  @param mean Coordinate means. An empty view omits the mean marker.
 *  @param edge_mass Posterior mass in the outer grid cells.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a contour or builder error.
 *  @par Example
 *  Pass a three-by-three grid with a central peak to display the 50%, 80% and 95% regions. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_grid_joint(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64 grid[2], const datamunge_cvec_f64 marginals[2], const datamunge_cvec_f64* density, size_t density_rows,
    const datamunge_text names[2], datamunge_cvec_f64 mean, double edge_mass);

/** @brief Draws one INLA hyperparameter marginal.
 *  @param plot Destination builder.
 *  @param fit Borrowed integration grid and weights.
 *  @param theta Hyperparameter index.
 *  @param name Hyperparameter name.
 *  @param volume Fallback cell volume for a one-dimensional grid.
 *  @param mean Mean to annotate, or NaN if unavailable.
 *  @param sd Standard deviation to annotate, or NaN if unavailable.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error.
 *  @par Example
 *  For one hyperparameter, the density at a grid point is its weight divided by its cell volume. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_inla_marginal(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, size_t theta, datamunge_text name, double volume, double mean, double sd);

/** @brief Draws retained INLA points with log-posterior heights or weight-dependent opacity.
 *  @param plot Destination builder.
 *  @param fit Borrowed integration grid and weights.
 *  @param names One name per hyperparameter.
 *  @param skipped Rejected grid points.
 *  @param edge_mass Weight of the outer grid cells.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error.
 *  @par Example
 *  For two hyperparameters, the darkest retained point is the one with the largest weight. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_inla_points(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, const datamunge_text* names, size_t skipped, double edge_mass);

/** @brief Draws weighted latent means and equal-tailed Gaussian-mixture intervals.
 *  @param plot Destination builder.
 *  @param fit Borrowed integration weights, conditional modes and covariances.
 *  @param latent Coordinates to show. An empty view shows every coordinate.
 *  @param names Labels in the displayed order, or NULL for numeric coordinate labels.
 *  @param level Interval probability in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error.
 *  @par Example
 *  With a single unit-weight Gaussian component, level 0.95 gives its central 95% interval. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_inla_latent(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, datamunge_cvec_sz latent, const datamunge_text* names, double level);

DATAMUNGE_C_END
#endif
