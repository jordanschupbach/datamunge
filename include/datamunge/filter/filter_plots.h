/** @file filter_plots.h
 *  @brief Estimator figures in C: filter tracks with bands, innovation diagnostics (NIS and
 *         autocorrelation), covariance ellipses, Kalman gains and variances, particle clouds,
 *         effective sample size and weight histograms, and filter comparisons (error and NEES).
 *
 *  Matrices are passed as row views (datamunge_filter_Rows) so the C++ API's nested vectors pass
 *  without copies; a row shorter than the shape requires is rejected. Multi-panel figures take
 *  one builder per panel. The native figure layout defines their arrangement and canvas size.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_OUT_OF_RANGE (the C++ API's std::vector::at() failures), DATAMUNGE_NO_MEMORY; plot
 *  verb and tick errors pass through.
 *
 *  C++: datamunge/filter/filter_plots.hpp.
 */
#ifndef DATAMUNGE_FILTER_FILTER_PLOTS_H
#define DATAMUNGE_FILTER_FILTER_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Kinds of filter figure with multiple panels. */
typedef enum datamunge_filter_FigureKind {
  DATAMUNGE_FILTER_FIGURE_INNOVATIONS, /**< Innovations, autocorrelation and NIS. */
  DATAMUNGE_FILTER_FIGURE_GAINS,        /**< Kalman gain and variance traces. */
  DATAMUNGE_FILTER_FIGURE_PARTICLES,   /**< Particle cloud, effective size and weight histograms. */
  DATAMUNGE_FILTER_FIGURE_COMPARISON   /**< Error and NEES for multiple filters. */
} datamunge_filter_FigureKind;

/** @brief Native dimensions of a filter figure. The panels are ordered left to right in one row. */
typedef struct datamunge_filter_FigureLayout {
  size_t panels; /**< Number of panels. */
  size_t width;  /**< Figure width in logical pixels. */
  size_t height; /**< Figure height in logical pixels, including any title band. */
  size_t panel_width; /**< Logical width at which to draw each panel. */
  size_t panel_height; /**< Logical height at which to draw each panel. */
} datamunge_filter_FigureLayout;

/** @brief Looks up the defaults for a multi-panel filter figure.
 *  @param kind Which figure to lay out.
 *  @param titled Reserves the layout title band above the panels.
 *  @param out Receives the panel count and canvas dimensions.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an unknown figure or missing output.
 *  @par Example
 *  @code{.c}
 *  datamunge_filter_FigureLayout layout;
 *  datamunge_filter_figure_layout(DATAMUNGE_FILTER_FIGURE_INNOVATIONS, true, &layout);
 *  // layout.panels is 3; draw the panels into a 1450 by 460 canvas.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_filter_figure_layout(datamunge_filter_FigureKind kind,
    bool titled, datamunge_filter_FigureLayout* out);

/** @brief A borrowed matrix given row by row (rows may differ in length). */
typedef struct datamunge_filter_Rows {
  const datamunge_cvec_f64* rows; /**< One view per row. */
  size_t n;                       /**< Number of rows. */
} datamunge_filter_Rows;

/** @brief A borrowed Kalman state (C++ `KalmanState`): mean and covariance rows. */
typedef struct datamunge_filter_KalmanStateView {
  datamunge_cvec_f64 x;    /**< State mean. */
  datamunge_filter_Rows P; /**< Covariance rows. */
} datamunge_filter_KalmanStateView;

/** @brief Mean and standard deviation of one coordinate along a run of states.
 *  @param states,n The states.
 *  @param coordinate Zero-based state coordinate.
 *  @param mean,sd Receive @p n values each.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("filter_track: a state lacks the coordinate",
 *          "filter_track: negative variance"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_filter_track(const datamunge_filter_KalmanStateView* states, size_t n,
                                                              size_t coordinate, double* mean, double* sd);

/** @brief One estimate path (C++ `FilterTrack`). */
typedef struct datamunge_filter_FilterTrack {
  datamunge_text name; /**< Legend name. */
  const double* mean;  /**< Estimate at each time. */
  size_t n_mean;       /**< Number of estimates. */
  const double* sd;    /**< Standard deviation at each time (none draws no band). */
  size_t n_sd;         /**< Number of standard deviations. */
} datamunge_filter_FilterTrack;

/** @brief Options of datamunge_filter_plot_filter_track() (C++ `FilterTrackOptions`). */
typedef struct datamunge_filter_FilterTrackOptions {
  const double* time;         /**< Time of each step (none: 1, 2, ...). */
  size_t n_time;              /**< Number of times. */
  const double* truth;        /**< Optional true values. */
  size_t n_truth;             /**< Number of true values. */
  const double* measurements; /**< Optional measurements (NaN skips a step). */
  size_t n_measurements;      /**< Number of measurements. */
  double band_z;              /**< Band half-width in standard deviations. */
  double y_range[2];          /**< Optional y window (NaN for none). */
  datamunge_text y_label;     /**< y-axis label. */
  datamunge_text title;       /**< Plot title. */
} datamunge_filter_FilterTrackOptions;

/** @brief Defaults: no time, truth or measurements, band_z 2, no window, "state", "Filter track". */
DATAMUNGE_C_API datamunge_filter_FilterTrackOptions datamunge_filter_FilterTrackOptions_default(void);

/** @brief Estimate paths with ±band_z·sd bands, truth and measurements (C++ plot_filter_track()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_filter_track: no tracks", "...: band_z must
 *          be non-negative", "...: tracks differ in length", "...: truth and measurements need one
 *          value per step", "...: y_range must be increasing", "filter plots: one time per step",
 *          verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_filter_track(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_filter_FilterTrack* tracks,
                                                                   size_t n_tracks,
                                                                   const datamunge_filter_FilterTrackOptions* options);

/** @brief Innovations ν = z − H x and their covariances S = H P Hᵀ + R (C++ kalman_innovations()).
 *  @param predicted,n_predicted Predicted states.
 *  @param measurements One measurement row per state.
 *  @param H,R Observation matrix (m rows) and measurement covariance (m x m).
 *  @param nu Receives a library-allocated array of steps x m innovations (row-major).
 *  @param S Receives a library-allocated array of steps x m x m covariances.
 *  @param m Receives the measurement dimension.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("kalman_innovations: one predicted state per
 *          measurement", "kalman_innovations: shapes do not match H", "filter plots: matrix shapes do
 *          not match", "filter plots: R does not match H"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_innovations(const datamunge_filter_KalmanStateView* predicted,
                                                                    size_t n_predicted,
                                                                    datamunge_filter_Rows measurements,
                                                                    datamunge_filter_Rows H, datamunge_filter_Rows R,
                                                                    double** nu, double** S, size_t* m);

/** @brief Normalized innovation squared νᵀ S⁻¹ ν at each step (Gauss-Jordan inverse with partial
 *         pivoting).
 *  @param nu One innovation per step.
 *  @param S,n_S One covariance per step.
 *  @param out Receives nu.n values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("normalized_innovation_squared: one covariance per
 *          innovation", "normalized_innovation_squared: covariance shape does not match", "filter plots:
 *          matrix is not square", "filter plots: singular innovation covariance"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_normalized_innovation_squared(datamunge_filter_Rows nu,
                                                                              const datamunge_filter_Rows* S,
                                                                              size_t n_S, double* out);

/** @brief The three panels of the C++ plot_innovations() figure: the first innovation component
 *         with ±2√S, the autocorrelation of ν/√S, and NIS with chi-square limits.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_innovations: need at least three steps",
 *          "plot_innovations: max_lag must be positive", "plot_innovations: empty innovation",
 *          normalized_innovation_squared() errors, verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_innovations(datamunge_plot_PlotBuilder* innovation,
                                                                  datamunge_plot_PlotBuilder* autocorrelation,
                                                                  datamunge_plot_PlotBuilder* nis,
                                                                  datamunge_filter_Rows nu,
                                                                  const datamunge_filter_Rows* S, size_t n_S,
                                                                  size_t max_lag);

/** @brief Mean and covariance of coordinates (i, j) of a state (C++ state_ellipse()).
 *  @param mean Receives {x[i], x[j]}.
 *  @param cov Receives {P[i][i], P[i][j], P[j][i], P[j][j]}.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("state_ellipse: the state lacks a coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_state_ellipse(const datamunge_filter_KalmanStateView* state, size_t i,
                                                               size_t j, double mean[2], double cov[4]);

/** @brief A named 2-D Gaussian (C++ `CovarianceEllipse`). */
typedef struct datamunge_filter_CovarianceEllipse {
  datamunge_text name; /**< Legend name; ellipses sharing a name share a colour. */
  double mean[2];      /**< Centre. */
  double cov[2][2];    /**< Covariance. */
} datamunge_filter_CovarianceEllipse;

/** @brief Options of datamunge_filter_plot_covariance_ellipses() (C++ `CovarianceEllipseOptions`). */
typedef struct datamunge_filter_CovarianceEllipseOptions {
  double level;              /**< Probability inside each ellipse. */
  double band_center;        /**< Optional vertical band centre (NaN for none). */
  double band_sd;            /**< Its standard deviation. */
  datamunge_text band_name;  /**< Legend name of the band. */
  bool connect_means;        /**< Join consecutive centres. */
  datamunge_text x_label;    /**< x-axis label. */
  datamunge_text y_label;    /**< y-axis label. */
  datamunge_text title;      /**< Plot title. */
} datamunge_filter_CovarianceEllipseOptions;

/** @brief Defaults: level 0.95, no band ("measurement"), no connecting line, "x", "y",
 *         "Covariance ellipses". */
DATAMUNGE_C_API datamunge_filter_CovarianceEllipseOptions datamunge_filter_CovarianceEllipseOptions_default(void);

/** @brief Probability ellipses of 2-D Gaussians (C++ plot_covariance_ellipses()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_covariance_ellipses: no ellipses", "...:
 *          level must lie in (0, 1)", "...: band_sd must be positive", "...: covariance must be
 *          positive semi-definite", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_covariance_ellipses(
    datamunge_plot_PlotBuilder* p, const datamunge_filter_CovarianceEllipse* ellipses, size_t n,
    const datamunge_filter_CovarianceEllipseOptions* options);

/** @brief Kalman gain K = P Hᵀ (H P Hᵀ + R)⁻¹ (C++ kalman_gain()).
 *  @param out Receives a library-allocated rows x cols matrix (row-major).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("kalman_gain: P does not match H", "filter
 *          plots: ..." shape, square and singularity errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_gain(datamunge_filter_Rows P, datamunge_filter_Rows H,
                                                             datamunge_filter_Rows R, double** out, size_t* rows,
                                                             size_t* cols);

/** @brief The two panels of the C++ plot_gain_traces() figure: every gain entry over time and each
 *         coordinate's filtered (and predicted) variance on a log scale.
 *  @param names,n_names Coordinate names (none: x0, x1, ...).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_gain_traces: one gain and state per step",
 *          "...: empty gain", "...: gains differ in shape", "...: one name per state coordinate",
 *          "...: variances must be positive", verb and tick errors), DATAMUNGE_OUT_OF_RANGE (a
 *          covariance lacks a coordinate), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_gain_traces(
    datamunge_plot_PlotBuilder* gain, datamunge_plot_PlotBuilder* variance, const datamunge_filter_Rows* gains,
    size_t n_gains, const datamunge_filter_KalmanStateView* filtered, size_t n_filtered,
    const datamunge_filter_KalmanStateView* predicted, size_t n_predicted, const datamunge_text* names,
    size_t n_names);

/** @brief One coordinate of every weighted particle (C++ particle_step()).
 *  @param particles,n The particles.
 *  @param coordinate Zero-based coordinate.
 *  @param values Receives @p n values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("particle_step: no update yet", "particle_step:
 *          missing coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_particle_step(const datamunge_cvec_f64* particles, size_t n,
                                                               size_t coordinate, double* values);

/** @brief One step's particles and weights (C++ `ParticleStep`). */
typedef struct datamunge_filter_ParticleStep {
  const double* values;  /**< One coordinate of each particle. */
  size_t n_values;       /**< Number of particles. */
  const double* weights; /**< Non-negative weights. */
  size_t n_weights;      /**< Number of weights. */
} datamunge_filter_ParticleStep;

/** @brief Options of datamunge_filter_plot_particle_filter() (C++ `ParticlePlotOptions`). */
typedef struct datamunge_filter_ParticlePlotOptions {
  const double* truth;           /**< Optional true value at each step. */
  size_t n_truth;                /**< Number of true values. */
  size_t max_drawn;              /**< Particles drawn per step. */
  double y_range[2];             /**< Optional cloud window (NaN for none). */
  const size_t* histogram_steps; /**< Steps whose weights are histogrammed (none: first, middle, last). */
  size_t n_histogram_steps;      /**< Number of histogram steps. */
  datamunge_text y_label;        /**< Name of the coordinate. */
} datamunge_filter_ParticlePlotOptions;

/** @brief Defaults: no truth, 100 drawn, no window, default histogram steps, "state". */
DATAMUNGE_C_API datamunge_filter_ParticlePlotOptions datamunge_filter_ParticlePlotOptions_default(void);

/** @brief The three panels of the C++ plot_particle_filter() figure: the particle cloud with the
 *         weighted mean, the effective sample size, and histograms of N·w.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_particle_filter: no steps", "...: no
 *          particles", "...: one true value per step", "...: the particle count must not change",
 *          "...: weights must be non-negative", "...: all weights are zero", "...: y_range must be
 *          increasing", "...: histogram step out of range", verb and tick errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_particle_filter(
    datamunge_plot_PlotBuilder* cloud, datamunge_plot_PlotBuilder* ess, datamunge_plot_PlotBuilder* weights,
    const datamunge_filter_ParticleStep* steps, size_t n_steps, const datamunge_filter_ParticlePlotOptions* options);

/** @brief One filter's states (C++ `FilterRun`). */
typedef struct datamunge_filter_FilterRun {
  datamunge_text name;                            /**< Legend name. */
  const datamunge_filter_KalmanStateView* states; /**< One state per step. */
  size_t n_states;                                /**< Number of states. */
} datamunge_filter_FilterRun;

/** @brief The two panels of the C++ plot_filter_comparison() figure: absolute error of one
 *         coordinate on a log scale and each filter's average NEES with its 95% consistency range.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_filter_comparison: no runs", "...: no steps",
 *          "...: every run needs one state per step", "...: missing coordinate", "...: variances must
 *          be positive", verb and tick errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_plot_filter_comparison(datamunge_plot_PlotBuilder* error,
                                                                        datamunge_plot_PlotBuilder* nees,
                                                                        const datamunge_filter_FilterRun* runs,
                                                                        size_t n_runs, const double* truth,
                                                                        size_t n_truth, size_t coordinate);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_FILTER_PLOTS_H */
