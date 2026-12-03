/** @file mixture_plots.h
 *  @brief Gaussian mixture figures in C: component ellipses, information-criterion curves and
 *         classification uncertainty, written into plot builders.
 *
 *  Matrices of responsibilities are strided views (rows = points, columns = components).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/stats/mixture_plots.hpp (`GaussianComponent2D`, `gaussian_ellipse()`,
 *  `plot_mixture_components()`, `ModelScore`, `plot_information_criterion()`,
 *  `classification_uncertainty()`, `plot_classification_uncertainty()`).
 */
#ifndef DATAMUNGE_STATS_MIXTURE_PLOTS_H
#define DATAMUNGE_STATS_MIXTURE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One bivariate Gaussian component (C++ `GaussianComponent2D`, layout-identical). */
typedef struct datamunge_stats_GaussianComponent2D {
  double weight; /**< Mixing weight. */
  double mean_x; /**< Mean of the first coordinate. */
  double mean_y; /**< Mean of the second coordinate. */
  double var_x;  /**< Variance of the first coordinate. */
  double cov_xy; /**< Covariance of the two coordinates. */
  double var_y;  /**< Variance of the second coordinate. */
} datamunge_stats_GaussianComponent2D;

/** @brief Closed outline of the region holding probability @p mass of a component (C++
 *         gaussian_ellipse()): segments + 1 points, the last equal to the first.
 *  @param c The component.  @param mass Probability in (0, 1).  @param segments At least 3.
 *  @param x Receives a library-allocated array of segments + 1 x values (datamunge_free).
 *  @param y Receives a library-allocated array of segments + 1 y values (datamunge_free).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gaussian_ellipse: mass must be in (0, 1)",
 *          "gaussian_ellipse: at least 3 segments", "gaussian_ellipse: covariance must be positive
 *          definite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gaussian_ellipse(const datamunge_stats_GaussianComponent2D* c,
                                                                  double mass, size_t segments, double** x,
                                                                  double** y);

/** @brief Points coloured by their most responsible component with each component's 50% and
 *         95% ellipses and mean (C++ plot_mixture_components()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param responsibilities Points x components.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_mixture_components: no components",
 *          "plot_mixture_components: x, y and responsibilities (rows x components) must match",
 *          gaussian_ellipse() errors); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mixture_components(
    datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y, size_t ny,
    const datamunge_stats_GaussianComponent2D* components, size_t n_components, datamunge_cmat_f64 responsibilities,
    datamunge_text x_label, datamunge_text y_label);

/** @brief One fitted model's criterion value (C++ `ModelScore`), borrowed. */
typedef struct datamunge_stats_ModelScore {
  datamunge_text family; /**< Line the model belongs to. */
  double size;           /**< Position on the x axis. */
  double score;          /**< Criterion value; non-finite scores are skipped. */
} datamunge_stats_ModelScore;

/** @brief Criterion against model size, one line per family, with the best model marked (C++
 *         plot_information_criterion()). Within a family the points are ordered by size with a
 *         stable sort (models of equal size keep their input order).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_information_criterion: no finite
 *          score"); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_information_criterion(datamunge_plot_PlotBuilder* p,
                                                                            const datamunge_stats_ModelScore* scores,
                                                                            size_t n, datamunge_text criterion,
                                                                            bool lower_is_better,
                                                                            datamunge_text size_label);

/** @brief 1 minus each row's largest responsibility (C++ classification_uncertainty()).
 *  @param responsibilities Points x components.
 *  @param out Receives one value per row.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_stats_classification_uncertainty(datamunge_cmat_f64 responsibilities,
                                                                            double* out);

/** @brief Points sized by classification uncertainty, with halos above @p threshold (C++
 *         plot_classification_uncertainty()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_classification_uncertainty: need at
 *          least two components", "plot_classification_uncertainty: x, y and responsibilities must
 *          match"); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_classification_uncertainty(
    datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y, size_t ny,
    datamunge_cmat_f64 responsibilities, double threshold, datamunge_text x_label, datamunge_text y_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MIXTURE_PLOTS_H */
