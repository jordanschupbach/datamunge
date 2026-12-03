/** @file model_plot_helpers.h
 *  @brief Private: numeric and plot-building helpers shared by the model-figure sources
 *         (least squares, small inverses, quadratic forms, ellipses, label placement, bar and
 *         row-label layers).
 *
 *  C++: src/datamunge/stats/model_plot_helpers.hpp (datamunge::stats::plot_detail) wraps this
 *  API; its DataFrame/formula helpers (present_values, predictor_columns, reference_grid) stay
 *  C++. Not installed; include with a path relative to src/datamunge/stats/. Matrices are arrays
 *  of row views (datamunge_cvec_f64) on input and row-major arrays on output.
 */
#ifndef DATAMUNGE_STATS_DETAIL_MODEL_PLOT_HELPERS_H
#define DATAMUNGE_STATS_DETAIL_MODEL_PLOT_HELPERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Model-figure blue (37, 99, 235). */
#define DATAMUNGE_STATS_PLOT_BLUE {37, 99, 235, 1.0}
/** @brief Translucent point blue (37, 99, 235, 0.6). */
#define DATAMUNGE_STATS_PLOT_POINT {37, 99, 235, 0.6}
/** @brief Reference red (220, 38, 38). */
#define DATAMUNGE_STATS_PLOT_RED {220, 38, 38, 1.0}
/** @brief Neutral grey (107, 114, 128). */
#define DATAMUNGE_STATS_PLOT_GREY {107, 114, 128, 1.0}
/** @brief Light translucent grey (156, 163, 175, 0.8). */
#define DATAMUNGE_STATS_PLOT_LIGHT {156, 163, 175, 0.8}
/** @brief Label ink (17, 24, 39). */
#define DATAMUNGE_STATS_PLOT_INK {17, 24, 39, 1.0}

/** @brief Least-squares fit by modified Gram-Schmidt QR; aliased columns get coefficient zero.
 *  @param x n design rows of p = (n ? x[0].size : 0) values (longer rows are read up to p).
 *  @param n Number of rows.
 *  @param y Response (ny >= n).
 *  @param ny Its length.
 *  @param coefficients Receives p coefficients.
 *  @param residuals Receives ny values: y minus the fit for the first n, y itself after.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("least_squares: rows shorter than the first
 *          or response shorter than the design") or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_least_squares(const datamunge_cvec_f64* x, size_t n, const double* y,
                                                      size_t ny, double* coefficients, double* residuals);

/** @brief Inverse of a small symmetric positive-definite matrix by Gauss-Jordan elimination with
 *         partial pivoting.
 *  @param a p rows of at least p values.
 *  @param p Order.
 *  @param who Caller name for the message.
 *  @param out Receives the p x p inverse, row-major.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("<who>: singular information matrix" when a
 *          pivot is below 1e-12 in magnitude; "inverse: rows shorter than the order"),
 *          DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_inverse(const datamunge_cvec_f64* a, size_t p, const char* who, double* out);

/** @brief X'X of n design rows of p = (n ? x[0].size : 0) values.
 *  @param out Receives p x p values, row-major.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("crossprod: rows shorter than the first"). */
datamunge_status datamunge_stats_detail_crossprod(const datamunge_cvec_f64* x, size_t n, double* out);

/** @brief Quadratic form v'Av.
 *  @param a n rows of at least n values (precondition).
 *  @param v The vector.
 *  @param n Its length.
 *  @return The sum over i, j of v[i] a[i][j] v[j], in row order. */
double datamunge_stats_detail_quad(const datamunge_cvec_f64* a, const double* v, size_t n);

/** @brief Mean of the finite values (NaN when there are none). */
double datamunge_stats_detail_finite_mean(const double* v, size_t n);

/** @brief Points of the ellipse {c + A u : |u| = r} for a 2 x 2 symmetric positive semidefinite
 *         matrix with A A' = [[s11, s12], [s12, s22]]; a singular matrix gives a segment.
 *  @param n Number of steps; n + 1 points are written (none when n < 0).
 *  @param x Receives the x coordinates (room for n + 1).
 *  @param y Receives the y coordinates (room for n + 1).
 *  @return The number of points written. */
size_t datamunge_stats_detail_ellipse_points(double cx, double cy, double s11, double s12, double s22, double r,
                                             int n, double* x, double* y);

/** @brief @p n evenly spaced values from @p a to @p b (n == 1: just @p a). */
void datamunge_stats_detail_linspace(double a, double b, size_t n, double* out);

/** @brief Columns for a grid of @p panels: up to three, and two for four. */
size_t datamunge_stats_detail_grid_cols(size_t panels);

/** @brief Horizontal offset that keeps a label beside its point: 0.035 times the x range (at
 *         least 1e-12), 0 for no points. */
double datamunge_stats_detail_label_offset(const double* x, size_t n);

/** @brief Pushes overlapping label positions apart vertically (labels about @p w wide and @p h
 *         high), at most 100 sweeps.
 *  @param x n label x positions.
 *  @param y Label y positions, adjusted in place (ny >= n).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("spread_labels: fewer y than x positions"). */
datamunge_status datamunge_stats_detail_spread_labels(const double* x, size_t n, double* y, size_t ny, double w,
                                                      double h);

/** @brief Distinct labels in byte order.
 *  @param labels The labels.
 *  @param n Their number.
 *  @param order Receives the index of the first occurrence of each distinct label, in sorted
 *         order (room for n).
 *  @param count Receives the number of distinct labels.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_sorted_levels(const datamunge_text* labels, size_t n, size_t* order,
                                                      size_t* count);

/** @brief Widens the left margin so row labels drawn with label_rows() are not clipped: when
 *         max(90, 6.5 * longest label in UTF-8 characters + 40) exceeds 90, sets the margins to
 *         (that, 24, subtitle ? 96 : 72, 84).
 *  @return DATAMUNGE_OK. */
datamunge_status datamunge_stats_detail_fit_row_labels(datamunge_plot_PlotBuilder* p, const datamunge_text* labels,
                                                       size_t n, bool subtitle);

/** @brief Horizontal bars from zero at y = 0, 1, ... (height 0.7), one filled polygon each.
 *  @param colors Colours, recycled.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("hbars: colors must not be empty" when
 *          there are bars), DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_hbars(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                              const datamunge_plot_RGB* colors, size_t ncolors);

/** @brief y ticks at 0..n-1 with the given labels, and y limits (-0.7, n - 0.3).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_label_rows(datamunge_plot_PlotBuilder* p, const datamunge_text* labels,
                                                   size_t n);

/** @brief Labels the points whose |y| (or y when one-sided) exceeds @p cut: at most @p most of
 *         them, largest first (ties in input order), in ink at font size 10, offset by
 *         datamunge_stats_detail_label_offset(x).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("label_beyond: a labelled point has no x or
 *          label") or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_stats_detail_label_beyond(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                     const double* y, size_t ny, double cut,
                                                     const datamunge_text* labels, size_t nlabels, bool two_sided,
                                                     size_t most);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_MODEL_PLOT_HELPERS_H */
