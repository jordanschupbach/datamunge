/** @file membership_plots.h
 *  @brief Soft-clustering graphics in C: membership-mixed point colours, a shaded membership
 *         scatter and stacked membership bars, written into plot builders.
 *
 *  A membership row holds one nonnegative value per cluster and sums to one (within 1e-6).
 *  Cluster k takes colour k of the class palette (datamunge_plot_class_palette(), recycled).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, plot verb
 *  errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/membership_plots.hpp (membership_color(), plot_membership_points(),
 *  plot_membership_bars()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_MEMBERSHIP_PLOTS_H
#define DATAMUNGE_STATS_MEMBERSHIP_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Membership-weighted mix of the class palette colours (channels rounded with lround,
 *         opaque).
 *  @param u Membership row.
 *  @param k Number of clusters (length of @p u).
 *  @param out Receives the colour.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("membership: empty row", "membership:
 *          values must be nonnegative", "membership: each row must sum to one"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_membership_color(const double* u, size_t k, datamunge_plot_RGB* out);

/** @brief Points coloured by their mixed membership colour, ringed in ink when the largest
 *         membership is below @p crisp, with optional centres and a legend of the pure cluster
 *         colours (plot_membership_points()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param x,nx Point x coordinates.  @param y,ny Point y coordinates.
 *  @param membership One membership row per point.  @param n_membership Number of rows.
 *  @param centers_x,ncx Centre x coordinates (none for no centres).
 *  @param centers_y,ncy Centre y coordinates.
 *  @param crisp Largest-membership cut-off for the ring.
 *  @param x_label X-axis label.  @param y_label Y-axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_membership_points: x, y and membership
 *          must match", "plot_membership_points: centre coordinates must match", row errors as
 *          datamunge_stats_membership_color()), verb errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_membership_points(
    datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y, size_t ny,
    const datamunge_cvec_f64* membership, size_t n_membership, const double* centers_x, size_t ncx,
    const double* centers_y, size_t ncy, double crisp, datamunge_text x_label, datamunge_text y_label);

/** @brief Stacked membership bars, one per observation, grouped by hard cluster (largest
 *         membership, first on ties) and sorted by decreasing largest membership within a group
 *         (stable) (plot_membership_bars()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param membership Membership rows.  @param n Number of rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_membership_bars: no rows",
 *          "plot_membership_bars: rows must have equal length", row errors), verb errors,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_membership_bars(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_cvec_f64* membership, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MEMBERSHIP_PLOTS_H */
