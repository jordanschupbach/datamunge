/** @file layer_monitor_plots.h
 *  @brief Per-layer training monitors in C, written into plot builders: gradient norms and
 *         update-to-weight ratios on a log10 axis, and per-layer value histograms.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb and log-axis errors pass through.
 *
 *  C++: datamunge/stats/layer_monitor_plots.hpp (`plot_gradient_flow()`, `plot_update_ratios()`,
 *  `plot_layer_histograms()`; the RLayout of the histograms is assembled in C++).
 */
#ifndef DATAMUNGE_STATS_LAYER_MONITOR_PLOTS_H
#define DATAMUNGE_STATS_LAYER_MONITOR_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One positive quantity per recorded step for one layer (C++ `LayerTrace`), borrowed. */
typedef struct datamunge_stats_LayerTrace {
  datamunge_text name;  /**< Layer name. */
  const double* values; /**< Value at each recorded step. */
  size_t n_values;      /**< Number of values. */
} datamunge_stats_LayerTrace;

/** @brief Values of every layer at one moment of training (C++ `LayerSnapshot`), borrowed. */
typedef struct datamunge_stats_LayerSnapshot {
  datamunge_text label;             /**< Moment, e.g. "step 0". */
  const datamunge_cvec_f64* layers; /**< One value list per layer. */
  size_t n_layers;                  /**< Number of value lists. */
} datamunge_stats_LayerSnapshot;

/** @brief Per-layer gradient norms against the step on a log10 axis (C++ plot_gradient_flow()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param steps Recorded step numbers.  @param n_steps Their number.
 *  @param layers Layers in input-to-output order.  @param n_layers Their number.
 *  @param title Plot title.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_gradient_flow: no layers", "...: one
 *          value per step", "...: values must be positive and finite"); DATAMUNGE_NO_MEMORY;
 *          verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gradient_flow(datamunge_plot_PlotBuilder* p, const double* steps,
                                                                    size_t n_steps,
                                                                    const datamunge_stats_LayerTrace* layers,
                                                                    size_t n_layers, datamunge_text title);

/** @brief Per-layer update-to-weight ratios against the step on a log10 axis, with a reference
 *         line when @p reference > 0 (C++ plot_update_ratios()).
 *  @return As datamunge_stats_plot_gradient_flow() with "plot_update_ratios" in the messages;
 *          log10_ticks errors for a non-finite reference. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_update_ratios(datamunge_plot_PlotBuilder* p, const double* steps,
                                                                    size_t n_steps,
                                                                    const datamunge_stats_LayerTrace* layers,
                                                                    size_t n_layers, double reference,
                                                                    datamunge_text title);

/** @brief One density-histogram panel per layer with every snapshot overlaid (C++
 *         plot_layer_histograms()); everything is validated before any panel is written.
 *  @param panels @p n_names builders, one per layer.
 *  @param names Layer names.  @param n_names Their number.
 *  @param snapshots Snapshots.  @param n_snapshots Their number.
 *  @param units Units per layer for activations, or NULL / 0 for weights.  @param n_units Count.
 *  @param bins Histogram bins per panel.
 *  @param value_label x-axis label.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_layer_histograms: need layers and
 *          snapshots", "...: bins must be positive", "...: one unit count per layer", "...: one
 *          value list per layer in every snapshot", "...: empty value list", "...: values are not
 *          samples × units", "...: values must be finite"); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_layer_histograms(
    datamunge_plot_PlotBuilder* const* panels, const datamunge_text* names, size_t n_names,
    const datamunge_stats_LayerSnapshot* snapshots, size_t n_snapshots, const size_t* units, size_t n_units,
    size_t bins, datamunge_text value_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LAYER_MONITOR_PLOTS_H */
