/** @file source_separation_plots.h
 *  @brief Blind source separation figures in C: mixing-matrix and separation heatmaps, the
 *         separation (correlation) matrix and Amari index, stacked signal traces, and the
 *         sources / mixtures / recovered comparison, written into plot builders.
 *
 *  Matrices are strided views (rows = samples or signals, columns = sources or components).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb and heatmap errors pass through.
 *
 *  C++: datamunge/stats/source_separation_plots.hpp (the RLayout of plot_source_separation() is
 *  assembled in C++).
 */
#ifndef DATAMUNGE_STATS_SOURCE_SEPARATION_PLOTS_H
#define DATAMUNGE_STATS_SOURCE_SEPARATION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Annotated diverging heatmap of a mixing matrix (C++ plot_mixing_matrix()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param mixing Signals x sources.
 *  @param signal_names Row labels, or NULL / 0 for x1, x2, ....
 *  @param source_names Column labels, or NULL / 0 for s1, s2, ....
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_mixing_matrix: empty matrix",
 *          "plot_mixing_matrix: label count differs from the matrix", colour-scale errors);
 *          DATAMUNGE_NO_MEMORY; heatmap errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mixing_matrix(datamunge_plot_PlotBuilder* p,
                                                                    datamunge_cmat_f64 mixing,
                                                                    const datamunge_text* signal_names,
                                                                    size_t n_signal_names,
                                                                    const datamunge_text* source_names,
                                                                    size_t n_source_names, datamunge_text title);

/** @brief Pearson correlation of every true source with every recovered component (C++
 *         separation_matrix()); 0 where either column is constant.
 *  @param truth Samples x sources.  @param recovered Samples x components.
 *  @param out Receives sources x components values, row-major.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("separation_matrix: row counts differ",
 *          "separation_matrix: need at least two rows"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_separation_matrix(datamunge_cmat_f64 truth,
                                                                   datamunge_cmat_f64 recovered, double* out);

/** @brief Amari performance index of a square matrix (C++ amari_index()): 0 for a scaled
 *         permutation.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("amari_index: need a square matrix with k >=
 *          2", "amari_index: zero row", "amari_index: zero column"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_amari_index(datamunge_cmat_f64 P, double* out);

/** @brief Heatmap of separation_matrix() with the Amari index and matched |r| (C++
 *         plot_separation_matrix()).
 *  @return DATAMUNGE_OK; separation_matrix() and amari_index() errors; DATAMUNGE_NO_MEMORY;
 *          heatmap errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_separation_matrix(datamunge_plot_PlotBuilder* p,
                                                                        datamunge_cmat_f64 truth,
                                                                        datamunge_cmat_f64 recovered,
                                                                        datamunge_text title);

/** @brief Signals stacked vertically, each centred on its mean, the first on top (C++
 *         plot_signal_stack()).
 *  @param time One time per row of @p signals.
 *  @param names One name per signal, or NULL / 0 for 1, 2, ....
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_signal_stack: one time per row",
 *          "plot_signal_stack: one name per signal"); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_signal_stack(datamunge_plot_PlotBuilder* p, const double* time,
                                                                   size_t n_time, datamunge_cmat_f64 signals,
                                                                   const datamunge_text* names, size_t n_names,
                                                                   datamunge_text title);

/** @brief The panels of plot_source_separation(): true sources (when @p sources has rows),
 *         observed mixtures and the recovered components (matched to the sources by |r|, with
 *         their sign, mean and scale, or standardised), each showing the first @p max_samples
 *         rows.
 *  @param panels Three builders when sources.rows > 0, otherwise two.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_source_separation: row counts differ",
 *          "plot_source_separation: source and component counts differ", separation_matrix()
 *          errors); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_source_separation(datamunge_plot_PlotBuilder* const* panels,
                                                                        const double* time, size_t n_time,
                                                                        datamunge_cmat_f64 sources,
                                                                        datamunge_cmat_f64 mixtures,
                                                                        datamunge_cmat_f64 recovered,
                                                                        size_t max_samples);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SOURCE_SEPARATION_PLOTS_H */
