/** @file consensus_plots.h
 *  @brief Consensus clustering summaries in C: average-linkage ordering, the consensus CDF and
 *         its area, the relative change in area, the proportion of ambiguous pairs (PAC), and
 *         the consensus heatmap, CDF and delta-area plots written into plot builders.
 *
 *  Consensus matrices are strided views (square, entries in [0, 1]; NaN counts as 0 in the
 *  ordering and is skipped by the CDF and PAC).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb and heatmap errors pass through.
 *
 *  C++: datamunge/stats/consensus_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_CONSENSUS_PLOTS_H
#define DATAMUNGE_STATS_CONSENSUS_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Leaf order of average-linkage clustering on 1 - consensus (C++ consensus_order()).
 *  @param consensus Square matrix.
 *  @param order Receives the n observation indices.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("consensus_order: consensus must be nonempty
 *          and square"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_order(datamunge_cmat_f64 consensus, size_t* order);

/** @brief Empirical CDF of the finite upper-triangle consensus values (C++ consensus_cdf()).
 *  @param x Receives the library-allocated distinct values, increasing (datamunge_free).
 *  @param y Receives the library-allocated share of values at or below each (datamunge_free).
 *  @param n Receives the number of distinct values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("consensus_cdf: consensus must be square",
 *          "consensus_cdf: no finite off-diagonal value"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_cdf(datamunge_cmat_f64 consensus, double** x, double** y,
                                                               size_t* n);

/** @brief Exact area under the consensus CDF step function (C++ consensus_cdf_area()).
 *  @return As datamunge_stats_consensus_cdf(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_cdf_area(datamunge_cmat_f64 consensus, double* out);

/** @brief Relative change in CDF area against the best area so far (C++ consensus_delta_area()).
 *  @param areas Areas in cluster-count order.  @param n Their number.
 *  @param out Receives n values (the first is the first area).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("consensus_delta_area: no areas"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_consensus_delta_area(const double* areas, size_t n, double* out);

/** @brief Share of finite upper-triangle values strictly between @p lower and @p upper (C++
 *         proportion_ambiguous()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("proportion_ambiguous: lower must be below
 *          upper", "proportion_ambiguous: consensus must be square", "proportion_ambiguous: no
 *          finite off-diagonal value"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_proportion_ambiguous(datamunge_cmat_f64 consensus, double lower,
                                                                      double upper, double* out);

/** @brief Consensus heatmap in consensus_order() (C++ plot_consensus_matrix()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param names One name per observation, or NULL / 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_consensus_matrix: one name per
 *          observation", consensus_order() and proportion_ambiguous() errors);
 *          DATAMUNGE_NO_MEMORY; heatmap errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_consensus_matrix(datamunge_plot_PlotBuilder* p,
                                                                       datamunge_cmat_f64 consensus,
                                                                       datamunge_text title, const datamunge_text* names,
                                                                       size_t n_names);

/** @brief Consensus CDF step lines, one per cluster count, labelled with the PAC (C++
 *         plot_consensus_cdf()).
 *  @param clusters Cluster counts.  @param n_clusters Their number.
 *  @param consensus One matrix per cluster count.  @param n_consensus Their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_consensus_cdf: one consensus matrix per
 *          cluster count", consensus_cdf() and proportion_ambiguous() errors);
 *          DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_consensus_cdf(datamunge_plot_PlotBuilder* p, const size_t* clusters,
                                                                    size_t n_clusters,
                                                                    const datamunge_cmat_f64* consensus,
                                                                    size_t n_consensus);

/** @brief Relative change in CDF area against K with the stopping point marked (C++
 *         plot_consensus_delta_area()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_consensus_delta_area: one consensus
 *          matrix per cluster count", consensus_cdf() errors); DATAMUNGE_NO_MEMORY; verb
 *          errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_consensus_delta_area(datamunge_plot_PlotBuilder* p,
                                                                           const size_t* clusters, size_t n_clusters,
                                                                           const datamunge_cmat_f64* consensus,
                                                                           size_t n_consensus);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONSENSUS_PLOTS_H */
