/** @file functional_pca_plots.h
 *  @brief Functional PCA figures in C: mean ± multiple of each mode, score scatter and
 *         reconstructions, written into plot builders.
 *
 *  The multi-panel figures take one builder per panel; the C++ wrapper lays them out in an
 *  RLayout.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/fda/functional_pca_plots.hpp (`plot_fpca_modes()`, `plot_fpca_scores()`,
 *  `plot_fpca_reconstruction()`).
 */
#ifndef DATAMUNGE_FDA_FUNCTIONAL_PCA_PLOTS_H
#define DATAMUNGE_FDA_FUNCTIONAL_PCA_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One panel per component: the mean curve and mean ± multiplier·sd·φ_k.
 *  @param panels One builder per component (phi.cols of them).
 *  @param n_panels Number of builders (must equal phi.cols).
 *  @param grid,m Evaluation grid.
 *  @param mean,n_mean Mean curve on the grid.
 *  @param phi Eigenfunctions, m rows by K columns.
 *  @param eigenvalues,n_eigenvalues At least K eigenvalues.
 *  @param explained,n_explained Explained fractions (empty, or at least K).
 *  @param multiplier Number of standard deviations.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fpca_modes: grid, mean and eigenfunctions
 *          disagree", "plot_fpca_modes: need one eigenvalue per component", "plot_fpca_modes: one
 *          explained fraction per component", "plot_fpca_modes: eigenvalues must be nonnegative",
 *          "plot_fpca_modes: one builder per component", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_plot_fpca_modes(datamunge_plot_PlotBuilder* panels, size_t n_panels,
                                                              const double* grid, size_t m, const double* mean,
                                                              size_t n_mean, datamunge_cmat_f64 phi,
                                                              const double* eigenvalues, size_t n_eigenvalues,
                                                              const double* explained, size_t n_explained,
                                                              double multiplier);

/** @brief Scatter of two score columns with a label beside each subject.
 *  @param p The plot to write into.
 *  @param scores Subjects by components.
 *  @param labels,n_labels One label per subject, or none (1, 2, ... are used).
 *  @param component_x,component_y Zero-based score columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fpca_scores: component out of range",
 *          "plot_fpca_scores: need at least two subjects", "plot_fpca_scores: one label per subject",
 *          verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_plot_fpca_scores(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 scores,
                                                               const datamunge_text* labels, size_t n_labels,
                                                               size_t component_x, size_t component_y);

/** @brief One panel per chosen subject: the observed curve and its truncated reconstructions.
 *  @param panels One builder per subject.
 *  @param n_panels Number of builders (must equal @p n_subjects).
 *  @param grid,m Evaluation grid.
 *  @param curves Subjects by grid points.
 *  @param mean,n_mean Mean curve.
 *  @param phi Eigenfunctions, m rows by K columns.
 *  @param scores Subjects by at least K components.
 *  @param subjects,n_subjects Zero-based subjects to draw.
 *  @param levels,n_levels Numbers of components to use (each at most K).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fpca_reconstruction: sizes disagree",
 *          "... need subjects and levels", "... subject out of range", "... level exceeds the
 *          components", "plot_fpca_reconstruction: one builder per subject", verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_plot_fpca_reconstruction(
    datamunge_plot_PlotBuilder* panels, size_t n_panels, const double* grid, size_t m, datamunge_cmat_f64 curves,
    const double* mean, size_t n_mean, datamunge_cmat_f64 phi, datamunge_cmat_f64 scores, const size_t* subjects,
    size_t n_subjects, const size_t* levels, size_t n_levels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_FUNCTIONAL_PCA_PLOTS_H */
