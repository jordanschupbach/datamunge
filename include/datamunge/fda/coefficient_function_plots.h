/** @file coefficient_function_plots.h
 *  @brief Bootstrap pointwise bands for a fitted coefficient function and its plot, in C.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors and fatal callback failures pass through.
 *
 *  C++: datamunge/fda/coefficient_function_plots.hpp (`FunctionBand`,
 *  `bootstrap_function_band()`, `plot_coefficient_function()`).
 */
#ifndef DATAMUNGE_FDA_COEFFICIENT_FUNCTION_PLOTS_H
#define DATAMUNGE_FDA_COEFFICIENT_FUNCTION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A pointwise band (C++ `FunctionBand`); the arrays are library-allocated. */
typedef struct datamunge_fda_FunctionBand {
  double* lower;     /**< Lower band edge at each evaluation point. */
  double* upper;     /**< Upper band edge. */
  size_t n;          /**< Number of evaluation points. */
  double level;      /**< Nominal pointwise coverage. */
  size_t replicates; /**< Bootstrap refits that succeeded and were used. */
  size_t failures;   /**< Refits that failed and were skipped. */
} datamunge_fda_FunctionBand;

/** @brief Releases the arrays of @p band and empties it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_fda_FunctionBand_free(datamunge_fda_FunctionBand* band);

/** @brief Refits the model on a bootstrap resample.
 *  @param user The caller's pointer.
 *  @param rows The resampled subject indices.
 *  @param n Number of indices.
 *  @param values Receives the refitted function's values (callee-owned, valid until the next call).
 *  @param m Receives the number of values.
 *  @param failed Set to true to skip this refit (counted as a failure).
 *  @return DATAMUNGE_OK (refit done or skipped), or a failure that stops the bootstrap. */
typedef datamunge_status (*datamunge_fda_Refit)(void* user, const size_t* rows, size_t n, const double** values,
                                                size_t* m, bool* failed);

/** @brief Percentile bootstrap pointwise band: resamples subjects with SplitMix64(seed) (row =
 *         next % n), refits, and takes the (1 ± level)/2 linear-interpolation quantiles of each point.
 *  @param out Receives the band; release it with datamunge_fda_FunctionBand_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("bootstrap_function_band: need at least two
 *          subjects", "... need at least 10 replicates", "... level must be in (0, 1)", "... refits
 *          differ in length", "... fewer than 10 refits succeeded"), DATAMUNGE_NO_MEMORY, or the
 *          callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_fda_bootstrap_function_band(size_t n, datamunge_fda_Refit refit, void* user,
                                                                      size_t replicates, double level, uint64_t seed,
                                                                      datamunge_fda_FunctionBand* out);

/** @brief Draws an estimated coefficient function with its optional band, the zero line and an
 *         optional true function (C++ plot_coefficient_function()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param t,m Evaluation points.
 *  @param estimate,n_estimate Estimate at each point.
 *  @param lower,n_lower,upper,n_upper The band (both empty for none).
 *  @param level Band coverage (for the legend).
 *  @param truth,n_truth Optional true function (empty for none).
 *  @param title The plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_coefficient_function: need at least two
 *          points and one estimate per point", "... band length differs", "... truth length
 *          differs", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_plot_coefficient_function(
    datamunge_plot_PlotBuilder* p, const double* t, size_t m, const double* estimate, size_t n_estimate,
    const double* lower, size_t n_lower, const double* upper, size_t n_upper, double level, const double* truth,
    size_t n_truth, datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_COEFFICIENT_FUNCTION_PLOTS_H */
