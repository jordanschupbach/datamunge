/** @file embedding_diagnostics.h
 *  @brief Reproducible Swiss-roll embedding fixture and numeric embedding diagnostics.
 *
 *  C++: datamunge/stats/embedding_diagnostics.hpp wraps this API (DataFrame assembly stays C++).
 */
#ifndef DATAMUNGE_STATS_EMBEDDING_DIAGNOSTICS_H
#define DATAMUNGE_STATS_EMBEDDING_DIAGNOSTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Noiseless Swiss roll: per row two uniform01 draws u1, u2 from MT19937-64(seed),
 *         t = 1.5 pi (1 + 2 u1), height = 21 u2, x = t cos t, y = height, z = t sin t.
 *  @param n Rows, in [1, 2000].
 *  @param seed Engine seed.
 *  @param x Receives n values (likewise y, z, t, height).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a bad n. */
DATAMUNGE_C_API datamunge_status datamunge_stats_embedding_swiss_roll(size_t n, uint64_t seed, double* x, double* y,
                                                                      double* z, double* t, double* height);

/** @brief Mean Euclidean distance of same-label and different-label pairs.
 *  @param coordinates n x d embedding (finite).
 *  @param labels n labels.
 *  @param nlabels Number of labels (must equal n).
 *  @param out Receives within mean, between mean (NaN when no pairs), within pairs, between pairs.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a shape mismatch or non-finite coordinates,
 *          DATAMUNGE_LENGTH_ERROR for more than 2000 rows. */
DATAMUNGE_C_API datamunge_status datamunge_stats_embedding_group_distances(datamunge_cmat_f64 coordinates,
                                                                           const datamunge_text* labels,
                                                                           size_t nlabels, double out[4]);

/** @brief |Pearson correlation| accumulated in long double (NaN for fewer than two points or a
 *         constant vector).
 *  @param a First vector.
 *  @param na Its length.
 *  @param b Second vector.
 *  @param nb Its length (must equal na).
 *  @param out Receives the value.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a size mismatch or non-finite values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_embedding_abs_correlation(const double* a, size_t na,
                                                                           const double* b, size_t nb, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EMBEDDING_DIAGNOSTICS_H */
