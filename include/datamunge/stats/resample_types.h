/** @file resample_types.h
 *  @brief Callback types of the resampling methods: sample statistics and symmetric kernels.
 *
 *  C++: datamunge/stats/resample_types.hpp (SampleStatistic, SymmetricKernel as std::function);
 *  C++ callers pass lambdas, which the wrappers adapt to these callbacks with base::guard().
 */
#ifndef DATAMUNGE_STATS_RESAMPLE_TYPES_H
#define DATAMUNGE_STATS_RESAMPLE_TYPES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A scalar statistic of a univariate sample (mean, median, ...), called on resamples.
 *  @param sample The (resampled) values.  @param n Their count.
 *  @param out Receives the statistic.  @param userdata The pointer given with the callback.
 *  @return DATAMUNGE_OK, or a failure (with datamunge_error()) that stops the caller. */
typedef datamunge_status (*datamunge_stats_SampleStatistic)(const double* sample, size_t n, double* out,
                                                            void* userdata);

/** @brief A symmetric kernel of fixed degree m (the building block of U- and V-statistics);
 *         its value must not depend on the order of the @p m arguments.
 *  @param args The m-tuple.  @param m The degree.  @param out Receives h(args).
 *  @param userdata The pointer given with the callback.
 *  @return DATAMUNGE_OK, or a failure that stops the caller. */
typedef datamunge_status (*datamunge_stats_SymmetricKernel)(const double* args, size_t m, double* out,
                                                            void* userdata);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RESAMPLE_TYPES_H */
