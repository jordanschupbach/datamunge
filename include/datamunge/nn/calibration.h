/** @file calibration.h
 *  @brief Inverse-temperature fitting and top-label reliability. C++: calibration.hpp.
 *  Inputs and outputs are naturally aligned, disjoint packed buffers.
 *  @par Reference
 *  Guo et al. (2017), On Calibration of Modern Neural Networks,
 *  https://proceedings.mlr.press/v70/guo17a.html . */
#ifndef DATAMUNGE_NN_CALIBRATION_H
#define DATAMUNGE_NN_CALIBRATION_H

#include <datamunge/base/status.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit the inverse temperature minimizing validation cross entropy.
 *  Uses 48 bisections of the monotone slope when the minimum is inside the bracket.
 *  A flat objective returns the smaller of one and the upper bound.
 *  @param logits Packed row-major Float64 scores with rows times classes elements.
 *  @param labels Packed Int64 targets. Each target is in [0, classes).
 *  @param rows Positive number of observations.
 *  @param classes Classes per observation, at least two.
 *  @param upper Positive finite upper bound for the inverse temperature.
 *  @param out Receives the fitted inverse temperature on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid scores, labels, or
 *          bounds, DATAMUNGE_RUNTIME_ERROR for centering or derivative overflow,
 *          DATAMUNGE_OVERFLOW for unrepresentable extents, or a workspace or scheduler error.
 *  @par Example
 *  @code{.c}
 *  const double scores[] = {2, 0, 2, 0, 2, 0, 2, 0};
 *  const int64_t targets[] = {0, 0, 0, 1};
 *  double inverse_temperature;
 *  datamunge_nn_fit_inverse_temperature(scores, targets, 4, 2, 4, &inverse_temperature);
 *  @endcode
 *  @see datamunge_nn_top_label_reliability() */
DATAMUNGE_C_API datamunge_status datamunge_nn_fit_inverse_temperature(
    const double* logits, const int64_t* labels, int64_t rows, int64_t classes, double upper, double* out);

/** @brief Compute equal-width top-label reliability bins and expected calibration error.
 *  Winning ties choose the first class. Bin assignment is floor(bin_count times confidence),
 *  with confidence one assigned to the final bin. Empty bins are zeroed.
 *  @param probabilities Packed row-major Float64 probabilities. Values are finite,
 *                       in [0, 1], and each row sums to one within 1e-6.
 *  @param labels Packed Int64 targets. Each target is in [0, classes).
 *  @param rows Positive number of observations.
 *  @param classes Classes per observation, at least two.
 *  @param bin_count Positive number of bins.
 *  @param bins Writable Float64 array of bin_count rows containing count, mean confidence, and accuracy.
 *  @param predictions Writable Int64 array of rows predicted class indices.
 *  @param ece Receives the count-weighted absolute calibration gap on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *          If a later row is invalid, bins and predictions may contain partial results.
 *  @par Example
 *  @code{.c}
 *  const double probabilities[] = {0.75, 0.25, 0.25, 0.75};
 *  const int64_t labels[] = {0, 1};
 *  double bins[6], ece;
 *  int64_t predictions[2];
 *  datamunge_nn_top_label_reliability(probabilities, labels, 2, 2, 2, bins, predictions, &ece);
 *  @endcode
 *  @see datamunge_nn_fit_inverse_temperature() */
DATAMUNGE_C_API datamunge_status datamunge_nn_top_label_reliability(
    const double* probabilities, const int64_t* labels, int64_t rows, int64_t classes,
    int64_t bin_count, double* bins, int64_t* predictions, double* ece);

DATAMUNGE_C_END
#endif
