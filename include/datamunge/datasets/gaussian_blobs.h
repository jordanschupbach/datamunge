/** @file gaussian_blobs.h
 *  @brief Native labelled spherical Gaussian clouds. C++: datamunge/datasets/gaussian_blobs.hpp. */
#ifndef DATAMUNGE_DATASETS_GAUSSIAN_BLOBS_H
#define DATAMUNGE_DATASETS_GAUSSIAN_BLOBS_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Owned row-major coordinates and matching zero-based centre labels. */
typedef struct datamunge_datasets_GaussianBlobs {
  datamunge_mat_f64 features; /**< Rows grouped by centre, then draw order. */
  datamunge_vec_i32 labels;   /**< Centre index for each row. */
} datamunge_datasets_GaussianBlobs;

/** @brief Release the owned arrays and reset the result. NULL is allowed.
 *  @param result Owning result or a zero-initialized result. */
DATAMUNGE_C_API void datamunge_datasets_GaussianBlobs_free(datamunge_datasets_GaussianBlobs* result);

/** @brief Generate equally sized spherical Gaussian clouds in centre order.
 *
 *  Standard deviation zero repeats each centre without consuming draws.
 *  Positive standard deviations use MT19937-64 and datamunge's normal sampler.
 *  @param centres Array of borrowed, possibly strided centre vectors of equal
 *                 positive dimension. NULL is allowed when count is zero.
 *  @param count Number of centres.
 *  @param rows_per_centre Number of rows from each centre.
 *  @param sd Finite nonnegative standard deviation in each coordinate.
 *  @param seed Engine seed.
 *  @param out Receives ownership of the features and labels, or an empty result on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid centres or deviation,
 *          DATAMUNGE_LENGTH_ERROR for size overflow, DATAMUNGE_OVERFLOW for
 *          nonfinite results, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double origin[] = {0, 0};
 *  datamunge_cvec_f64 center = datamunge_cvec_f64_of(origin, 2);
 *  datamunge_datasets_GaussianBlobs blobs = {0};
 *  if (datamunge_datasets_gaussian_blobs(&center, 1, 60, 0.6, 5, &blobs) == DATAMUNGE_OK)
 *    datamunge_datasets_GaussianBlobs_free(&blobs);
 *  @endcode
 *  @see datamunge_datasets_GaussianBlobs_free() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_gaussian_blobs(
    const datamunge_cvec_f64* centres, size_t count, size_t rows_per_centre,
    double sd, uint64_t seed, datamunge_datasets_GaussianBlobs* out);

/** @brief Produce a zero-mean offset with the supplied standard deviation.
 *  @param context Borrowed draw state.
 *  @param sd Positive standard deviation.
 *  @param value Receives a finite offset on success.
 *  @return DATAMUNGE_OK or a callback error. */
typedef datamunge_status (*datamunge_datasets_GaussianDraw)(void* context, double sd, double* value);

/** @brief Generate Gaussian clouds using an explicitly supplied distribution mapping.
 *  @param centres Array of equal-length strided centres.
 *  @param count Number of centres.
 *  @param rows_per_centre Rows from each centre.
 *  @param sd Finite nonnegative standard deviation.
 *  @param draw Sampler called in centre, row, coordinate order. May be NULL for zero deviation.
 *  @param context Borrowed state passed to the sampler.
 *  @param out Receives the owned result, or an empty result on failure.
 *  @return The statuses of datamunge_datasets_gaussian_blobs() or a callback error.
 *  @par Example
 *  @code
 *  const double point[] = {1, 3};
 *  datamunge_cvec_f64 center = datamunge_cvec_f64_of(point, 2);
 *  datamunge_datasets_GaussianBlobs repeated = {0};
 *  if (datamunge_datasets_gaussian_blobs_with_draws(&center, 1, 2, 0, NULL, NULL,
 *                                                  &repeated) == DATAMUNGE_OK)
 *    datamunge_datasets_GaussianBlobs_free(&repeated);
 *  @endcode
 *  @see datamunge_datasets_gaussian_blobs() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_gaussian_blobs_with_draws(
    const datamunge_cvec_f64* centres, size_t count, size_t rows_per_centre, double sd,
    datamunge_datasets_GaussianDraw draw, void* context, datamunge_datasets_GaussianBlobs* out);

DATAMUNGE_C_END
#endif
