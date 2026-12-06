/** @file generators.h
 *  @brief Owned numeric samples for synthetic regression and classification benchmarks.
 *  C++: datamunge/datasets/generators.hpp. */
#ifndef DATAMUNGE_DATASETS_GENERATORS_H
#define DATAMUNGE_DATASETS_GENERATORS_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Choice of native pseudorandom engine for a Swiss roll. */
typedef enum datamunge_datasets_SwissRollEngine {
  DATAMUNGE_DATASETS_SWISS_ROLL_XOSHIRO,  /**< Xoshiro256** with library samplers. */
  DATAMUNGE_DATASETS_SWISS_ROLL_MT19937   /**< MT19937-64 with library samplers. */
} datamunge_datasets_SwissRollEngine;

/** @brief Generate coordinates and intrinsic parameters of a Swiss roll.
 *  @param n Number of points, including zero.
 *  @param noise Nonnegative coordinate noise standard deviation.
 *  @param seed Xoshiro256** seed.
 *  @param out Receives a column-major matrix with columns x, y, z, t, height and
 *             arc_length. Release out->data with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid noise or output,
 *          DATAMUNGE_LENGTH_ERROR for size overflow, DATAMUNGE_OVERFLOW for a
 *          nonfinite noise draw, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_mat_f64 roll = {0};
 *  if (datamunge_datasets_swiss_roll(4, 0.0, 7, &roll) == DATAMUNGE_OK)
 *    datamunge_free(roll.data);
 *  @endcode
 *  @par References
 *  - Roweis and Saul (2000), Science 290, 2323–2326, doi:10.1126/science.290.5500.2323.
 *  @see datamunge_datasets_swiss_roll_engine() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_swiss_roll(
    size_t n, double noise, uint64_t seed, datamunge_mat_f64* out);

/** @brief Generate a Swiss roll with an explicit native random engine.
 *  @param n Number of points.
 *  @param noise Finite nonnegative coordinate noise standard deviation.
 *  @param seed Engine seed.
 *  @param engine Native engine. Both use datamunge's portable uniform and normal mappings.
 *  @param out Receives the owned column-major matrix described by datamunge_datasets_swiss_roll().
 *  @return The statuses of datamunge_datasets_swiss_roll(), with DATAMUNGE_INVALID_ARGUMENT
 *          also covering unknown engines and nonfinite noise.
 *  @par Example
 *  @code
 *  datamunge_mat_f64 roll = {0};
 *  if (datamunge_datasets_swiss_roll_engine(4, 0.0, 7, DATAMUNGE_DATASETS_SWISS_ROLL_MT19937,
 *                                             &roll) == DATAMUNGE_OK)
 *    datamunge_free(roll.data);
 *  @endcode
 *  @see datamunge_datasets_swiss_roll() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_swiss_roll_engine(
    size_t n, double noise, uint64_t seed, datamunge_datasets_SwissRollEngine engine, datamunge_mat_f64* out);

/** @brief Owned predictors and class labels from a two-class benchmark. */
typedef struct datamunge_datasets_ClassificationSample {
  datamunge_mat_f64 features; /**< Column-major predictors, with rows in draw order. */
  datamunge_vec_u8 labels;    /**< Class per row, encoded as 1 or 2. */
} datamunge_datasets_ClassificationSample;

/** @brief Release both buffers and reset a sample. NULL is allowed.
 *  @param sample Owning sample or a zero-initialized sample. */
DATAMUNGE_C_API void datamunge_datasets_ClassificationSample_free(datamunge_datasets_ClassificationSample* sample);

/** @brief Generate the twonorm benchmark with opposite class means and unit variance.
 *  @param n Number of points.
 *  @param d Number of features, at least one.
 *  @param seed Xoshiro256** seed.
 *  @param out Receives the sample on success, or an empty sample on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_datasets_ClassificationSample sample = {0};
 *  if (datamunge_datasets_twonorm(4, 2, 7, &sample) == DATAMUNGE_OK)
 *    datamunge_datasets_ClassificationSample_free(&sample);
 *  @endcode
 *  @par References
 *  - Breiman (1996), Bias, variance and arcing classifiers, Technical Report 460, UC Berkeley.
 *  @see datamunge_datasets_threenorm(), datamunge_datasets_ringnorm() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_twonorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out);

/** @brief Generate the threenorm benchmark with a two-component first class.
 *  @param n Number of points.
 *  @param d Number of features, at least one.
 *  @param seed Xoshiro256** seed.
 *  @param out Receives an owned sample as in datamunge_datasets_twonorm().
 *  @return The statuses of datamunge_datasets_twonorm().
 *  @par Example
 *  @code
 *  datamunge_datasets_ClassificationSample sample = {0};
 *  if (datamunge_datasets_threenorm(4, 2, 7, &sample) == DATAMUNGE_OK)
 *    datamunge_datasets_ClassificationSample_free(&sample);
 *  @endcode
 *  @see datamunge_datasets_twonorm() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_threenorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out);

/** @brief Generate the ringnorm benchmark with a wider first class at the origin.
 *  @param n Number of points.
 *  @param d Number of features, at least one.
 *  @param seed Xoshiro256** seed.
 *  @param out Receives an owned sample as in datamunge_datasets_twonorm().
 *  @return The statuses of datamunge_datasets_twonorm().
 *  @par Example
 *  @code
 *  datamunge_datasets_ClassificationSample sample = {0};
 *  if (datamunge_datasets_ringnorm(4, 2, 7, &sample) == DATAMUNGE_OK)
 *    datamunge_datasets_ClassificationSample_free(&sample);
 *  @endcode
 *  @see datamunge_datasets_twonorm() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ringnorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out);

/** @brief Generate a uniform cube with classes determined by the central ball.
 *  @param n Number of points.
 *  @param d Number of features, at least one.
 *  @param flip Independent label-flip probability in [0,1].
 *  @param seed Xoshiro256** seed.
 *  @param out Receives an owned sample as in datamunge_datasets_twonorm().
 *  @return The statuses of datamunge_datasets_twonorm(), with DATAMUNGE_INVALID_ARGUMENT covering invalid flip.
 *  @par Example
 *  @code
 *  datamunge_datasets_ClassificationSample sample = {0};
 *  if (datamunge_datasets_circle(4, 2, 0.1, 7, &sample) == DATAMUNGE_OK)
 *    datamunge_datasets_ClassificationSample_free(&sample);
 *  @endcode
 *  @see datamunge_datasets_twonorm() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_circle(
    size_t n, size_t d, double flip, uint64_t seed, datamunge_datasets_ClassificationSample* out);

DATAMUNGE_C_END
#endif
