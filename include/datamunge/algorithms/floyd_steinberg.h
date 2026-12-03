/** @file floyd_steinberg.h
 *  @brief Floyd-Steinberg raster error diffusion with update evidence and tone-balance diagnostics.
 *
 *  Each pixel (row-major) is quantized to 0 below 128 and to 255 otherwise; its error is spread
 *  to the right (7/16), down-left (3/16), down (5/16) and down-right (1/16). Weights falling
 *  outside the image are discarded, not renormalized. Images are row pointers with per-row widths
 *  (ragged input is reported); outputs are row-major and library-allocated.
 *
 *  C++: datamunge/algorithms/floyd_steinberg.hpp wraps this API.
 *
 *  Reference: Floyd and Steinberg (1976), An adaptive algorithm for spatial greyscale,
 *  Proceedings of the Society for Information Display 17(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_H
#define DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Quantization cutoff: below becomes 0, at or above becomes 255. */
#define DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_THRESHOLD 128.0

/** @brief One diffusion slot and its numerator over 16. */
typedef struct datamunge_algorithms_FloydSteinbergNeighbor {
  size_t direction; /**< 0 right, 1 down-left, 2 down, 3 down-right. */
  size_t numerator; /**< 7, 3, 5 or 1. */
  bool in_bounds;   /**< Whether the destination exists. */
  size_t row;       /**< Destination row (zero outside). */
  size_t col;       /**< Destination column (zero outside). */
} datamunge_algorithms_FloydSteinbergNeighbor;

/** @brief The four slots of a pixel (count 4, or 0 for an invalid center). */
typedef struct datamunge_algorithms_FloydSteinbergStencil {
  datamunge_algorithms_FloydSteinbergNeighbor candidates[4]; /**< Slots. */
  size_t count;                                              /**< Number of slots. */
} datamunge_algorithms_FloydSteinbergStencil;

/** @brief Counts and signed tone-balance diagnostics. */
typedef struct datamunge_algorithms_FloydSteinbergWork {
  size_t rows;                  /**< Row count. */
  size_t cols;                  /**< Common width. */
  size_t pixels;                /**< Processed pixels. */
  size_t white;                 /**< Outputs equal to 255. */
  size_t black;                 /**< Outputs equal to 0. */
  size_t neighbor_slots;        /**< Four per pixel. */
  size_t updates;               /**< In-bounds updates. */
  size_t discarded_slots;       /**< Outside slots. */
  long double input_sum;        /**< Input intensity sum. */
  long double output_sum;       /**< Output intensity sum. */
  long double boundary_loss;    /**< Signed discarded error. */
  long double balance_residual; /**< input_sum - output_sum - boundary_loss. */
  double working_min;           /**< Smallest pre-quantization value (zero when empty). */
  double working_max;           /**< Largest pre-quantization value (zero when empty). */
} datamunge_algorithms_FloydSteinbergWork;

/** @brief One in-bounds update. */
typedef struct datamunge_algorithms_FloydSteinbergUpdate {
  size_t direction;    /**< Slot direction. */
  size_t row;          /**< Destination row. */
  size_t col;          /**< Destination column. */
  double value_before; /**< Destination before. */
  double transfer;     /**< error * numerator / 16. */
  double value_after;  /**< Destination after. */
} datamunge_algorithms_FloydSteinbergUpdate;

/** @brief One quantization and its range of updates. */
typedef struct datamunge_algorithms_FloydSteinbergStep {
  size_t row;                 /**< Row. */
  size_t col;                 /**< Column. */
  double value_before;        /**< Pre-quantization value. */
  int quantized;              /**< 0 or 255. */
  double error;               /**< value_before - quantized. */
  size_t discarded_numerator; /**< Sum of the outside numerators. */
  long double boundary_loss;  /**< error * discarded_numerator / 16. */
  size_t update_begin;        /**< First update index. */
  size_t update_end;          /**< One past the last update index. */
} datamunge_algorithms_FloydSteinbergStep;

/** @brief Input, output and evidence. Release with datamunge_algorithms_FloydSteinbergTrace_free(). */
typedef struct datamunge_algorithms_FloydSteinbergTrace {
  double* input;                                      /**< Original image, rows x cols row-major. */
  int* output;                                        /**< Binary output, rows x cols row-major. */
  datamunge_algorithms_FloydSteinbergWork work;       /**< Measurements (rows and cols give the shape). */
  datamunge_algorithms_FloydSteinbergStep* steps;     /**< One per pixel. */
  size_t step_count;                                  /**< Number of steps. */
  datamunge_algorithms_FloydSteinbergUpdate* updates; /**< In-bounds updates. */
  size_t update_count;                                /**< Number of updates. */
} datamunge_algorithms_FloydSteinbergTrace;

/** @brief Means and binary density of a column band. */
typedef struct datamunge_algorithms_DitherRegionStats {
  size_t pixels;              /**< Cells in the band. */
  size_t white;               /**< 255 outputs. */
  size_t black;               /**< 0 outputs. */
  long double input_mean;     /**< Source mean (zero when empty). */
  long double output_mean;    /**< Output mean (zero when empty). */
  long double white_fraction; /**< white / pixels (zero when empty). */
  long double mean_error;     /**< output_mean - input_mean (zero when empty). */
} datamunge_algorithms_DitherRegionStats;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FloydSteinbergTrace_free(datamunge_algorithms_FloydSteinbergTrace* trace);

/** @brief The diffusion slots of (row, col) in a rows x cols image. */
DATAMUNGE_C_API datamunge_algorithms_FloydSteinbergStencil datamunge_algorithms_floyd_steinberg_stencil(
    size_t rows, size_t cols, size_t row, size_t col);

/** @brief Dithers the image; *output receives rows x cols values (NULL when there are no pixels).
 *  @return DATAMUNGE_INVALID_ARGUMENT on ragged rows or nonfinite values; DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW on a nonfinite update or diagnostic; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_steinberg_work(
    const double* const* image, const size_t* widths, size_t rows, int** output,
    datamunge_algorithms_FloydSteinbergWork* work);

/** @brief Dithers and records every step and update (max_entries 0 disables the 2R + 7P bound).
 *  @return As datamunge_algorithms_floyd_steinberg_work(), or DATAMUNGE_LENGTH_ERROR over the cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_steinberg_trace(
    const double* const* image, const size_t* widths, size_t rows, size_t max_entries,
    datamunge_algorithms_FloydSteinbergTrace* out);

/** @brief Plain 128 cutoff without diffusion (*output has rows x cols values, NULL when empty).
 *  @return DATAMUNGE_INVALID_ARGUMENT on ragged rows or nonfinite values; DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_threshold_dither(const double* const* image,
                                                                       const size_t* widths, size_t rows,
                                                                       int** output);

/** @brief Left-to-right ramp 255 * c / (cols - 1) (*out has rows x cols values; max_pixels 0 disables the cap).
 *  @return DATAMUNGE_INVALID_ARGUMENT on a zero dimension; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dither_gradient(size_t rows, size_t cols, size_t max_pixels,
                                                                      double** out);

/** @brief Statistics of columns [col_begin, col_end) of a source image and its binary output.
 *  @return DATAMUNGE_INVALID_ARGUMENT on shape mismatch, nonbinary output or a bad range;
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dither_region_stats(
    const double* const* input, const size_t* input_widths, size_t input_rows, const int* const* output,
    const size_t* output_widths, size_t output_rows, size_t col_begin, size_t col_end,
    datamunge_algorithms_DitherRegionStats* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_H */
