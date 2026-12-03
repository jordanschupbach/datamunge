/** @file linde_buzo_gray.h
 *  @brief Linde-Buzo-Gray vector quantizer design: start from the global mean, repeatedly split
 *         every codeword multiplicatively by (1 -/+ epsilon) and refine with Lloyd iterations
 *         until the codebook reaches the next power of two at or above the requested size; plus
 *         nearest-codeword quantization, optional capture of every stage and Lloyd pass, and a
 *         seeded Gaussian-mixture demonstration.
 *
 *  C++: datamunge/algorithms/linde_buzo_gray.hpp wraps this API (datamunge::algorithms::linde_buzo_gray,
 *  linde_buzo_gray_analyze, linde_buzo_gray_trace, lbg_quantize, lbg_demo_mixture). Matrices are
 *  row-major; codebooks are codewords x dim.
 */
#ifndef DATAMUNGE_ALGORITHMS_LINDE_BUZO_GRAY_H
#define DATAMUNGE_ALGORITHMS_LINDE_BUZO_GRAY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters (C++: LBGWork). */
typedef struct datamunge_algorithms_LBGWork {
  size_t assignment_passes;    /**< Nearest-codeword passes. */
  size_t point_assignments;    /**< Nearest decisions. */
  size_t distance_evaluations; /**< Point-codeword distances. */
  size_t coordinate_squares;   /**< Squared coordinate terms. */
  size_t centroid_reads;       /**< Coordinate reads for means. */
  size_t centroid_updates;     /**< Centroid coordinate writes. */
  size_t split_writes;         /**< Split coordinate writes. */
  size_t lloyd_iterations;     /**< Lloyd passes. */
} datamunge_algorithms_LBGWork;

/** @brief Final codebook (C++: LBGResult). Arrays are library-allocated. */
typedef struct datamunge_algorithms_LBGResult {
  double* codebook;            /**< codewords x dim. */
  size_t codewords;            /**< Codebook size (0 for a no-op run). */
  size_t dim;                  /**< Dimension. */
  size_t* assignment;          /**< Nearest codeword of each point. */
  size_t point_count;          /**< Points assigned (0 for a no-op run). */
  double distortion;           /**< Mean squared nearest distance. */
  double* distortion_history;  /**< Final distortion at sizes 1, 2, 4, ... */
  size_t history_count;        /**< Number of history entries. */
} datamunge_algorithms_LBGResult;

/** @brief Nearest-codeword quantization. Release with datamunge_algorithms_LBGQuantization_free(). */
typedef struct datamunge_algorithms_LBGQuantization {
  size_t* assignment;                /**< Earliest nearest codeword per point. */
  size_t point_count;                /**< Points. */
  double distortion;                 /**< Mean squared nearest distance (0 for no points). */
  datamunge_algorithms_LBGWork work; /**< Assignment work. */
} datamunge_algorithms_LBGQuantization;

/** @brief Result, sizes and work. Release with datamunge_algorithms_LBGAnalysis_free(). */
typedef struct datamunge_algorithms_LBGAnalysis {
  datamunge_algorithms_LBGResult result; /**< Result. */
  size_t requested_size;                 /**< Requested codewords. */
  size_t rounded_size;                   /**< Power-of-two target (0 for a no-op). */
  datamunge_algorithms_LBGWork work;     /**< Work. */
} datamunge_algorithms_LBGAnalysis;

/** @brief One Lloyd pass (C++: LBGIteration). Arrays are library-allocated. */
typedef struct datamunge_algorithms_LBGIteration {
  size_t stage;             /**< Doubling stage. */
  size_t iteration;         /**< Pass within the stage. */
  size_t codewords;         /**< Codebook size. */
  double* before;           /**< codewords x dim codebook used for assignment. */
  size_t* assignment;       /**< Nearest assignment to before (point_count values). */
  double before_distortion; /**< Distortion to before. */
  size_t* counts;           /**< Points per codeword. */
  double* after;            /**< Updated codebook. */
  bool tolerance_stop;      /**< Relative-change stop fired. */
} datamunge_algorithms_LBGIteration;

/** @brief One codebook size (C++: LBGStage). Arrays are library-allocated. */
typedef struct datamunge_algorithms_LBGStage {
  size_t size;         /**< Codewords. */
  double* initial;     /**< Starting codebook. */
  double* final_codebook; /**< Codebook after the stage's Lloyd passes (C++: final). */
  size_t* assignment;  /**< Final nearest assignment. */
  double distortion;   /**< Final distortion. */
  size_t iterations;   /**< Lloyd passes. */
  bool tolerance_stop; /**< Stopped by tolerance. */
} datamunge_algorithms_LBGStage;

/** @brief Complete record. Release with datamunge_algorithms_LBGTrace_free(). */
typedef struct datamunge_algorithms_LBGTrace {
  double* data;                                /**< rows x dim copy of the data. */
  size_t rows;                                 /**< Points. */
  size_t dim;                                  /**< Dimension. */
  datamunge_algorithms_LBGAnalysis analysis;   /**< Result. */
  datamunge_algorithms_LBGStage* stages;       /**< Stages. */
  size_t stage_count;                          /**< Number of stages. */
  datamunge_algorithms_LBGIteration* iterations; /**< Lloyd passes. */
  size_t iteration_count;                      /**< Number of passes. */
  size_t captured_entries;                     /**< Logical capture count. */
} datamunge_algorithms_LBGTrace;

/** @brief Checks a point or codeword matrix.
 *  @param data rows x dim values.
 *  @param rows Rows.
 *  @param dim Dimension.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LBG positive point dimension", "LBG finite data");
 *          DATAMUNGE_LENGTH_ERROR ("LBG complete geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lbg_shape(const double* data, size_t rows, size_t dim);

/** @brief Runs LBG.
 *  @param data rows x dim points.
 *  @param rows Points.
 *  @param dim Dimension.
 *  @param codebook_size Requested codewords (rounded up to a power of two).
 *  @param epsilon Split fraction (finite, >= 0).
 *  @param lloyd_iters Lloyd passes per stage (> 0).
 *  @param tol Relative stop threshold (finite, >= 0).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As shape(); DATAMUNGE_INVALID_ARGUMENT ("LBG split/iteration/tolerance contract");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linde_buzo_gray_analyze(
    const double* data, size_t rows, size_t dim, size_t codebook_size, double epsilon, size_t lloyd_iters,
    double tol, datamunge_algorithms_LBGAnalysis* out);

/** @brief Runs LBG with capture.
 *  @param data rows x dim points.
 *  @param rows Points.
 *  @param dim Dimension.
 *  @param codebook_size Requested codewords.
 *  @param epsilon Split fraction.
 *  @param lloyd_iters Lloyd passes per stage.
 *  @param tol Relative stop threshold.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LBG actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linde_buzo_gray_trace(
    const double* data, size_t rows, size_t dim, size_t codebook_size, double epsilon, size_t lloyd_iters,
    double tol, size_t max_entries, datamunge_algorithms_LBGTrace* out);

/** @brief Nearest-codeword quantization.
 *  @param data rows x dim points.
 *  @param rows Points.
 *  @param dim Point dimension.
 *  @param codebook codewords x codebook_dim values.
 *  @param codewords Codewords (> 0).
 *  @param codebook_dim Codeword dimension (must equal dim when there are points).
 *  @param out Receives the quantization (zeroed on failure).
 *  @return As shape(); DATAMUNGE_INVALID_ARGUMENT ("LBG matched nonempty codebook required");
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lbg_quantize(const double* data, size_t rows, size_t dim,
                                                                   const double* codebook, size_t codewords,
                                                                   size_t codebook_dim,
                                                                   datamunge_algorithms_LBGQuantization* out);

/** @brief Five Gaussian clusters of 120 two-dimensional points (sd 0.6, MT19937-64 seed 12,
 *         datamunge_random_normal_scaled()).
 *  @param out Receives 600 x 2 values (caller buffer of 1200).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lbg_demo_mixture(double out[1200]);

/** @brief Releases members and zeroes (NULL ignored). @param p The quantization. */
DATAMUNGE_C_API void datamunge_algorithms_LBGQuantization_free(datamunge_algorithms_LBGQuantization* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LBGAnalysis_free(datamunge_algorithms_LBGAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LBGTrace_free(datamunge_algorithms_LBGTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LINDE_BUZO_GRAY_H */
