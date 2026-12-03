/** @file kabsch.h
 *  @brief Optimal rigid superposition of paired 3-D point sets (Kabsch problem) solved with
 *         Horn's quaternion method in long double, plus a full numerical analysis.
 *
 *  Point sets are flat arrays of n xyz triples. C++: datamunge/algorithms/kabsch.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_KABSCH_H
#define DATAMUNGE_ALGORITHMS_KABSCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Returned transform: target ~ rotation * source + translation. */
typedef struct datamunge_algorithms_KabschResult {
  double rotation[3][3]; /**< Proper rotation, row-major. */
  double translation[3]; /**< Additive translation in target units. */
  double rmsd;           /**< Root mean squared Euclidean residual per paired point. */
} datamunge_algorithms_KabschResult;

/** @brief Intermediate quantities of one fit (C++ KabschAnalysis without the input copies). */
typedef struct datamunge_algorithms_KabschAnalysis {
  datamunge_algorithms_KabschResult result; /**< Returned transform and RMSD. */
  long double source_centroid[3];           /**< Source centroid in original units. */
  long double target_centroid[3];           /**< Target centroid in original units. */
  long double source_scale;                 /**< max(1, max |source coordinate|). */
  long double target_scale;                 /**< max(1, max |target coordinate|). */
  long double covariance[3][3];             /**< Mean centered normalized cross-covariance. */
  long double covariance_scale;             /**< Largest |covariance entry|. */
  long double key_matrix[4][4];             /**< Normalized Horn matrix. */
  long double eigenvalues[4];               /**< Descending eigenvalues of the key matrix. */
  long double quaternion[4];                /**< Normalized scalar-first principal eigenvector. */
  long double eigen_residual;               /**< ||N q - lambda q||. */
  long double eigen_gap;                    /**< Largest minus second eigenvalue. */
  size_t n;                                 /**< Number of pairs. */
  double* aligned;                          /**< n xyz triples of the transformed source (library-allocated). */
  long double* residual_norms;              /**< n residual norms before rounding (library-allocated). */
} datamunge_algorithms_KabschAnalysis;

/** @brief Releases the analysis arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_KabschAnalysis_clear(datamunge_algorithms_KabschAnalysis* a);

/** @brief Best rigid transform mapping @p source onto @p target.
 *  @param source source_count xyz triples. @param target target_count xyz triples.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (unequal or empty sets, nonfinite coordinate);
 *          OVERFLOW; RUNTIME_ERROR (eigensolver failure). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kabsch(const double* source, size_t source_count,
                                                             const double* target, size_t target_count,
                                                             datamunge_algorithms_KabschResult* out);
/** @brief As datamunge_algorithms_kabsch(), recording every intermediate quantity.
 *  @param max_pairs Pair ceiling (0: none); more pairs give DATAMUNGE_LENGTH_ERROR.
 *  @return As above, LENGTH_ERROR or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kabsch_analyze(const double* source, size_t source_count,
                                                                     const double* target, size_t target_count,
                                                                     size_t max_pairs,
                                                                     datamunge_algorithms_KabschAnalysis* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KABSCH_H */
