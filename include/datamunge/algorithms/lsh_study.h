/** @file lsh_study.h
 *  @brief Original seeded hyperplane-collision and near-duplicate ANN study with actual search outcomes.
 *
 *  One MersenneTwister64 stream seeded 3 feeds, in order: the collision study (20000 two-dimensional
 *  standard normal planes per angle 0, 20, ..., 180 degrees), 2000 x 30 standard normal data rows, and
 *  200 queries (a uniform source row plus N(0, 0.3^2) noise per coordinate). Each query is answered
 *  by a full cosine scan and by a 15-table, 14-bit cosine LSH index seeded 99.
 *
 *  C++: datamunge/algorithms/lsh_study.hpp wraps this API (datamunge::algorithms::lsh_original_study).
 *
 *  Reference: Charikar (2002), Similarity estimation techniques from rounding algorithms,
 *  doi:10.1145/509907.509965; the workload is an illustrative control, not a recall guarantee.
 */
#ifndef DATAMUNGE_ALGORITHMS_LSH_STUDY_H
#define DATAMUNGE_ALGORITHMS_LSH_STUDY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of prescribed angles (0, 20, ..., 180 degrees). */
#define DATAMUNGE_ALGORITHMS_LSH_STUDY_ANGLES 10
/** @brief Indexed rows. */
#define DATAMUNGE_ALGORITHMS_LSH_STUDY_ROWS 2000
/** @brief Row and query width. */
#define DATAMUNGE_ALGORITHMS_LSH_STUDY_DIM 30
/** @brief Number of queries. */
#define DATAMUNGE_ALGORITHMS_LSH_STUDY_QUERIES 200

/** @brief Actual independent Gaussian-plane agreement count at a prescribed two-dimensional angle. */
typedef struct datamunge_algorithms_LSHCollisionCount {
  int degrees;       /**< Prescribed angle 0, 20, ..., 180. */
  size_t agreements; /**< Actual sign agreements in 20000 independently drawn planes. */
  size_t trials;     /**< Actual independent plane draws. */
  double empirical;  /**< Actual agreements divided by trials. */
  double theory;     /**< Ideal isotropic law 1 - theta/pi, not a deterministic agreement guarantee. */
} datamunge_algorithms_LSHCollisionCount;

/** @brief One actual near-duplicate query, exact baseline and approximate result. */
typedef struct datamunge_algorithms_LSHDemoQuery {
  double query[DATAMUNGE_ALGORITHMS_LSH_STUDY_DIM]; /**< The noisy query. */
  size_t source;                 /**< Sampled source row before noise. */
  size_t exact;                  /**< First strict maximum of a full cosine scan. */
  size_t approximate;            /**< Collided-candidate winner, or SIZE_MAX if none. */
  size_t examined;               /**< Distinct approximate cosine evaluations. */
  double exact_similarity;       /**< Exact-scan winning cosine. */
  double approximate_similarity; /**< Approximate cosine, -2 if none. */
} datamunge_algorithms_LSHDemoQuery;

/** @brief The whole study. Release with datamunge_algorithms_LSHDemoStudy_free(). */
typedef struct datamunge_algorithms_LSHDemoStudy {
  datamunge_algorithms_LSHCollisionCount angles[DATAMUNGE_ALGORITHMS_LSH_STUDY_ANGLES]; /**< Agreement studies. */
  double* data;                               /**< ROWS x DIM row-major indexed rows. */
  datamunge_algorithms_LSHDemoQuery* queries; /**< QUERIES queries. */
} datamunge_algorithms_LSHDemoStudy;

/** @brief Releases a study (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_LSHDemoStudy_free(datamunge_algorithms_LSHDemoStudy* s);

/** @brief Runs the original seeded study.
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or an LSH index status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_original_study(datamunge_algorithms_LSHDemoStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LSH_STUDY_H */
