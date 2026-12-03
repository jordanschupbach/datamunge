/** @file lsh.h
 *  @brief Random-hyperplane (SimHash) locality-sensitive hashing for cosine similarity: seeded
 *         Gaussian planes, per-table bucket signatures, nearest-candidate queries with optional
 *         capture of every projection, bucket probe and candidate visit.
 *
 *  C++: datamunge/algorithms/lsh.hpp wraps this API (datamunge::algorithms::CosineLSH and
 *  lsh_collision_probability). Matrices are row-major; planes are tables x bits x dim. Plane
 *  coefficients are standard normal draws from datamunge_random_normal() over MT19937-64.
 */
#ifndef DATAMUNGE_ALGORITHMS_LSH_H
#define DATAMUNGE_ALGORITHMS_LSH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Query result and work (C++: LSHQueryAnalysis). */
typedef struct datamunge_algorithms_LSHQueryAnalysis {
  size_t best;          /**< First strictly best candidate id, SIZE_MAX when none collide. */
  double similarity;    /**< Best cosine, -2 when none collide. */
  size_t examined;      /**< Distinct candidates scored. */
  size_t projections;   /**< Plane dot products (tables x bits). */
  size_t bucket_visits; /**< Bucket member visits, duplicates included. */
  size_t seen_entries;  /**< Rows in the visited-mark array. */
} datamunge_algorithms_LSHQueryAnalysis;

/** @brief One plane decision (C++: LSHProjection). */
typedef struct datamunge_algorithms_LSHProjection {
  size_t table;     /**< Table. */
  size_t bit;       /**< Bit. */
  double dot;       /**< Deciding dot product. */
  bool nonnegative; /**< dot >= 0 (bit set). */
  bool scaled;      /**< Query scaling fallback used. */
} datamunge_algorithms_LSHProjection;

/** @brief One bucket lookup (C++: LSHBucketProbe). */
typedef struct datamunge_algorithms_LSHBucketProbe {
  size_t table;        /**< Table. */
  uint64_t signature;  /**< Query signature. */
  size_t* members;     /**< Stored ids (library-allocated; empty for a missing key). */
  size_t member_count; /**< Number of ids. */
} datamunge_algorithms_LSHBucketProbe;

/** @brief One candidate visit (C++: LSHCandidate). */
typedef struct datamunge_algorithms_LSHCandidate {
  size_t table;      /**< Table. */
  size_t id;         /**< Row id. */
  bool duplicate;    /**< Already scored in an earlier table. */
  double similarity; /**< Cosine (0 for a duplicate). */
  bool new_best;     /**< Strict improvement. */
} datamunge_algorithms_LSHCandidate;

/** @brief Complete query record. Release with datamunge_algorithms_LSHQueryTrace_free(). */
typedef struct datamunge_algorithms_LSHQueryTrace {
  double* query;                                    /**< Copy of the query. */
  size_t query_size;                                /**< Its length. */
  datamunge_algorithms_LSHProjection* projections;  /**< Plane decisions. */
  size_t projection_count;                          /**< Number of decisions. */
  datamunge_algorithms_LSHBucketProbe* buckets;     /**< Bucket lookups. */
  size_t bucket_count;                              /**< Number of lookups. */
  datamunge_algorithms_LSHCandidate* candidates;    /**< Candidate visits. */
  size_t candidate_count;                           /**< Number of visits. */
  datamunge_algorithms_LSHQueryAnalysis analysis;   /**< Result. */
  size_t captured_entries;                          /**< Logical capture count. */
} datamunge_algorithms_LSHQueryTrace;

/** @brief Bucket lookup: sets *members and *count to the ids stored under @p signature in @p table
 *         (insertion order), or *count = 0 and *found = false when the key is absent. */
typedef datamunge_status (*datamunge_algorithms_LSHLookup)(void* context, size_t table, uint64_t signature,
                                                           const size_t** members, size_t* count, bool* found);

/** @brief Private bucket storage of a C index. */
typedef struct datamunge_algorithms_LSHBuckets datamunge_algorithms_LSHBuckets;

/** @brief A C cosine LSH index. Release with datamunge_algorithms_CosineLSH_free(). */
typedef struct datamunge_algorithms_CosineLSH {
  double* data;                             /**< rows x dim copy of the data. */
  size_t rows;                              /**< Rows. */
  size_t dim;                               /**< Dimension (0 for empty data). */
  size_t tables;                            /**< Tables. */
  size_t bits;                              /**< Bits per table (<= 64). */
  double* planes;                           /**< tables x bits x dim plane coefficients. */
  datamunge_algorithms_LSHBuckets* buckets; /**< Private bucket storage. */
} datamunge_algorithms_CosineLSH;

/** @brief Checks a row's length and finiteness.
 *  @param x Row.
 *  @param size Its length.
 *  @param dim Required length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LSH: dimension mismatch", "LSH: nonfinite coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_validate_row(const double* x, size_t size, size_t dim);

/** @brief Validates index data and geometry.
 *  @param data rows x dim values.
 *  @param rows Rows.
 *  @param dim Dimension.
 *  @param tables Tables.
 *  @param bits Bits per table.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LSH: nonempty rows and width at most64 required",
 *          "LSH: nonfinite coordinate"); DATAMUNGE_LENGTH_ERROR ("LSH: geometry overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_validate_index(const double* data, size_t rows, size_t dim,
                                                                         size_t tables, size_t bits);

/** @brief Seeded standard normal plane coefficients.
 *  @param count Number of coefficients (tables x bits x dim).
 *  @param seed MT19937-64 seed.
 *  @param out Receives @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("LSH: nonfinite generated plane"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_planes(size_t count, uint64_t seed, double* out);

/** @brief Signature of @p x against one table's planes (no validation).
 *  @param planes bits x dim coefficients.
 *  @param bits Bits.
 *  @param dim Dimension.
 *  @param x Finite row of length dim.
 *  @param out Receives the signature (bit b set when plane b's dot is >= 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("LSH: nonfinite scaled plane sum"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_signature(const double* planes, size_t bits, size_t dim,
                                                                    const double* x, uint64_t* out);

/** @brief Cosine similarity with overflow-safe rescaling (0 when either vector is zero).
 *  @param a First vector.
 *  @param a_size Its length.
 *  @param b Second vector.
 *  @param b_size Its length.
 *  @param out Receives the cosine.
 *  @return DATAMUNGE_OK; validate_row() errors; DATAMUNGE_OVERFLOW ("LSH: nonfinite scaled cosine"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_cosine(const double* a, size_t a_size, const double* b,
                                                                 size_t b_size, double* out);

/** @brief Query over caller-held buckets.
 *  @param data rows x dim indexed rows.
 *  @param rows Rows.
 *  @param dim Dimension.
 *  @param planes tables x bits x dim coefficients.
 *  @param tables Tables.
 *  @param bits Bits per table.
 *  @param lookup Bucket lookup.
 *  @param context Passed to lookup.
 *  @param q Query.
 *  @param q_size Query length.
 *  @param max_entries Capture quota, 0 for none (ignored without a trace).
 *  @param out Receives the analysis.
 *  @param trace Optional capture (zeroed first; release with its free; zeroed on failure).
 *  @return DATAMUNGE_OK; validate_row() errors; DATAMUNGE_OVERFLOW; DATAMUNGE_LENGTH_ERROR
 *          ("LSH: capture quota"); lookup errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_query_with(
    const double* data, size_t rows, size_t dim, const double* planes, size_t tables, size_t bits,
    datamunge_algorithms_LSHLookup lookup, void* context, const double* q, size_t q_size, size_t max_entries,
    datamunge_algorithms_LSHQueryAnalysis* out, datamunge_algorithms_LSHQueryTrace* trace);

/** @brief Builds a seeded index.
 *  @param data rows x dim values.
 *  @param rows Rows.
 *  @param dim Dimension.
 *  @param tables Tables.
 *  @param bits Bits per table (<= 64).
 *  @param seed Plane seed.
 *  @param out Receives the index (zeroed on failure).
 *  @return As validate_index(); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_CosineLSH_create(const double* data, size_t rows, size_t dim,
                                                                       size_t tables, size_t bits, uint64_t seed,
                                                                       datamunge_algorithms_CosineLSH* out);

/** @brief Builds a one-table index from saved planes.
 *  @param data rows x dim values.
 *  @param rows Rows.
 *  @param dim Dimension.
 *  @param planes plane_count x dim coefficients.
 *  @param plane_count Bits (<= 64).
 *  @param out Receives the index (zeroed on failure).
 *  @return As create(); DATAMUNGE_INVALID_ARGUMENT ("LSH: invalid saved plane"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_CosineLSH_create_from_planes(
    const double* data, size_t rows, size_t dim, const double* planes, size_t plane_count,
    datamunge_algorithms_CosineLSH* out);

/** @brief Signature of @p x in table @p table.
 *  @param index The index.
 *  @param x Row.
 *  @param size Its length.
 *  @param table Table.
 *  @param out Receives the signature.
 *  @return DATAMUNGE_OK; validate_row() errors; DATAMUNGE_OUT_OF_RANGE ("LSH: table outside index"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_CosineLSH_signature(const datamunge_algorithms_CosineLSH* index,
                                                                          const double* x, size_t size, size_t table,
                                                                          uint64_t* out);

/** @brief Nearest colliding candidate.
 *  @param index The index.
 *  @param q Query.
 *  @param size Its length.
 *  @param out Receives the analysis.
 *  @return As query_with(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_CosineLSH_query_analysis(
    const datamunge_algorithms_CosineLSH* index, const double* q, size_t size,
    datamunge_algorithms_LSHQueryAnalysis* out);

/** @brief Query with capture.
 *  @param index The index.
 *  @param q Query.
 *  @param size Its length.
 *  @param max_entries Quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As query_with(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_CosineLSH_query_trace(const datamunge_algorithms_CosineLSH* index,
                                                                            const double* q, size_t size,
                                                                            size_t max_entries,
                                                                            datamunge_algorithms_LSHQueryTrace* out);

/** @brief Collision probability 1 - theta / pi of one random hyperplane.
 *  @param theta Angle in [0, pi].
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LSH: angle must be finite in[0,pi]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lsh_collision_probability(double theta, double* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The index. */
DATAMUNGE_C_API void datamunge_algorithms_CosineLSH_free(datamunge_algorithms_CosineLSH* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LSHQueryTrace_free(datamunge_algorithms_LSHQueryTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LSH_H */
