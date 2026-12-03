/** @file cannon.h
 *  @brief Sequential simulation of Cannon's mesh matrix multiplication (skew, multiply, shift),
 *         with work counts and optional per-round block ownership and partial products.
 *
 *  C++: datamunge/algorithms/cannon.hpp wraps this API (datamunge::algorithms::cannon_work,
 *  cannon_matmul, cannon_block_matmul, cannon_matmul_trace).
 *
 *  Matrices are row-major n x n; the mesh is q x q with n divisible by q.
 *
 *  Reference: L. E. Cannon (1969), A cellular computer to implement the Kalman filter algorithm,
 *  PhD thesis, Montana State University.
 */
#ifndef DATAMUNGE_ALGORITHMS_CANNON_H
#define DATAMUNGE_ALGORITHMS_CANNON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts of one simulation. */
typedef struct datamunge_algorithms_CannonWork {
  size_t block_updates; /**< Block products, q^3. */
  size_t multiply_adds; /**< Scalar multiply-adds, n^3. */
  size_t skew_copies;   /**< Initial skew assignments, 2 n^2. */
  size_t shift_copies;  /**< Post-round shift assignments, 2 q n^2. */
} datamunge_algorithms_CannonWork;

/** @brief One multiplication round. */
typedef struct datamunge_algorithms_CannonRound {
  size_t step;        /**< Zero-based round. */
  size_t* a_sources;  /**< Original A block id held by each of the q*q cells. */
  size_t* b_sources;  /**< Original B block id held by each cell. */
  double* partial;    /**< Product accumulated so far (n*n, row-major). */
} datamunge_algorithms_CannonRound;

/** @brief Product, rounds, final ownership and work. Release with datamunge_algorithms_CannonTrace_free(). */
typedef struct datamunge_algorithms_CannonTrace {
  int dimension;        /**< n. */
  int mesh_dimension;   /**< q. */
  int block_dimension;  /**< n / q (0 when empty). */
  double* output;       /**< n*n product (NULL when n is 0). */
  datamunge_algorithms_CannonRound* rounds; /**< q rounds. */
  size_t round_count;   /**< Number of rounds. */
  size_t cell_count;    /**< q*q (entries in each source array). */
  size_t* final_a_sources; /**< A ownership after the last shift. */
  size_t* final_b_sources; /**< B ownership after the last shift. */
  datamunge_algorithms_CannonWork work; /**< Work counts. */
} datamunge_algorithms_CannonTrace;

/** @brief Work counts for an n x n product on a q x q mesh, without multiplying.
 *  @param n Matrix side (nonnegative).
 *  @param mesh_dimension q (0 only when n is 0; must divide n).
 *  @param out Receives the counts (all zero when n is 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cannon: invalid matrix/mesh dimensions");
 *          DATAMUNGE_LENGTH_ERROR ("Cannon: shape/work product exceeds size_t"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cannon_work(int n, int mesh_dimension,
                                                                  datamunge_algorithms_CannonWork* out);

/** @brief Cannon product on a q x q mesh.
 *  @param A Row-major left matrix.
 *  @param a_count Number of entries of A (must be n*n).
 *  @param B Row-major right matrix (may alias A).
 *  @param b_count Number of entries of B (must be n*n).
 *  @param n Matrix side.
 *  @param mesh_dimension Mesh side q.
 *  @param max_block_updates Limit on q^3, or 0 for none.
 *  @param out Receives n*n values (library-allocated, release with datamunge_free(); NULL when n is 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid shapes or "Cannon: input length
 *          mismatch"; DATAMUNGE_LENGTH_ERROR for overflow or "Cannon: block-update budget exceeded";
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cannon_block_matmul(const double* A, size_t a_count, const double* B,
                                                                          size_t b_count, int n, int mesh_dimension,
                                                                          size_t max_block_updates, double** out);

/** @brief Cannon product with rounds and block ownership recorded.
 *  @param A Row-major left matrix.
 *  @param a_count Number of entries of A.
 *  @param B Row-major right matrix.
 *  @param b_count Number of entries of B.
 *  @param n Matrix side.
 *  @param mesh_dimension Mesh side q.
 *  @param max_block_updates Limit on q^3, or 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_cannon_block_matmul(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cannon_matmul_trace(const double* A, size_t a_count, const double* B,
                                                                          size_t b_count, int n, int mesh_dimension,
                                                                          size_t max_block_updates,
                                                                          datamunge_algorithms_CannonTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CannonTrace_free(datamunge_algorithms_CannonTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CANNON_H */
