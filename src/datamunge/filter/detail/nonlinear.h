/** @file nonlinear.h
 *  @brief Private helpers of the nonlinear filters (EKF, UKF, EnKF, particle filter): dense
 *         operations with the C++ DenseMatrix messages, LU inverse, Cholesky factor, callback
 *         evaluation and ragged member arrays. Not installed. */
#ifndef DATAMUNGE_SRC_FILTER_DETAIL_NONLINEAR_H
#define DATAMUNGE_SRC_FILTER_DETAIL_NONLINEAR_H

#include <datamunge/base/status.h>
#include <datamunge/filter/vector_function.h>
#include <datamunge/random/random.h>
#include <stddef.h>

/** @brief An owned vector of doubles (one ensemble member or particle). */
typedef struct dm_filter_vec {
  double* data; /**< Values (never NULL once assigned). */
  size_t size;  /**< Their number. */
} dm_filter_vec;

/** @brief Out-of-memory status. */
datamunge_status datamunge_filter_detail_no_memory(void);
/** @brief Library array of max(count, 1) doubles. */
double* datamunge_filter_detail_buf(size_t count);
/** @brief Library array of max(count, 1) zeros. */
double* datamunge_filter_detail_zeros(size_t count);
/** @brief Library copy of @p count doubles (never NULL on success). */
double* datamunge_filter_detail_copy(const double* src, size_t count);
/** @brief out = a * b with the DenseMatrix::operator* dimension message (out is zeroed first). */
datamunge_status datamunge_filter_detail_matmul(const double* a, size_t ar, size_t ac, const double* b, size_t br,
                                                size_t bc, double* out);
/** @brief out = a + b (or a - b) with the DenseMatrix::operator+ / operator- shape message. */
datamunge_status datamunge_filter_detail_add(const double* a, size_t ar, size_t ac, const double* b, size_t br,
                                             size_t bc, int subtract, double* out);
/** @brief out = a * s elementwise (DenseMatrix scalar product, r x c). */
datamunge_status datamunge_filter_detail_scale(const double* a, size_t r, size_t c, double s, double* out);
/** @brief out (r x r) = lu(a).inverse() for an r x c matrix a. */
datamunge_status datamunge_filter_detail_lu_inverse(const double* a, size_t r, size_t c, double* out);
/** @brief L (r x r) = cholesky(a).L for an r x c matrix a (partial factor on failure, no error). */
datamunge_status datamunge_filter_detail_cholesky_L(const double* a, size_t r, size_t c, double* L);
/** @brief to_vector(m * to_column(v)): m (r x c) times v (size), into out (r values). */
datamunge_status datamunge_filter_detail_matvec(const double* m, size_t r, size_t c, const double* v, size_t size,
                                                double* out);
/** @brief Calls @p fn at x (n values); *out is never NULL on success. */
datamunge_status datamunge_filter_detail_eval(const datamunge_filter_VectorFunction* fn, const double* x, size_t n,
                                              double** out, size_t* out_size);
/** @brief Central-difference Jacobian of @p fn at x (step h): *J is m x n (library-allocated). */
datamunge_status datamunge_filter_detail_jacobian(const datamunge_filter_VectorFunction* fn, const double* x, size_t n,
                                                  double h, double** J, size_t* m);
/** @brief Draws @p count standard normals into @p out. */
datamunge_status datamunge_filter_detail_normals(datamunge_random_Source* src, double* out, size_t count);
/** @brief Releases @p count member vectors and the array. */
void datamunge_filter_detail_members_free(dm_filter_vec* members, size_t count);
/** @brief Deep copy of @p count member vectors (NULL on allocation failure). */
dm_filter_vec* datamunge_filter_detail_members_copy(const dm_filter_vec* members, size_t count);
/** @brief The ragged-member error (the C++ code indexed past a shorter member). */
datamunge_status datamunge_filter_detail_ragged(const char* who);

#endif /* DATAMUNGE_SRC_FILTER_DETAIL_NONLINEAR_H */
