/** @file blas.h
 *  @brief Native packed and strided BLAS routines on float and double. */
#ifndef DATAMUNGE_NN_BLAS_H
#define DATAMUNGE_NN_BLAS_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work on a half-open range of indices. */
typedef datamunge_status (*datamunge_nn_BlasRange)(void* data, int64_t first, int64_t last);

/** @brief Optional synchronous executor for independent ranges of BLAS work.
 *
 * The executor visits [0, count) exactly once on success. It can choose any
 * subdivision and order. It waits for all running tasks before returning,
 * including on failure, so the caller can release task storage. Pass null
 * to execute inline. The grain is a suggested minimum range length. */
typedef struct datamunge_nn_BlasExecutor {
  datamunge_status (*run)(
      int64_t                count,
      int64_t                grain,
      datamunge_nn_BlasRange task,
      void*                  data,
      void*                  userdata); /**< Synchronous dispatcher, or null to run inline. */
  void*   userdata;    /**< Borrowed dispatcher state. */
  int64_t threads; /**< Worker count for GEMM partitioning. Values below two select one worker. */
} datamunge_nn_BlasExecutor;

/** @brief Current in-house instruction set.
 *  @return A borrowed static name such as "generic".
 *  @par Example
 *  @code{.c}
 *  const char* active = datamunge_nn_blas_isa();
 *  @endcode */
DATAMUNGE_C_API const char* datamunge_nn_blas_isa(void);

/** @brief Attempt to select one supported in-house instruction set.
 *  @param name Name from datamunge_nn_blas_isa_name(), or "auto" to detect again.
 *  @return True when selection succeeded. Failure leaves selection unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_blas_set_isa("generic");
 *  @endcode */
DATAMUNGE_C_API bool datamunge_nn_blas_set_isa(const char* name);

/** @brief Enumerate supported in-house instruction sets, most capable first.
 *  @param index Zero-based index.
 *  @return A borrowed static name, or null when the index is out of range.
 *  @par Example
 *  @code{.c}
 *  const char* preferred = datamunge_nn_blas_isa_name(0);
 *  @endcode */
DATAMUNGE_C_API const char* datamunge_nn_blas_isa_name(size_t index);

/** @brief Multiply two row-major matrices and update C.
 *  @param ta Whether A is stored transposed.
 *  @param tb Whether B is stored transposed.
 *  @param m Output row count.
 *  @param n Output column count.
 *  @param k Shared product dimension. A nonpositive depth scales C by beta.
 *  @param alpha Product multiplier.
 *  @param a Input A.
 *  @param lda A row stride.
 *  @param b Input B.
 *  @param ldb B row stride.
 *  @param beta Existing C multiplier. Zero skips reading C.
 *  @param c Output with m rows and n columns.
 *  @param ldc C row stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  float a[] = {2}, b[] = {3}, c[] = {0};
 *  datamunge_nn_sgemm(false, false, 1, 1, 1, 1, a, 1, b, 1, 0, c, 1, NULL);
 *  // c[0] is 6
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_sgemm(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    float                            alpha,
    const float*                     a,
    int64_t                          lda,
    const float*                     b,
    int64_t                          ldb,
    float                            beta,
    float*                           c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Multiply two row-major matrices and update C.
 *  @param ta Whether A is stored transposed.
 *  @param tb Whether B is stored transposed.
 *  @param m Output row count.
 *  @param n Output column count.
 *  @param k Shared product dimension. A nonpositive depth scales C by beta.
 *  @param alpha Product multiplier.
 *  @param a Input A.
 *  @param lda A row stride.
 *  @param b Input B.
 *  @param ldb B row stride.
 *  @param beta Existing C multiplier. Zero skips reading C.
 *  @param c Output with m rows and n columns.
 *  @param ldc C row stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  double a[] = {2}, b[] = {3}, c[] = {0};
 *  datamunge_nn_dgemm(false, false, 1, 1, 1, 1, a, 1, b, 1, 0, c, 1, NULL);
 *  // c[0] is 6
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_dgemm(
    bool                             ta,
    bool                             tb,
    int64_t                          m,
    int64_t                          n,
    int64_t                          k,
    double                           alpha,
    const double*                    a,
    int64_t                          lda,
    const double*                    b,
    int64_t                          ldb,
    double                           beta,
    double*                          c,
    int64_t                          ldc,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Apply a row-major matrix or its transpose to a vector.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param trans Whether to apply the transpose.
 *  @param m Stored matrix row count.
 *  @param n Stored matrix column count.
 *  @param alpha Product multiplier.
 *  @param a Input matrix stored as m rows and n columns.
 *  @param lda Matrix row stride.
 *  @param x Input vector.
 *  @param incx Input vector stride in elements.
 *  @param beta Existing y multiplier. Zero skips reading y.
 *  @param y Output vector.
 *  @param incy Output vector stride in elements.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  float a[] = {2, 3}, x[] = {1, 2}, y[] = {0};
 *  datamunge_nn_sgemv(false, 1, 2, 1, a, 2, x, 1, 0, y, 1, NULL);
 *  // y[0] is 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_sgemv(
    bool                             trans,
    int64_t                          m,
    int64_t                          n,
    float                            alpha,
    const float*                     a,
    int64_t                          lda,
    const float*                     x,
    int64_t                          incx,
    float                            beta,
    float*                           y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Apply a row-major matrix or its transpose to a vector.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param trans Whether to apply the transpose.
 *  @param m Stored matrix row count.
 *  @param n Stored matrix column count.
 *  @param alpha Product multiplier.
 *  @param a Input matrix stored as m rows and n columns.
 *  @param lda Matrix row stride.
 *  @param x Input vector.
 *  @param incx Input vector stride in elements.
 *  @param beta Existing y multiplier. Zero skips reading y.
 *  @param y Output vector.
 *  @param incy Output vector stride in elements.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  double a[] = {2, 3}, x[] = {1, 2}, y[] = {0};
 *  datamunge_nn_dgemv(false, 1, 2, 1, a, 2, x, 1, 0, y, 1, NULL);
 *  // y[0] is 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_dgemv(
    bool                             trans,
    int64_t                          m,
    int64_t                          n,
    double                           alpha,
    const double*                    a,
    int64_t                          lda,
    const double*                    x,
    int64_t                          incx,
    double                           beta,
    double*                          y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Sum the products of two strided vectors in fixed chunk order.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param x First vector.
 *  @param incx First stride.
 *  @param y Second vector.
 *  @param incy Second stride.
 *  @param out Output sum. Empty input produces zero.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a null output, a workspace or extent error,
 * or the executor status.
 *  @par Example
 *  @code{.c}
 *  float x[] = {2, 3}, y[] = {1, 2}, sum;
 *  datamunge_nn_sdot(2, x, 1, y, 1, &sum, NULL);
 *  // sum is 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_sdot(
    int64_t                          n,
    const float*                     x,
    int64_t                          incx,
    const float*                     y,
    int64_t                          incy,
    float*                           out,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Sum the products of two strided vectors in fixed chunk order.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param x First vector.
 *  @param incx First stride.
 *  @param y Second vector.
 *  @param incy Second stride.
 *  @param out Output sum. Empty input produces zero.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a null output, a workspace or extent error,
 * or the executor status.
 *  @par Example
 *  @code{.c}
 *  double x[] = {2, 3}, y[] = {1, 2}, sum;
 *  datamunge_nn_ddot(2, x, 1, y, 1, &sum, NULL);
 *  // sum is 8
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_ddot(
    int64_t                          n,
    const double*                    x,
    int64_t                          incx,
    const double*                    y,
    int64_t                          incy,
    double*                          out,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Add a scaled vector to another vector.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param alpha Input multiplier.
 *  @param x Input vector.
 *  @param incx Input stride.
 *  @param y Destination vector.
 *  @param incy Destination stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  float x[] = {2}, y[] = {3};
 *  datamunge_nn_saxpy(1, 2, x, 1, y, 1, NULL);
 *  // y[0] is 7
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_saxpy(
    int64_t                          n,
    float                            alpha,
    const float*                     x,
    int64_t                          incx,
    float*                           y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Add a scaled vector to another vector.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param alpha Input multiplier.
 *  @param x Input vector.
 *  @param incx Input stride.
 *  @param y Destination vector.
 *  @param incy Destination stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  double x[] = {2}, y[] = {3};
 *  datamunge_nn_daxpy(1, 2, x, 1, y, 1, NULL);
 *  // y[0] is 7
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_daxpy(
    int64_t                          n,
    double                           alpha,
    const double*                    x,
    int64_t                          incx,
    double*                          y,
    int64_t                          incy,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Multiply a strided vector in place.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param alpha Multiplier.
 *  @param x Vector to update.
 *  @param incx Element stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  float x[] = {3};
 *  datamunge_nn_sscal(1, 2, x, 1, NULL);
 *  // x[0] is 6
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_sscal(
    int64_t                          n,
    float                            alpha,
    float*                           x,
    int64_t                          incx,
    const datamunge_nn_BlasExecutor* executor);

/** @brief Multiply a strided vector in place.
 * Vector pointers address their first logical element, including when a stride is negative.
 *  @param n Element count.
 *  @param alpha Multiplier.
 *  @param x Vector to update.
 *  @param incx Element stride.
 *  @param executor Borrowed synchronous executor, or null for inline execution.
 *  @return DATAMUNGE_OK, a workspace or extent error, or the executor status.
 *  @par Example
 *  @code{.c}
 *  double x[] = {3};
 *  datamunge_nn_dscal(1, 2, x, 1, NULL);
 *  // x[0] is 6
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_dscal(
    int64_t                          n,
    double                           alpha,
    double*                          x,
    int64_t                          incx,
    const datamunge_nn_BlasExecutor* executor);

DATAMUNGE_C_END
#endif
