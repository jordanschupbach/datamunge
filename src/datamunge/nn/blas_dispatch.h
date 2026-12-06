/** @file blas_dispatch.h
 *  @brief Private C ABI for the in-house BLAS instruction sets and workspaces. */
#ifndef DATAMUNGE_NN_BLAS_DISPATCH_H
#define DATAMUNGE_NN_BLAS_DISPATCH_H

#include <datamunge/nn/blas.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Length of a fixed DOT reduction chunk. */
enum { DATAMUNGE_NN_DOT_CHUNK = 1 << 13 };

/** @brief Distinct workspace slots, borrowed for a call and reusable by the owning thread. */
typedef enum datamunge_nn_BlasSlot {
  BLAS_SERIAL_A, /**< Private A panel on the serial driver. */
  BLAS_SERIAL_B, /**< Private B panel on the serial driver. */
  BLAS_SHARED_B, /**< B panel shared by workers for the current product. */
  BLAS_WORKER_A, /**< Private A panel for the current worker. */
  BLAS_PARTIALS, /**< Partial products for a split along depth. */
  BLAS_SLOT_COUNT
} datamunge_nn_BlasSlot;

/** @brief Provide bytes of 64-byte-aligned storage for the given slot on the calling thread. */
typedef datamunge_status (*datamunge_nn_BlasScratch)(
    datamunge_nn_BlasSlot slot,
    size_t                bytes,
    void**                out,
    void*                 userdata);

/** @brief Allocator for panels borrowed from one call or worker. */
typedef struct datamunge_nn_BlasMemory {
  datamunge_nn_BlasScratch get;
  void*                    userdata;
  void (*release)(void* storage, void* userdata); /**< Optional return of a borrowed slot. */
} datamunge_nn_BlasMemory;

/// One kernel set: entry points that run on the calling thread, plus the threaded GEMMs.
typedef struct datamunge_nn_BlasKernels {
  const char* name;
  datamunge_status (*sgemm)(
      bool,
      bool,
      int64_t,
      int64_t,
      int64_t,
      float,
      const float*,
      int64_t,
      const float*,
      int64_t,
      float,
      float*,
      int64_t,
      const datamunge_nn_BlasMemory*);
  datamunge_status (*dgemm)(
      bool,
      bool,
      int64_t,
      int64_t,
      int64_t,
      double,
      const double*,
      int64_t,
      const double*,
      int64_t,
      double,
      double*,
      int64_t,
      const datamunge_nn_BlasMemory*);
  /// GEMM split over `threads` pool tasks sharing each packed block of op(B);
  /// identical results for every thread count.
  datamunge_status (*sgemm_mt)(
      bool,
      bool,
      int64_t,
      int64_t,
      int64_t,
      float,
      const float*,
      int64_t,
      const float*,
      int64_t,
      float,
      float*,
      int64_t,
      int64_t,
      const datamunge_nn_BlasExecutor*,
      const datamunge_nn_BlasMemory*);
  datamunge_status (*dgemm_mt)(
      bool,
      bool,
      int64_t,
      int64_t,
      int64_t,
      double,
      const double*,
      int64_t,
      const double*,
      int64_t,
      double,
      double*,
      int64_t,
      int64_t,
      const datamunge_nn_BlasExecutor*,
      const datamunge_nn_BlasMemory*);
  void (*sgemv)(
      bool,
      int64_t,
      int64_t,
      float,
      const float*,
      int64_t,
      const float*,
      int64_t,
      float,
      float*,
      int64_t);
  void (*dgemv)(
      bool,
      int64_t,
      int64_t,
      double,
      const double*,
      int64_t,
      const double*,
      int64_t,
      double,
      double*,
      int64_t);
  float (*sdot)(int64_t, const float*, int64_t, const float*, int64_t);
  double (*ddot)(int64_t, const double*, int64_t, const double*, int64_t);
  void (*saxpy)(int64_t, float, const float*, int64_t, float*, int64_t);
  void (*daxpy)(int64_t, double, const double*, int64_t, double*, int64_t);
  void (*sscal)(int64_t, float, float*, int64_t);
  void (*dscal)(int64_t, double, double*, int64_t);
  /// y += alpha A^T x and t += alpha A z in one pass over the row-major [m, n] A (unit strides).
  void (*dgemv_pair)(
      int64_t,
      int64_t,
      double,
      const double*,
      int64_t,
      const double*,
      const double*,
      double*,
      double*);
  /// Forward substitution on the rows of Y [m, w] (row stride ldy) with the triangle
  /// L(j, p) = l[j * rs + p * cs] (strides may be negative; unit: L(j, j) = 1):
  /// Y_j = (Y_j - sum_{p<j} L(j, p) Y_p) / L(j, j) in order of j.
  void (*dtrsm_rows)(int64_t, int64_t, const double*, int64_t, int64_t, bool, double*, int64_t);
  /// Lower Cholesky factor of the lower triangle of a [n, n] (row stride lda) into the lower
  /// triangle of l (row stride ldl; may alias a), with n * (n + 8) + 8 values of work; false if not
  /// positive definite. For the small blocks of the factorizations.
  bool (*dpotrf_small)(int64_t, const double*, int64_t, double*, int64_t, double*);
} datamunge_nn_BlasKernels;

/** @brief Return the current kernel set, choosing a supported ISA on first use. */
DATAMUNGE_C_API const datamunge_nn_BlasKernels* datamunge_nn_blas_kernels(void);

/** @brief Baseline entry points, available on every CPU. */
const datamunge_nn_BlasKernels* datamunge_nn_blas_generic(void);

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define DATAMUNGE_BLAS_X86 1
/** @brief Entry points for AVX2 and FMA. Call only after checking both features. */
const datamunge_nn_BlasKernels* datamunge_nn_blas_avx2(void);
/** @brief Entry points for AVX-512 F/VL/DQ/BW and FMA. Check these features first. */
const datamunge_nn_BlasKernels* datamunge_nn_blas_avx512(void);
#endif

DATAMUNGE_C_END
#endif
