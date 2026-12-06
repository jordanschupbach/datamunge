/** @file blas_isa_impl.h
 *  @brief Instantiate both packed BLAS precisions and the kernel table for one ISA. */
#if defined(__GNUC__) || defined(__clang__)
#define BLAS_INLINE static inline __attribute__((always_inline))
#define BLAS_PREFETCH(p) __builtin_prefetch((p), 1, 3)
#define BLAS_UNROLL(n) BLAS_PRAGMA(GCC unroll n)
#define BLAS_PRAGMA(p) _Pragma(#p)
#else
#define BLAS_INLINE static inline
#define BLAS_PREFETCH(p) ((void)(p))
#define BLAS_UNROLL(n)
#endif

typedef int64_t I64;

#define BLAS_DOUBLE 0
#define BLAS_SCALAR float
#define BLAS_NAME(name) blas_f32_##name
#include "blas_kernels.h"
#undef BLAS_NAME
#undef BLAS_SCALAR
#undef BLAS_DOUBLE

#define BLAS_DOUBLE 1
#define BLAS_SCALAR double
#define BLAS_NAME(name) blas_f64_##name
#include "blas_kernels.h"
#undef BLAS_NAME
#undef BLAS_SCALAR
#undef BLAS_DOUBLE

/** @brief Both precisions of the configured register-width kernels. */
static const datamunge_nn_BlasKernels kernels = {
    .name         = BLAS_ISA,
    .sgemm        = blas_f32_gemm_packed,
    .dgemm        = blas_f64_gemm_packed,
    .sgemm_mt     = blas_f32_gemm_packed_mt,
    .dgemm_mt     = blas_f64_gemm_packed_mt,
    .sgemv        = blas_f32_gemv_kernel,
    .dgemv        = blas_f64_gemv_kernel,
    .sdot         = blas_f32_dot_kernel,
    .ddot         = blas_f64_dot_kernel,
    .saxpy        = blas_f32_axpy_kernel,
    .daxpy        = blas_f64_axpy_kernel,
    .sscal        = blas_f32_scal_kernel,
    .dscal        = blas_f64_scal_kernel,
    .dgemv_pair   = blas_f64_gemv_pair_kernel,
    .dtrsm_rows   = blas_f64_trsm_rows_kernel,
    .dpotrf_small = blas_f64_potrf_small_kernel,
};

const datamunge_nn_BlasKernels* BLAS_KERNELS(void) {
  return &kernels;
}
