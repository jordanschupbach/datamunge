/** @file blas_avx2.c
 *  @brief In-house BLAS kernels for the avx2 instruction set. */
#include "blas_dispatch.h"
#include "blas_impl.h"

#if defined(DATAMUNGE_BLAS_X86)
#include <math.h>
#include <string.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#pragma clang fp        contract(fast)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#pragma GCC optimize("fp-contract=fast")
#endif
#define BLAS_BYTES 32
#define BLAS_ISA "avx2"
#define BLAS_KERNELS datamunge_nn_blas_avx2
#include "blas_isa_impl.h"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
