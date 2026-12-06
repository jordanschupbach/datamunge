/** @file blas_avx512.c
 *  @brief In-house BLAS kernels for the avx512 instruction set. */
#include "blas_dispatch.h"
#include "blas_impl.h"

#if defined(DATAMUNGE_BLAS_X86)
#include <math.h>
#include <string.h>

#if defined(__clang__)
#pragma clang attribute push( \
    __attribute__((target("avx512f,avx512vl,avx512dq,avx512bw,fma"))), apply_to = function)
#pragma clang fp contract(fast)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512vl,avx512dq,avx512bw,fma")
#pragma GCC optimize("fp-contract=fast")
#endif
#define BLAS_BYTES 64
#define BLAS_ISA "avx512"
#define BLAS_KERNELS datamunge_nn_blas_avx512
#include "blas_isa_impl.h"
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
