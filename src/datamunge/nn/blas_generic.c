/** @file blas_generic.c
 *  @brief In-house BLAS kernels for the generic instruction set. */
#include <math.h>
#include <string.h>

#include "blas_dispatch.h"
#include "blas_impl.h"

#if defined(__clang__)
#pragma clang fp contract(fast)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=fast")
#endif
#define BLAS_BYTES 16
#define BLAS_ISA "generic"
#define BLAS_KERNELS datamunge_nn_blas_generic
#include "blas_isa_impl.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
