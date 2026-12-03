/** @file dense_matrix.c
 *  @brief Instantiates the dense kernels (dense_matrix_impl.h) for every element type. */
#include <datamunge/linalg/dense_matrix.h>
#include <math.h>

#define DM_T double
#define DM_S f64
#define DM_NORMS 1
#define DM_SQRT sqrt
#define DM_FABS fabs
#include "dense_matrix_impl.h"

#define DM_T float
#define DM_S f32
#define DM_NORMS 1
#define DM_SQRT sqrtf
#define DM_FABS fabsf
#include "dense_matrix_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_NORMS 1
#define DM_SQRT sqrtl
#define DM_FABS fabsl
#include "dense_matrix_impl.h"

#define DM_T int64_t
#define DM_S i64
#include "dense_matrix_impl.h"

#define DM_T int32_t
#define DM_S i32
#include "dense_matrix_impl.h"

#define DM_T size_t
#define DM_S sz
#include "dense_matrix_impl.h"

#define DM_T uint8_t
#define DM_S u8
#include "dense_matrix_impl.h"
