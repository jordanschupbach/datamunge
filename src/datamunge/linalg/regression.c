/** @file regression.c
 *  @brief Instantiates regression_impl.h: dense for double, float and long double; sparse for
 *         double and float (the sparse.h element types). */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/linalg/regression.h>

#include <math.h>

#define DM_T double
#define DM_S f64
#define DM_SQRT sqrt
#define DM_SPARSE 0
#include "regression_impl.h"

#define DM_T float
#define DM_S f32
#define DM_SQRT sqrtf
#define DM_SPARSE 0
#include "regression_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_SQRT sqrtl
#define DM_SPARSE 0
#include "regression_impl.h"

#define DM_T double
#define DM_S f64
#define DM_SQRT sqrt
#define DM_SPARSE 1
#include "regression_impl.h"

#define DM_T float
#define DM_S f32
#define DM_SQRT sqrtf
#define DM_SPARSE 1
#include "regression_impl.h"
