/** @file decompositions.c
 *  @brief Instantiates decompositions_impl.h for double, float and long double. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define DM_T double
#define DM_S f64
#define DM_SQRT sqrt
#define DM_FABS fabs
#define DM_HYPOT hypot
#define DM_EPS DBL_EPSILON
#define DM_INF ((double)INFINITY)
#include "decompositions_impl.h"

#define DM_T float
#define DM_S f32
#define DM_SQRT sqrtf
#define DM_FABS fabsf
#define DM_HYPOT hypotf
#define DM_EPS FLT_EPSILON
#define DM_INF INFINITY
#include "decompositions_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_SQRT sqrtl
#define DM_FABS fabsl
#define DM_HYPOT hypotl
#define DM_EPS LDBL_EPSILON
#define DM_INF ((long double)INFINITY)
#include "decompositions_impl.h"
