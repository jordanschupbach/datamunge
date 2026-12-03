/** @file solvers.c
 *  @brief Instantiates solvers_impl.h for double, float and long double. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/solvers.h>

#include <math.h>

#define DM_T double
#define DM_S f64
#define DM_SQRT sqrt
#define DM_FABS fabs
#include "solvers_impl.h"

#define DM_T float
#define DM_S f32
#define DM_SQRT sqrtf
#define DM_FABS fabsf
#include "solvers_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_SQRT sqrtl
#define DM_FABS fabsl
#include "solvers_impl.h"
