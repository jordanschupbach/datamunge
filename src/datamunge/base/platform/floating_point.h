/** @file floating_point.h
 *  @brief Floating-point limits on compilers whose headers omit C11 constants. */
#ifndef DATAMUNGE_BASE_PLATFORM_FLOATING_POINT_H
#define DATAMUNGE_BASE_PLATFORM_FLOATING_POINT_H

#include <float.h>
#include <math.h>

/** @brief Smallest positive representable double. */
static inline double datamunge_double_true_min(void) {
#ifdef DBL_TRUE_MIN
  return DBL_TRUE_MIN;
#else
  return nextafter(0.0, 1.0);
#endif
}

#endif
