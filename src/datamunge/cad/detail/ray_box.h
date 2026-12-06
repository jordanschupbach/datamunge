/** @file ray_box.h
 *  @brief Binary64 ray slab intersection with cached reciprocals and a division fallback.
 */
#ifndef DATAMUNGE_CAD_DETAIL_RAY_BOX_H
#define DATAMUNGE_CAD_DETAIL_RAY_BOX_H

#include <datamunge/base/export.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

DATAMUNGE_C_BEGIN

/** @brief Direction quantities shared by all bounds examined by a ray. */
typedef struct datamunge_cad_BoundsRay {
  double        inverse[3];  /**< Reciprocals of the nonparallel direction components. */
  unsigned char parallel[3]; /**< Nonzero when the component is smaller than 1e-300 in magnitude. */
} datamunge_cad_BoundsRay;

/** @brief Computes a ray's parallel flags and reciprocal directions. */
DATAMUNGE_C_INLINE datamunge_cad_BoundsRay datamunge_cad_bounds_ray(const double direction[3]) {
  const unsigned char           x     = fabs(direction[0]) < 1e-300;
  const unsigned char           y     = fabs(direction[1]) < 1e-300;
  const unsigned char           z     = fabs(direction[2]) < 1e-300;
  const datamunge_cad_BoundsRay cache = {
      {x ? 0.0 : 1.0 / direction[0], y ? 0.0 : 1.0 / direction[1], z ? 0.0 : 1.0 / direction[2]},
      {x, y, z}};
  return cache;
}

/** @brief Maps a binary64 endpoint to its increasing integer rank, preserving signed zero. */
DATAMUNGE_C_INLINE uint64_t datamunge_cad_ordered_ray_endpoint(double value) {
  const uint64_t sign = UINT64_C(1) << 63;
  uint64_t       bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits & sign ? ~bits : bits | sign;
}

/** @brief Reports whether two endpoints are at most sixteen representable steps apart. */
DATAMUNGE_C_INLINE int datamunge_cad_uncertain_ray_endpoints(double a, double b) {
  const uint64_t sign = UINT64_C(1) << 63;
  uint64_t       x, y;
  memcpy(&x, &a, sizeof(x));
  memcpy(&y, &b, sizeof(y));
  // Across zero the rank distance includes the step from negative to positive zero.
  if ((x ^ y) & sign)
    return (x & ~sign) + (y & ~sign) < 16;
  // Equal signs have the same distance in raw bits, in either order. Unsigned
  // wrap maps the difference interval [-16, 16] to [0, 32] after adding 16.
  return x - y + 16 <= 32;
}

/** @brief Computes the baseline slab-overlap decision using division.
 *  @param lo Lower box coordinates.
 *  @param hi Upper box coordinates.
 *  @param origin Ray origin.
 *  @param direction Ray direction.
 *  @param near_clip Inclusive minimum ray parameter.
 *  @param far_clip Inclusive maximum ray parameter.
 *  @return Nonzero when the ray overlaps the box in the given clip interval.
 */
DATAMUNGE_C_INLINE int datamunge_cad_box_division(
    const double lo[3],
    const double hi[3],
    const double origin[3],
    const double direction[3],
    double       near_clip,
    double       far_clip) {
  for (int i = 0; i < 3; ++i) {
    if (fabs(direction[i]) < 1e-300) {
      if (origin[i] < lo[i] || origin[i] > hi[i])
        return 0;
      continue;
    }
    double a = (lo[i] - origin[i]) / direction[i], b = (hi[i] - origin[i]) / direction[i];
    if (a > b) {
      const double tmp = a;
      a                = b;
      b                = tmp;
    }
    // Keep the first endpoint when comparisons are unordered or equal.
    near_clip = a < near_clip ? near_clip : a;
    far_clip  = far_clip < b ? far_clip : b;
    if (far_clip < near_clip)
      return 0;
  }
  return 1;
}

/** @brief Decision from the cached slab filter. */
typedef enum datamunge_cad_BoxOverlap {
  DATAMUNGE_CAD_BOX_DISJOINT, /**< The intervals do not overlap. */
  DATAMUNGE_CAD_BOX_OVERLAP,  /**< The intervals overlap. */
  DATAMUNGE_CAD_BOX_UNDECIDED /**< Use division to resolve rounding or nonfinite endpoints. */
} datamunge_cad_BoxOverlap;

/** @brief Tests ray overlap with cached reciprocals and identifies ambiguous endpoints.
 *  @param lo Lower box coordinates.
 *  @param hi Upper box coordinates.
 *  @param origin Ray origin.
 *  @param cache Cached reciprocals and parallel flags.
 *  @param near_clip Inclusive minimum ray parameter.
 *  @param far_clip Inclusive maximum ray parameter.
 *  @return A decided overlap or a request to evaluate the original division predicate.
 */
DATAMUNGE_C_INLINE datamunge_cad_BoxOverlap datamunge_cad_box_filter(
    const double                   lo[3],
    const double                   hi[3],
    const double                   origin[3],
    const datamunge_cad_BoundsRay* cache,
    double                         near_clip,
    double                         far_clip) {
  for (int i = 0; i < 3; ++i) {
    if (cache->parallel[i]) {
      if (origin[i] < lo[i] || origin[i] > hi[i])
        return DATAMUNGE_CAD_BOX_DISJOINT;
      continue;
    }
    double a = (lo[i] - origin[i]) * cache->inverse[i], b = (hi[i] - origin[i]) * cache->inverse[i];
    if (!isfinite(a) || !isfinite(b))
      return DATAMUNGE_CAD_BOX_UNDECIDED;
    if (a > b) {
      const double tmp = a;
      a                = b;
      b                = tmp;
    }
    near_clip = a < near_clip ? near_clip : a;
    far_clip  = far_clip < b ? far_clip : b;
    if (far_clip < near_clip) {
      return datamunge_cad_uncertain_ray_endpoints(near_clip, far_clip)
                 ? DATAMUNGE_CAD_BOX_UNDECIDED
                 : DATAMUNGE_CAD_BOX_DISJOINT;
    }
  }
  return datamunge_cad_uncertain_ray_endpoints(near_clip, far_clip) ? DATAMUNGE_CAD_BOX_UNDECIDED
                                                                    : DATAMUNGE_CAD_BOX_OVERLAP;
}

/** @brief Tests ray overlap using shared reciprocals and the baseline division fallback.
 *
 *  Near-touching or nonfinite slab intervals use the original clip bounds in the fallback.
 *  @param lo Lower box coordinates.
 *  @param hi Upper box coordinates.
 *  @param origin Ray origin.
 *  @param direction Direction used to build the cache.
 *  @param cache Cached reciprocals and parallel flags.
 *  @param near_clip Inclusive minimum ray parameter.
 *  @param far_clip Inclusive maximum ray parameter.
 *  @return The same overlap decision as datamunge_cad_box_division().
 */
DATAMUNGE_C_INLINE int datamunge_cad_box_reciprocal(
    const double                   lo[3],
    const double                   hi[3],
    const double                   origin[3],
    const double                   direction[3],
    const datamunge_cad_BoundsRay* cache,
    double                         near_clip,
    double                         far_clip) {
  const datamunge_cad_BoxOverlap decision =
      datamunge_cad_box_filter(lo, hi, origin, cache, near_clip, far_clip);
  if (decision == DATAMUNGE_CAD_BOX_UNDECIDED) {
    return datamunge_cad_box_division(lo, hi, origin, direction, near_clip, far_clip);
  }
  return decision == DATAMUNGE_CAD_BOX_OVERLAP;
}

DATAMUNGE_C_END
#endif
