#pragma once
/// @file ray_box.hpp
/// @brief C++ ray adapters for native slab-overlap tests.
#include <cstdint>
#include <datamunge/cad/math.hpp>

#include "ray_box.h"

namespace datamunge::cad::detail {
/// @brief Per-query ray state with reciprocal directions shared by all visited bounds.
struct BoundsRay {
  const Vec3d&            origin;    ///< Borrowed ray origin.
  const Vec3d&            direction; ///< Borrowed ray direction.
  datamunge_cad_BoundsRay cache;     ///< Native parallel flags and reciprocals.

  /// @brief Caches the three direction components for the borrowed ray.
  /// @tparam RayType A ray with Vec3d origin and direction members.
  /// @param source Borrowed ray, valid for the synchronous query.
  template<class RayType>
  explicit BoundsRay(const RayType& source) : origin(source.origin), direction(source.direction) {
    const double components[] = {direction.x, direction.y, direction.z};
    cache                     = datamunge_cad_bounds_ray(components);
  }
};

/// @brief Adapts world coordinates and a C++ ray to the baseline slab test.
/// @tparam RayType A ray with Vec3d origin and direction members.
template<class RayType>
static inline bool
box_division(const Vec3d& lo, const Vec3d& hi, const RayType& ray, double near, double far) {
  const double lower[] = {lo.x, lo.y, lo.z}, upper[] = {hi.x, hi.y, hi.z};
  const double origin[]    = {ray.origin.x, ray.origin.y, ray.origin.z};
  const double direction[] = {ray.direction.x, ray.direction.y, ray.direction.z};
  return datamunge_cad_box_division(lower, upper, origin, direction, near, far) != 0;
}

/// @brief Maps an endpoint to its increasing binary64 rank.
static inline std::uint64_t ordered_endpoint(double value) {
  return datamunge_cad_ordered_ray_endpoint(value);
}

/// @brief Tests whether two endpoints are separated by at most sixteen representable steps.
static inline bool uncertain_endpoints(double a, double b) {
  return datamunge_cad_uncertain_ray_endpoints(a, b) != 0;
}

/// @brief Adapts world coordinates and a C++ ray to the cached slab test.
static inline bool
box_reciprocal(const Vec3d& lo, const Vec3d& hi, const BoundsRay& q, double near, double far) {
  const double lower[] = {lo.x, lo.y, lo.z}, upper[] = {hi.x, hi.y, hi.z};
  const double origin[] = {q.origin.x, q.origin.y, q.origin.z};
  const auto   decision = datamunge_cad_box_filter(lower, upper, origin, &q.cache, near, far);
  if (decision == DATAMUNGE_CAD_BOX_UNDECIDED) {
    const double direction[] = {q.direction.x, q.direction.y, q.direction.z};
    return datamunge_cad_box_division(lower, upper, origin, direction, near, far) != 0;
  }
  return decision == DATAMUNGE_CAD_BOX_OVERLAP;
}
} // namespace datamunge::cad::detail
