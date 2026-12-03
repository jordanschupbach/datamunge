#pragma once
/// @file vincenty.hpp
/// @brief Checked native vincenty and actual producing diagnostics.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <datamunge/algorithms/vincenty.h>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <stdexcept>
#include <vector>
namespace datamunge::algorithms {
/// @brief Actual Vincenty inverse outcome, including unresolved status.
/// @par Example
/// @code
/// dm::algorithms::VincentyResult r{};
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VincentyResult {
  double distance_m{0};    ///< WGS84 geodesic metres if converged, NaN otherwise.
  int    iterations{0};    ///< Actual fixed-point updates,0 for detected coincident points.
  bool   converged{false}; ///< Lambda update tolerance reached, not a certified error bound.
};
/// @brief Actual auxiliary-longitude fixed-point update.
/// @par Example
/// @code
/// dm::algorithms::VincentyStep r{};
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VincentyStep {
  double before{0}; ///< Actual lambda input, radians.
  double after{0};  ///< Actual lambda output, radians.
  double delta{0};  ///< Actual absolute update, radians.
};
/// @brief Actual Vincenty result with bounded optional history.
/// @par Example
/// @code
/// auto r=dm::algorithms::vincenty_work(0,0,0,1);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VincentyWork {
  VincentyResult            result; ///< Actual final status and valid distance.
  std::vector<VincentyStep> steps;  ///< First max_records actual updates.
};
/// @brief Solve the WGS84 inverse problem with actual lambda updates.
/// Longitude difference reduced modulo360. Coincident geographic poles are detected. Near-antipodal fixed points may fail to converge; no spherical fallback is substituted. O(max_iter) work and O(max_records) history; calls independent.
/// @param lat1_deg Finite source latitude in[-90,90].
/// @param lon1_deg Finite source longitude in[-180,180].
/// @param lat2_deg Finite target latitude in[-90,90].
/// @param lon2_deg Finite target longitude in[-180,180].
/// @param max_iter Positive update cap<=1000000, default200.
/// @param tol Finite positive lambda-update tolerance radians, default1e-12.
/// @param max_records Actual update records retained, default0; <=1000000.
/// @return Valid metres only when converged; NaN on iteration exhaustion.
/// @throws std::invalid_argument Invalid coordinates, cap or tolerance.
/// @throws std::length_error Too many history records.
/// @par Example
/// @code
/// auto r=dm::algorithms::vincenty_work(0,0,0,1,200,1e-12,10);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline VincentyWork vincenty_work(
    double      lat1_deg,
    double      lon1_deg,
    double      lat2_deg,
    double      lon2_deg,
    int         max_iter    = 200,
    double      tol         = 1e-12,
    std::size_t max_records = 0) {
  datamunge_algorithms_VincentyWork c{};
  base::check(datamunge_algorithms_vincenty_work(
      lat1_deg, lon1_deg, lat2_deg, lon2_deg, max_iter, tol, max_records, &c));
  struct Free {
    datamunge_algorithms_VincentyWork* p;
    ~Free() { datamunge_algorithms_VincentyWork_free(p); }
  } guard{&c};
  VincentyWork work;
  work.result = {c.result.distance_m, c.result.iterations, c.result.converged != 0};
  work.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i)
    work.steps.push_back({c.steps[i].before, c.steps[i].after, c.steps[i].delta});
  return work;
}

/// @brief Return the same checked Vincenty inverse outcome.
/// @param lat1_deg Finite source latitude in[-90,90].
/// @param lon1_deg Finite source longitude in[-180,180].
/// @param lat2_deg Finite target latitude in[-90,90].
/// @param lon2_deg Finite target longitude in[-180,180].
/// @param max_iter Positive update cap<=1000000, default200.
/// @param tol Finite positive lambda-update tolerance radians, default1e-12.
/// @return Actual distance/status; NaN distance if unresolved.
/// @throws std::invalid_argument Invalid coordinates or iteration controls.
/// @par Example
/// @code
/// auto r=dm::algorithms::vincenty_inverse(0,0,0,1);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline VincentyResult vincenty_inverse(
    double lat1_deg,
    double lon1_deg,
    double lat2_deg,
    double lon2_deg,
    int    max_iter = 200,
    double tol      = 1e-12) {
  datamunge_algorithms_VincentyResult c;
  base::check(
      datamunge_algorithms_vincenty_inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg, max_iter, tol, &c));
  return {c.distance_m, c.iterations, c.converged != 0};
}
/// @brief Compute a spherical great-circle comparison distance.
/// Clamps the computed haversine to[0,1] against rounding at antipodes; O(1), calls independent.
/// @param lat1_deg Finite source latitude in[-90,90].
/// @param lon1_deg Finite source longitude in[-180,180].
/// @param lat2_deg Finite target latitude in[-90,90].
/// @param lon2_deg Finite target longitude in[-180,180].
/// @param radius_m Finite positive sphere radius metres, default6371000.
/// @return Spherical distance metres, not ellipsoid ground truth.
/// @throws std::invalid_argument Invalid coordinates or radius.
/// @par Example
/// @code
/// double d=dm::algorithms::haversine_distance(0,0,0,1);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline double haversine_distance(
    double lat1_deg,
    double lon1_deg,
    double lat2_deg,
    double lon2_deg,
    double radius_m = 6371000.0) {
  double out = 0;
  base::check(datamunge_algorithms_haversine_distance(
      lat1_deg, lon1_deg, lat2_deg, lon2_deg, radius_m, &out));
  return out;
}

} // namespace datamunge::algorithms
