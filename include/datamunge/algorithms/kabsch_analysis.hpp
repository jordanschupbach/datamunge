#pragma once
/// @file kabsch_analysis.hpp
/// @brief Original rigid-alignment fixture and native equal-scale projected fit graphics.
#include <cmath>
#include <datamunge/algorithms/kabsch.hpp>
#include <datamunge/algorithms/kabsch_analysis.h>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
#include <datamunge/plot/plot.hpp>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Return the original six-point three-dimensional source cloud in input order.
/// Fixed owned data, no randomness or retained references.
/// @return Original source molecule-like control coordinates.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::kabsch_demo_source().size()); // 6
/// @endcode
/// @see kabsch_demo_target()
inline std::vector<Point3> kabsch_demo_source() {
  std::vector<Point3> out(DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS);
  datamunge_algorithms_kabsch_demo_source(out.data()->data());
  return out;
}
/// @brief Generate the original40-degree axis(1,1,1) target with translation(5,-2,1).
/// Rodrigues arithmetic/draw order retain the original report. Deterministic
/// alternating noise is (+n,-n,+n), n=-amplitude on even rows and +amplitude on
/// odd rows; this is not an independent Gaussian noise model. O(6) owned output.
/// @param amplitude Finite nonnegative noise amplitude, default original.02.
/// @return Complete six corresponding target points.
/// @throws std::invalid_argument On negative/nonfinite amplitude.
/// @throws std::overflow_error On nonfinite produced coordinates.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::kabsch_demo_target().size()); // 6
/// @endcode
/// @see kabsch_analyze()
inline std::vector<Point3> kabsch_demo_target(double amplitude = .02) {
  double raw[3 * DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS];
  base::check(datamunge_algorithms_kabsch_demo_target(amplitude, raw));
  std::vector<Point3> out;
  out.reserve(DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS);
  for (std::size_t i = 0; i < DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS; ++i)
    out.push_back({raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]});
  return out;
}
/// @brief Plot actual source/target/aligned xy projections on equal native coordinate scales.
/// No fit or transform replay: aligned points are the producing analysis output.
/// A projection may hide z residuals and never replaces three-dimensional RMSD.
/// Checks complete pair count/finite shape before graphic copies, not provenance.
/// O(n) validation/copied graphic storage, no mutation or retained references.
/// Square720pixel data region on850square canvas; later edits can change scales.
/// @param a Borrowed actual captured paired fit with aligned points.
/// @param max_pairs Complete display pair ceiling, default10000, zero disables optional cap.
/// @return Owned native RPlot ready for title()/save_svg().
/// @throws std::invalid_argument On empty/mismatched/nonfinite arrays or padded-span failure.
/// @throws std::length_error On enabled complete pair ceiling.
/// @throws std::bad_alloc On graphic allocation failure.
/// @par Example
/// @code
/// const auto a=dm::algorithms::kabsch_analyze(dm::algorithms::kabsch_demo_source(),dm::algorithms::kabsch_demo_target());
/// std::print("{}\n",dm::algorithms::kabsch_xy_plot(a).to_svg().empty()); // false
/// @endcode
/// @see KabschAnalysis
graphics::RPlot kabsch_xy_plot(const KabschAnalysis& a, std::size_t max_pairs = 10000);
} // namespace datamunge::algorithms
