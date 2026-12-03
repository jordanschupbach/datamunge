#pragma once
/// @file tricubic_interpolation.hpp
/// @brief Checked tricubic interpolation operations and producer diagnostics.
#include <cmath>
#include <cstddef>
#include <datamunge/algorithms/bicubic_interpolation.hpp>
#include <datamunge/algorithms/tricubic_interpolation.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <vector>
namespace datamunge::algorithms {
/// @brief Actual tricubic neighborhood and final separable accumulation.
/// @par Example
/// @code
/// dm::algorithms::TricubicWork r; //empty until a query
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
struct TricubicWork {
  double                   value{0}; ///< Actual separable result.
  std::vector<std::size_t> indices;  ///<64 actual clamped flattened sample indices.
  std::vector<double>      weights;  ///<64 actual product weights in l,m,n order.
};
/// @brief Interpolate using Keys cubic convolution with a=-1/2.
/// Relative spacing tolerance1e-10; boundary samples repeat at edges. Interior trilinear reproduction; boundary clamping need not reproduce linear functions. Full input validation O(volume) per call;64-sample query after validation; no shared state.
/// @param xs At least2 finite increasing uniform nodes.
/// @param ys At least2 finite increasing uniform nodes.
/// @param zs At least2 finite increasing uniform nodes.
/// @param v Finite row-major nx*ny*nz volume; at most1000000 cells.
/// @param x Finite query within closed x axis.
/// @param y Finite query within closed y axis.
/// @param z Finite query within closed z axis.
/// @return Actual64 clamped sample indices, weights and result.
/// @throws std::invalid_argument Malformed axes, shape, nonfinite input or out-of-domain query.
/// @throws std::length_error Volume exceeds1000000 samples.
/// @throws std::overflow_error Nonfinite result.
/// @par Example
/// @code
/// std::vector<double> axis{0,1},v(8,3); auto r=dm::algorithms::tricubic_work(axis,axis,axis,v,.5,.5,.5); //3
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline TricubicWork tricubic_work(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& zs,
    const std::vector<double>& v,
    double                     x,
    double                     y,
    double                     z) {
  TricubicWork work;
  work.indices.resize(DATAMUNGE_ALGORITHMS_TRICUBIC_SAMPLES);
  work.weights.resize(DATAMUNGE_ALGORITHMS_TRICUBIC_SAMPLES);
  base::check(datamunge_algorithms_tricubic_work(xs.data(), xs.size(), ys.data(), ys.size(), zs.data(), zs.size(),
                                                 v.data(), v.size(), x, y, z, work.indices.data(),
                                                 work.weights.data(), &work.value));
  return work;
}

/// @brief Return the same checked tricubic producer value.
/// @param xs Uniform x axis.
/// @param ys Uniform y axis.
/// @param zs Uniform z axis.
/// @param v Finite complete volume.
/// @param x In-domain x.
/// @param y In-domain y.
/// @param z In-domain z.
/// @return Interpolated scalar.
/// @throws std::invalid_argument Invalid query or grid.
/// @throws std::length_error Volume limit.
/// @throws std::overflow_error Nonfinite result.
/// @par Example
/// @code
/// std::vector<double> axis{0,1},v(8,3); auto y=dm::algorithms::tricubic_interpolate(axis,axis,axis,v,.5,.5,.5);
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline double tricubic_interpolate(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& zs,
    const std::vector<double>& v,
    double                     x,
    double                     y,
    double                     z) {
  return tricubic_work(xs, ys, zs, v, x, y, z).value;
}
/// @brief Original smooth-volume line experiment and both interpolants.
/// @par Example
/// @code
/// auto r=dm::algorithms::tricubic_example();
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
struct TricubicExample {
  std::vector<double> x;      ///< Original line coordinates -2.5..2.5 at.05 spacing.
  std::vector<double> truth;  ///< Actual analytic field on the line.
  std::vector<double> cubic;  ///< Actual checked tricubic outputs.
  std::vector<double> linear; ///< Actual trilinear8-corner outputs.
};
/// @brief Run the original9-cubed smooth-volume experiment.
/// Grid spacing.7, origin-2.8; field exp(-.08*(x²+y²+z²))*cos(.6x+.4y-.3z); line y.35,z-.5. Boundary clamping is retained; no global cubic-accuracy claim.
/// @return Owned original line, analytic truth, native tricubic and trilinear comparison.
/// @throws std::invalid_argument Internal fixture violates checked grid contract.
/// @throws std::length_error Internal fixture exceeds budget.
/// @throws std::overflow_error Nonfinite result.
/// @par Example
/// @code
/// auto r=dm::algorithms::tricubic_example(); //101 line points
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
TricubicExample tricubic_example();

} // namespace datamunge::algorithms
