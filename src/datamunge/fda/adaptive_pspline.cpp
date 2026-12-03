/// @file adaptive_pspline.cpp
/// @brief C++ wrappers over the C API in adaptive_pspline.h.
#include <datamunge/fda/adaptive_pspline.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/adaptive_pspline.h>
#include <datamunge/plot/plot.hpp>

#include "../plot/detail/builder.hpp"

#include <cstddef>

namespace datamunge::fda {

#define DM_SAME_FIELD(T, C, f) static_assert(offsetof(T, f) == offsetof(C, f))
static_assert(sizeof(AdaptiveSplineOptions) == sizeof(datamunge_fda_AdaptiveSplineOptions));
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, degree);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, root_basis);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, max_depth);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, max_splits);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, min_child_observations);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, lambda);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, lower);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, upper);
DM_SAME_FIELD(AdaptiveSplineOptions, datamunge_fda_AdaptiveSplineOptions, truncated);
static_assert(sizeof(AdaptiveSplineTuning) == sizeof(datamunge_fda_AdaptiveSplineTuning));
DM_SAME_FIELD(AdaptiveSplineTuning, datamunge_fda_AdaptiveSplineTuning, splits);
DM_SAME_FIELD(AdaptiveSplineTuning, datamunge_fda_AdaptiveSplineTuning, lambda);
DM_SAME_FIELD(AdaptiveSplineTuning, datamunge_fda_AdaptiveSplineTuning, validation_mse);
DM_SAME_FIELD(AdaptiveSplineTuning, datamunge_fda_AdaptiveSplineTuning, fitted);
DM_SAME_FIELD(AdaptiveSplineTuning, datamunge_fda_AdaptiveSplineTuning, selected);
static_assert(sizeof(AdaptiveSplineCell) == sizeof(datamunge_fda_AdaptiveSplineCell));
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, id);
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, parent);
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, depth);
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, lower);
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, upper);
DM_SAME_FIELD(AdaptiveSplineCell, datamunge_fda_AdaptiveSplineCell, split);
static_assert(sizeof(AdaptiveSplineCandidate) == sizeof(datamunge_fda_AdaptiveSplineCandidate));
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, step);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, cell);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, observations);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, mse_before);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, mse_after);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, gain);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, fitted);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, selected);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, lambda);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, mean_curvature_squared);
DM_SAME_FIELD(AdaptiveSplineCandidate, datamunge_fda_AdaptiveSplineCandidate, priority);
static_assert(sizeof(AdaptiveSplineStep) == sizeof(datamunge_fda_AdaptiveSplineStep));
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, splits);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, parameters);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, training_mse);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, validation_mse);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, roughness);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, objective);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, refined_cell);
DM_SAME_FIELD(AdaptiveSplineStep, datamunge_fda_AdaptiveSplineStep, lambda);
#undef DM_SAME_FIELD

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief C copy of C++ options.
datamunge_fda_AdaptiveSplineOptions c(const AdaptiveSplineOptions& o) noexcept {
  return datamunge_fda_AdaptiveSplineOptions{o.degree, o.root_basis, o.max_depth, o.max_splits,
                                             o.min_child_observations, o.lambda, o.lower, o.upper, o.truncated};
}

/// @brief C++ copy of C options.
AdaptiveSplineOptions cpp(const datamunge_fda_AdaptiveSplineOptions& o) noexcept {
  AdaptiveSplineOptions r;
  r.degree = o.degree;
  r.root_basis = o.root_basis;
  r.max_depth = o.max_depth;
  r.max_splits = o.max_splits;
  r.min_child_observations = o.min_child_observations;
  r.lambda = o.lambda;
  r.lower = o.lower;
  r.upper = o.upper;
  r.truncated = o.truncated;
  return r;
}

/// @brief Copies a C array of layout-identical records into a vector.
template <class T, class C>
std::vector<T> records(const C* p, std::size_t n) {
  const auto* first = reinterpret_cast<const T*>(p);
  return n ? std::vector<T>(first, first + n) : std::vector<T>{};
}

/// @brief A C fit released on scope exit.
struct CFit {
  datamunge_fda_AdaptiveSplineFit f{}; ///< The C record.
  CFit() = default;
  CFit(const CFit&) = delete;
  CFit& operator=(const CFit&) = delete;
  ~CFit() { datamunge_fda_AdaptiveSplineFit_clear(&f); }

  /// @brief The owned C++ fit.
  AdaptiveSplineFit take() const {
    AdaptiveSplineFit r;
    r.basis = BSplineBasis(f.degree, std::vector<double>(f.knots, f.knots + f.knot_count));
    r.coefficients = records<double>(f.coefficients, f.n_coefficients);
    r.options = cpp(f.options);
    r.splits = records<int>(f.splits, f.n_splits);
    r.cells = records<AdaptiveSplineCell>(f.cells, f.n_cells);
    r.path = records<AdaptiveSplineStep>(f.path, f.n_path);
    r.candidates = records<AdaptiveSplineCandidate>(f.candidates, f.n_candidates);
    r.tuning = records<AdaptiveSplineTuning>(f.tuning, f.n_tuning);
    r.fit_evaluations = f.fit_evaluations;
    r.parameters = f.parameters;
    r.failed_candidates = f.failed_candidates;
    r.training_mse = f.training_mse;
    r.validation_mse = f.validation_mse;
    r.roughness = f.roughness;
    return r;
  }
};

/// @brief Borrowed C view of a C++ basis.
datamunge_fda_BSplineBasisView view(const BSplineBasis& b) noexcept {
  return datamunge_fda_BSplineBasisView{b.degree(), b.knots().data(), b.knots().size(), b.basis_size()};
}

} // namespace

std::vector<double> AdaptiveSplineFit::predict(const std::vector<double>& x) const {
  const auto b = view(basis);
  std::vector<double> result(x.size());
  base::check(datamunge_fda_adaptive_spline_predict(&b, coefficients.data(), coefficients.size(), x.data(), x.size(),
                                                    result.data()));
  return result;
}

std::vector<double> AdaptiveSplineFit::derivative(const std::vector<double>& x, int order) const {
  const auto b = view(basis);
  std::vector<double> result(x.size());
  base::check(datamunge_fda_adaptive_spline_derivative(&b, coefficients.data(), coefficients.size(), x.data(),
                                                       x.size(), order, result.data()));
  return result;
}

void AdaptiveSplineFit::save_mesh_svg(const std::string& path, const std::string& title) const {
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_fda_adaptive_spline_mesh_plot(
        b.c(), reinterpret_cast<const datamunge_fda_AdaptiveSplineCell*>(cells.data()), cells.size(), options.lower,
        options.upper, base::text(title)));
  }
  p.save_svg(path);
}

AdaptiveSplineFit fit_hierarchical_pspline(
    const std::vector<double>&   x,
    const std::vector<double>&   y,
    const AdaptiveSplineOptions& o,
    const std::vector<int>&      splits) {
  const auto co = c(o);
  CFit r;
  base::check(datamunge_fda_fit_hierarchical_pspline(x.data(), x.size(), y.data(), y.size(), &co, splits.data(),
                                                     splits.size(), &r.f));
  return r.take();
}

AdaptiveSplineFit fit_adaptive_pspline(
    const std::vector<double>&   x,
    const std::vector<double>&   y,
    const std::vector<double>&   vx,
    const std::vector<double>&   vy,
    const AdaptiveSplineOptions& o) {
  const auto co = c(o);
  CFit r;
  base::check(datamunge_fda_fit_adaptive_pspline(x.data(), x.size(), y.data(), y.size(), vx.data(), vx.size(),
                                                 vy.data(), vy.size(), &co, &r.f));
  return r.take();
}

AdaptiveSplineFit fit_joint_adaptive_pspline(
    const std::vector<double>&        x,
    const std::vector<double>&        y,
    const std::vector<double>&        vx,
    const std::vector<double>&        vy,
    const JointAdaptiveSplineOptions& search) {
  datamunge_fda_JointAdaptiveSplineOptions s{};
  s.spline = c(search.spline);
  s.lambdas = search.lambdas.data();
  s.n_lambdas = search.lambdas.size();
  s.lambda_refinements = search.lambda_refinements;
  s.curvature_priority = search.curvature_priority;
  CFit r;
  base::check(datamunge_fda_fit_joint_adaptive_pspline(x.data(), x.size(), y.data(), y.size(), vx.data(), vx.size(),
                                                       vy.data(), vy.size(), &s, &r.f));
  return r.take();
}

} // namespace datamunge::fda
