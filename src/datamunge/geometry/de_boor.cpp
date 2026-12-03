/// @file de_boor.cpp
/// @brief C++ API over the C de Boor recurrence (datamunge/geometry/de_boor.h).
#include <datamunge/geometry/de_boor.h>
#include <datamunge/geometry/de_boor.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <type_traits>

namespace datamunge::geometry {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
static_assert(sizeof(DeBoorStep) == sizeof(datamunge_geometry_DeBoorStep) && std::is_standard_layout_v<DeBoorStep>);
static_assert(offsetof(DeBoorStep, round) == offsetof(datamunge_geometry_DeBoorStep, round));
static_assert(offsetof(DeBoorStep, local_index) == offsetof(datamunge_geometry_DeBoorStep, local_index));
static_assert(offsetof(DeBoorStep, control_index) == offsetof(datamunge_geometry_DeBoorStep, control_index));
static_assert(offsetof(DeBoorStep, left_knot) == offsetof(datamunge_geometry_DeBoorStep, left_knot));
static_assert(offsetof(DeBoorStep, right_knot) == offsetof(datamunge_geometry_DeBoorStep, right_knot));
static_assert(offsetof(DeBoorStep, alpha) == offsetof(datamunge_geometry_DeBoorStep, alpha));
static_assert(offsetof(DeBoorStep, point) == offsetof(datamunge_geometry_DeBoorStep, point));

namespace {
/// @brief Borrowed C view of a spline's storage.
datamunge_geometry_DeBoorSpline view(int degree, const std::vector<double>& knots,
                                     const std::vector<Point2D>& control) noexcept {
  return {degree, knots.data(), knots.size(), reinterpret_cast<const datamunge_geometry_Point2D*>(control.data()),
          control.size()};
}
/// @brief C++ point of a C point.
Point2D cpp(const datamunge_geometry_Point2D& p) noexcept { return {p.x, p.y}; }
} // namespace

DeBoorSpline::DeBoorSpline(int degree, std::vector<double> knots, std::vector<Point2D> control)
    : degree_(degree), knots_(std::move(knots)), control_(std::move(control)) {
  const auto v = view(degree_, knots_, control_);
  base::check(datamunge_geometry_DeBoorSpline_check(&v));
}

std::pair<double, double> DeBoorSpline::domain() const noexcept {
  const auto v = view(degree_, knots_, control_);
  double lo = 0, hi = 0;
  datamunge_geometry_DeBoorSpline_domain(&v, &lo, &hi);
  return {lo, hi};
}

std::size_t DeBoorSpline::find_span(double t) const {
  const auto v = view(degree_, knots_, control_);
  std::size_t span = 0;
  base::check(datamunge_geometry_DeBoorSpline_find_span(&v, t, &span));
  return span;
}

Point2D DeBoorSpline::evaluate(double t) const {
  const auto v = view(degree_, knots_, control_);
  datamunge_geometry_Point2D p{};
  base::check(datamunge_geometry_DeBoorSpline_evaluate(&v, t, &p));
  return cpp(p);
}

DeBoorTrace DeBoorSpline::trace(double t) const {
  const auto v = view(degree_, knots_, control_);
  datamunge_geometry_DeBoorTrace c{};
  base::check(datamunge_geometry_DeBoorSpline_trace(&v, t, &c));
  struct Owner {
    datamunge_geometry_DeBoorTrace* p;
    ~Owner() { datamunge_geometry_DeBoorTrace_free(p); }
  } owner{&c};
  DeBoorTrace result;
  result.degree = c.degree;
  result.span = c.span;
  result.parameter = c.parameter;
  result.point = cpp(c.point);
  const auto* first = reinterpret_cast<const DeBoorStep*>(c.steps);
  result.steps.assign(first, first + c.nsteps);
  return result;
}

std::vector<Point2D> DeBoorSpline::sample(int samples) const {
  const auto v = view(degree_, knots_, control_);
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_DeBoorSpline_sample(&v, samples, &p));
  base::CBuffer<datamunge_geometry_Point2D> owned(p);
  const auto* first = reinterpret_cast<const Point2D*>(p);
  return std::vector<Point2D>(first, first + samples);
}

dstruct::DataFrame DeBoorSpline::sample_table(const std::vector<double>& parameters) const {
  const auto v = view(degree_, knots_, control_);
  const std::size_t n = parameters.size();
  std::vector<double> span(n), first(n), x(n), y(n);
  base::check(datamunge_geometry_DeBoorSpline_sample_table(&v, parameters.data(), n, span.data(), first.data(),
                                                           x.data(), y.data()));
  dstruct::DataFrame table;
  table.add_column("t", parameters);
  table.add_column("span", span);
  table.add_column("first_control", first);
  table.add_column("last_control", span);
  table.add_column("x", x);
  table.add_column("y", y);
  return table;
}

dstruct::DataFrame DeBoorTrace::table() const {
  std::vector<double> round, local, control, left, right, alpha, x, y;
  for (const auto& step : steps) {
    round.push_back(static_cast<double>(step.round));
    local.push_back(static_cast<double>(step.local_index));
    control.push_back(static_cast<double>(step.control_index));
    left.push_back(step.left_knot);
    right.push_back(step.right_knot);
    alpha.push_back(step.alpha);
    x.push_back(step.point.x);
    y.push_back(step.point.y);
  }
  dstruct::DataFrame table;
  table.add_column("round", round);
  table.add_column("local", local);
  table.add_column("control", control);
  table.add_column("left_knot", left);
  table.add_column("right_knot", right);
  table.add_column("alpha", alpha);
  table.add_column("x", x);
  table.add_column("y", y);
  return table;
}

graphics::RPlot DeBoorTrace::plot() const {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_geometry_DeBoorTrace_plot(
        b.c(), degree, parameter, reinterpret_cast<const datamunge_geometry_DeBoorStep*>(steps.data()), steps.size()));
  }
  return plot;
}

graphics::RPlot DeBoorSpline::plot_curve(int samples_per_span) const {
  const auto v = view(degree_, knots_, control_);
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_geometry_DeBoorSpline_plot_curve(b.c(), &v, samples_per_span));
  }
  return plot;
}

} // namespace datamunge::geometry
