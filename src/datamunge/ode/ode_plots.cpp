/// @file ode_plots.cpp
/// @brief ODE figures (wrapper over ode_plots.h).

#include <datamunge/ode/ode_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/ode/ode_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::ode {

namespace g = graphics;

namespace {

/// @brief Builds into a fresh plot through @p draw.
template <class F>
g::RPlot build_plot(F&& draw) {
  auto p = g::RPlot::create();
  g::detail::Builder b(p);
  base::check(draw(b.c()));
  return p;
}

/// @brief Row views of a solution's states.
std::vector<datamunge_cvec_f64> state_rows(const ODESolution& s) { return g::detail::rows(s.y); }

/// @brief C callback over a C++ exact solution; keeps the last state alive for the C code.
struct ExactBridge {
  const std::function<std::vector<double>(double)>& f; ///< The exact solution.
  std::vector<double> last;                             ///< Its last value.
  static datamunge_status call(void* self, double t, const double** out, std::size_t* n) {
    auto& b = *static_cast<ExactBridge*>(self);
    return base::guard([&] {
      b.last = b.f(t);
      *out = b.last.data();
      *n = b.last.size();
    });
  }
};

/// @brief C derivative table over a C++ RHS (virtual evaluate kept).
struct RHSBridge {
  RHS& rhs;                   ///< Borrowed derivative.
  std::vector<double> state;  ///< Reused copy of the input state.
  std::vector<double> result; ///< Last derivative, kept alive for the C code.
  static datamunge_status call(void* self, double t, const double* y, std::size_t n, const double** out,
                               std::size_t* size) {
    auto& b = *static_cast<RHSBridge*>(self);
    return base::guard([&] {
      b.state.assign(y, y + n);
      b.result = b.rhs.evaluate(t, b.state);
      *out = b.result.data();
      *size = b.result.size();
    });
  }
};

/// @brief C callback over a C++ complex function.
datamunge_status complex_call(void* user, double re, double im, double* out_re, double* out_im) {
  const auto& R = *static_cast<const std::function<std::complex<double>(std::complex<double>)>*>(user);
  return base::guard([&] {
    const auto r = R({re, im});
    *out_re = r.real();
    *out_im = r.imag();
  });
}

} // namespace

g::RPlot plot_ode_solution(const ODESolution& s, const ODESolutionPlotOptions& o) {
  const auto rows = state_rows(s);
  const g::detail::TextArray names(o.names);
  ExactBridge exact{o.exact, {}};
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_ode_plot_ode_solution(b, s.t.data(), s.t.size(), rows.data(), rows.size(), names.data(), names.size(),
                                           o.exact ? &ExactBridge::call : nullptr, &exact, base::text(o.title));
  });
}

g::RPlot plot_phase_portrait(RHS& rhs, const PhasePortraitOptions& o) {
  std::vector<std::vector<datamunge_cvec_f64>> states;
  std::vector<const datamunge_cvec_f64*> trajectories;
  std::vector<std::size_t> sizes;
  states.reserve(o.trajectories.size());
  for (const auto& tr : o.trajectories) {
    states.push_back(state_rows(tr));
    trajectories.push_back(states.back().data());
    sizes.push_back(states.back().size());
  }
  datamunge_ode_PhasePortraitOptions c = datamunge_ode_PhasePortraitOptions_default();
  c.x_range[0] = o.x_range[0], c.x_range[1] = o.x_range[1];
  c.y_range[0] = o.y_range[0], c.y_range[1] = o.y_range[1];
  c.arrows = o.arrows;
  c.nullclines = o.nullclines;
  c.trajectories = trajectories.data();
  c.trajectory_sizes = sizes.data();
  c.n_trajectories = trajectories.size();
  c.names[0] = base::text(o.names[0]);
  c.names[1] = base::text(o.names[1]);
  c.time = o.time;
  c.title = base::text(o.title);
  RHSBridge bridge{rhs, {}, {}};
  const datamunge_ode_RHS table{&bridge, &RHSBridge::call};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_ode_plot_phase_portrait(b, &table, &c); });
}

g::RLayout plot_step_history(const ODETrace& tr, const std::string& title) {
  std::vector<datamunge_ode_ODEAttempt> attempts;
  attempts.reserve(tr.attempts.size());
  for (const auto& a : tr.attempts) {
    datamunge_ode_ODEAttempt c{};
    c.kind = static_cast<datamunge_ode_ODEAttemptKind>(static_cast<int>(a.kind));
    c.time_before = a.time_before;
    c.step = a.step;
    c.time_after = a.time_after;
    c.error_norm = a.error_norm;
    c.error_widened = a.error_widened ? 1 : 0;
    c.accepted = a.accepted ? 1 : 0;
    c.evaluation_begin = a.evaluation_begin;
    c.evaluation_end = a.evaluation_end;
    attempts.push_back(c);
  }
  auto p = g::RPlot::create();
  auto e = g::RPlot::create();
  bool any_error = false;
  {
    g::detail::Builder bp(p), be(e);
    base::check(datamunge_ode_plot_step_history(bp.c(), be.c(), attempts.data(), attempts.size(), tr.start, tr.end,
                                                tr.solution.function_evaluations, &any_error));
  }
  auto layout = g::RLayout::create(1, any_error ? 2 : 1);
  layout.add(p);
  if (any_error) layout.add(e);
  layout.title(title).size(any_error ? 1250 : 700, 460).fit_panels();
  return layout;
}

g::RPlot plot_work_precision(const std::vector<WorkPrecisionSeries>& series, const std::string& title) {
  std::vector<datamunge_ode_WorkPrecisionSeries> c;
  c.reserve(series.size());
  for (const auto& s : series) c.push_back({base::text(s.name), s.work.data(), s.work.size(), s.error.data(), s.error.size()});
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_ode_plot_work_precision(b, c.data(), c.size(), base::text(title));
  });
}

double observed_order(const std::vector<double>& h, const std::vector<double>& e) {
  double q = 0;
  base::check(datamunge_ode_observed_order(h.data(), h.size(), e.data(), e.size(), &q));
  return q;
}

g::RPlot plot_convergence_order(const std::vector<ConvergenceSeries>& series, const std::string& title) {
  std::vector<datamunge_ode_ConvergenceSeries> c;
  c.reserve(series.size());
  for (const auto& s : series)
    c.push_back({base::text(s.name), s.step.data(), s.step.size(), s.error.data(), s.error.size(), s.expected_order});
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_ode_plot_convergence_order(b, c.data(), c.size(), base::text(title));
  });
}

std::function<std::complex<double>(std::complex<double>)> stability_function(StepMethod m) {
  const int method = static_cast<int>(m);
  double re = 0, im = 0;
  base::check(datamunge_ode_stability_function(method, 0.0, 0.0, &re, &im));
  return [method](std::complex<double> z) {
    double r = 0, i = 0;
    base::check(datamunge_ode_stability_function(method, z.real(), z.imag(), &r, &i));
    return std::complex<double>(r, i);
  };
}

g::RPlot plot_stability_regions(const std::vector<StabilityFunction>& methods, std::array<double, 2> rr, std::array<double, 2> ir, std::size_t grid,
                                const std::string& title) {
  std::vector<datamunge_ode_StabilityFunction> c;
  c.reserve(methods.size());
  for (const auto& f : methods)
    c.push_back({base::text(f.name), &complex_call, const_cast<std::function<std::complex<double>(std::complex<double>)>*>(&f.R)});
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_ode_plot_stability_regions(b, c.data(), c.size(), rr.data(), ir.data(), grid, base::text(title));
  });
}

}  // namespace datamunge::ode
