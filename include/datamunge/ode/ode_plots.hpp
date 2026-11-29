#pragma once
/// @file ode_plots.hpp
/// @brief Solver-agnostic figures for ordinary differential equations: solutions against time,
///        phase portraits with vector field and nullclines, adaptive step histories,
///        work–precision and convergence-order diagrams, and absolute-stability regions.
#include <datamunge/ode/ode_solver.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <complex>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::ode {

/// @brief Options for plot_ode_solution().
struct ODESolutionPlotOptions {
  std::vector<std::string> names;  ///< Component names; empty uses y0, y1, ….
  std::function<std::vector<double>(double)> exact;  ///< Optional exact solution, drawn dashed-grey under each component.
  std::string title{"Solution"};   ///< Plot title.
};

/// @brief Draws every component of a solution against time, with the exact solution when known.
/// @param solution A solution with at least two samples.
/// @param options Names, exact solution and title.
/// @return The plot; with an exact solution the subtitle gives the largest absolute error over the
///         samples and where it occurs, otherwise the sample count.
/// @throws std::invalid_argument For fewer than two samples, ragged states, wrong-length names, or
///         an exact solution of the wrong dimension.
/// @par Example
/// @code
/// dm::ode::ODESolution s;
/// s.t = {0, 1}; s.y = {{1}, {0.5}};
/// const auto p = dm::ode::plot_ode_solution(s, {.exact = [](double t) { return std::vector<double>{1 - 0.4 * t}; }});
/// std::println("{}", p.subtitle_text()); // 2 samples; largest error 0.1 (y0 at t = 1)
/// @endcode
[[nodiscard]] graphics::RPlot plot_ode_solution(const ODESolution& solution, const ODESolutionPlotOptions& options = {});

/// @brief Options for plot_phase_portrait().
struct PhasePortraitOptions {
  std::array<double, 2> x_range{-3, 3};  ///< Window in the first state.
  std::array<double, 2> y_range{-3, 3};  ///< Window in the second state.
  std::size_t arrows{17};                ///< Arrows per side of the field grid (at least 2).
  bool nullclines{true};                 ///< Draw the curves where each derivative vanishes.
  std::vector<ODESolution> trajectories; ///< Optional solutions drawn in the plane (first two components; clamped to the window).
  std::array<std::string, 2> names{"x", "y"};  ///< State names.
  double time{0};                        ///< Time passed to the field (for autonomous systems any value).
  std::string title{"Phase portrait"};   ///< Plot title.
};

/// @brief Draws a planar vector field as equal-length arrows (shade gives speed), the nullclines
///        and optional trajectories.
/// @param rhs Right-hand side with two states.
/// @param options Window, grid, nullclines, trajectories and labels.
/// @return The plot; the subtitle gives the speed range on the sampling grid and the number of
///         places where the nullclines cross (candidate equilibria; touching grid cells count once).
/// @throws std::invalid_argument For a decreasing window, fewer than 2 arrows per side, a field
///         that is not two-dimensional or not finite, or a trajectory with fewer than two states.
/// @par Example
/// @code
/// struct Rot : dm::ode::RHS { std::vector<double> evaluate(double, const std::vector<double>& y) override { return {-y[1], y[0]}; } } f;
/// const auto p = dm::ode::plot_phase_portrait(f, {.x_range = {-1, 1}, .y_range = {-1, 1}, .arrows = 5});
/// std::println("{}", p.subtitle_text()); // speed 0 to 1.414; nullclines cross in 1 place
/// @endcode
/// @par References
/// - S. H. Strogatz (2015). Nonlinear Dynamics and Chaos, 2nd ed. Westview Press, §5.1 and §6.1.
[[nodiscard]] graphics::RPlot plot_phase_portrait(RHS& rhs, const PhasePortraitOptions& options = {});

/// @brief Draws the step history of a traced solve: every proposed step size against time (log
///        scale; accepted and rejected marked apart) and, for embedded methods, the scaled error
///        norm of each trial against the acceptance threshold 1.
/// @param trace From ODESolver::trace().
/// @param title Layout title.
/// @return A 1 × 2 layout (1 × 1 when no trial reports an error norm); subtitles give accepted
///         and rejected counts, the step range and the callback count.
/// @throws std::invalid_argument For a trace without attempts.
/// @par Example
/// @code
/// struct F : dm::ode::RHS { std::vector<double> evaluate(double, const std::vector<double>& y) override { return {-y[0]}; } } f;
/// const auto tr = dm::ode::ODESolver({.method = dm::ode::StepMethod::RK4, .step_size = 0.5}).trace(f, {1.0}, 0.0, 1.0);
/// std::println("{}", dm::ode::plot_step_history(tr).panel(0).subtitle_text()); // 2 accepted, 0 rejected; steps 0.5 to 0.5; 8 callbacks
/// @endcode
/// @par References
/// - E. Hairer, S. P. Nørsett and G. Wanner (1993). Solving Ordinary Differential Equations I, 2nd ed. Springer, §II.4.
[[nodiscard]] graphics::RLayout plot_step_history(const ODETrace& trace, const std::string& title = "Step history");

/// @brief One method's cost and accuracy at several settings, for plot_work_precision().
struct WorkPrecisionSeries {
  std::string name;            ///< Legend name.
  std::vector<double> work;    ///< Cost per setting (e.g. right-hand-side evaluations), positive.
  std::vector<double> error;   ///< Error per setting, positive.
};

/// @brief Draws a work–precision diagram: error against work on log–log axes, one line per method.
/// @param series Methods to compare.
/// @param title Plot title.
/// @return The plot; the subtitle gives, per method, the least work reaching an error below
///         the target 10⁻⁶ (or "never").
/// @throws std::invalid_argument For no series, mismatched lengths, or a non-positive value.
/// @par Example
/// @code
/// const auto p = dm::ode::plot_work_precision({{"a", {10, 100}, {1e-3, 1e-7}}});
/// std::println("{}", p.subtitle_text()); // work to reach 1e-6: a 100
/// @endcode
/// @par References
/// - E. Hairer, S. P. Nørsett and G. Wanner (1993). Solving Ordinary Differential Equations I, 2nd ed. Springer, §II.10.
[[nodiscard]] graphics::RPlot plot_work_precision(const std::vector<WorkPrecisionSeries>& series, const std::string& title = "Work–precision");

/// @brief Least-squares slope of log(error) against log(step): the observed order of accuracy.
/// @param steps Step sizes, positive.
/// @param errors Errors, positive.
/// @return The slope.
/// @throws std::invalid_argument For fewer than two points, mismatched lengths, non-positive
///         values or equal steps.
/// @par Example
/// @code
/// std::println("{:.3f}", dm::ode::observed_order({0.1, 0.01}, {1e-4, 1e-8})); // 4.000
/// @endcode
[[nodiscard]] double observed_order(const std::vector<double>& steps, const std::vector<double>& errors);

/// @brief One method's errors at several step sizes, for plot_convergence_order().
struct ConvergenceSeries {
  std::string name;             ///< Legend name.
  std::vector<double> step;     ///< Step sizes, positive.
  std::vector<double> error;    ///< Errors, positive.
  double expected_order{0};     ///< Theoretical order, drawn as a dashed reference slope when positive.
};

/// @brief Draws error against step size on log–log axes with each method's fitted order, and
///        reference slopes for the expected orders.
/// @param series Methods.
/// @param title Plot title.
/// @return The plot; the subtitle lists each fitted order.
/// @throws std::invalid_argument For no series, or as observed_order().
/// @par Example
/// @code
/// const auto p = dm::ode::plot_convergence_order({{"Euler", {0.1, 0.05}, {0.02, 0.01}, 1}});
/// std::println("{}", p.subtitle_text()); // fitted (expected) order: Euler 1 (1)
/// @endcode
/// @par References
/// - R. J. LeVeque (2007). Finite Difference Methods for Ordinary and Partial Differential Equations. SIAM, §A.6.
[[nodiscard]] graphics::RPlot plot_convergence_order(const std::vector<ConvergenceSeries>& series, const std::string& title = "Convergence order");

/// @brief The stability function R(z) of an explicit one-step method: applied to y' = λy with step
///        h, one step multiplies y by R(hλ).
/// @param method Euler, Midpoint, RK4 or RK45 (the fifth-order Dormand–Prince solution).
/// @return R as a callable.
/// @throws std::invalid_argument For the Adams methods, which are not one-step methods.
/// @par Example
/// @code
/// std::println("{}", dm::ode::stability_function(dm::ode::StepMethod::Euler)({-2, 0}).real()); // -1
/// @endcode
/// @par References
/// - E. Hairer and G. Wanner (1996). Solving Ordinary Differential Equations II, 2nd ed. Springer, §IV.2.
[[nodiscard]] std::function<std::complex<double>(std::complex<double>)> stability_function(StepMethod method);

/// @brief One stability function for plot_stability_regions().
struct StabilityFunction {
  std::string name;                                                    ///< Legend name.
  std::function<std::complex<double>(std::complex<double>)> R;         ///< Stability function.
};

/// @brief Draws the absolute-stability regions |R(z)| ≤ 1 of several methods in the complex
///        plane: the boundary of each, and the region of the first shaded.
/// @param methods Stability functions.
/// @param re_range Window on the real axis.
/// @param im_range Window on the imaginary axis.
/// @param grid Samples per side (at least 20).
/// @param title Plot title.
/// @return The plot; the subtitle gives, per method, the largest a such that |R| ≤ 1 on the whole
///         real interval [−a, 0].
/// @throws std::invalid_argument For no methods, a decreasing window or too few samples.
/// @par Example
/// @code
/// const auto p = dm::ode::plot_stability_regions({{"Euler", dm::ode::stability_function(dm::ode::StepMethod::Euler)}});
/// std::println("{}", p.subtitle_text()); // stable on [−a, 0] up to a = 2 Euler
/// @endcode
/// @par References
/// - E. Hairer and G. Wanner (1996). Solving Ordinary Differential Equations II, 2nd ed. Springer, §IV.2.
[[nodiscard]] graphics::RPlot plot_stability_regions(const std::vector<StabilityFunction>& methods, std::array<double, 2> re_range = {-5, 1},
                                                     std::array<double, 2> im_range = {-3.5, 3.5}, std::size_t grid = 240,
                                                     const std::string& title = "Absolute stability regions");

}  // namespace datamunge::ode
