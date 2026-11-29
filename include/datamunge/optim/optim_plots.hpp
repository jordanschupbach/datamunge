#pragma once
/// @file optim_plots.hpp
/// @brief Solver-agnostic figures for optimization runs: convergence curves, paths over contours,
///        populations, Pareto fronts, Bayesian-optimization surrogates, constraints, step sizes,
///        annealing schedules, tours, performance profiles and sensitivity slices.
#include <datamunge/optim/analysis.hpp>
#include <datamunge/optim/multi_objective.hpp>
#include <datamunge/optim/parallel_tempering.hpp>
#include <datamunge/optim/simulated_annealing.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::optim {

/// @brief One solver's convergence history, one row per iteration (or per callback for traces).
///
/// Missing entries are NaN: a value-only solver has no gradient norms, and a gradient request
/// has no objective value unless one is replayed (see convergence_series()).
/// @par Example
/// @code
/// dm::optim::ConvergenceSeries s{.name = "GD", .objective = {4, 1, 0.25}};
/// std::println("{}", s.objective.size()); // 3
/// @endcode
struct ConvergenceSeries {
  std::string name;                   ///< Legend label.
  std::vector<double> objective;      ///< Objective value per row (NaN when unknown).
  std::vector<double> gradient_norm;  ///< Gradient norm per row; empty or NaN when unknown.
  std::vector<double> evaluations;    ///< Cumulative function evaluations per row; empty to use the row number.
};

/// @brief Horizontal axis of plot_convergence().
enum class ConvergenceAxis {
  Iterations,  ///< Row number (1, 2, ...).
  Evaluations  ///< ConvergenceSeries::evaluations.
};

/// @brief Options for plot_convergence().
struct ConvergenceOptions {
  ConvergenceAxis axis{ConvergenceAxis::Iterations};  ///< Horizontal axis.
  /// Subtracted from the objective before plotting (e.g. the known minimum); 0 by default.
  double reference{0.0};
  bool log_objective{true};  ///< Plot objective − reference on a log10 axis (values ≤ 1e-16 are floored).
  bool log_gradient{true};   ///< Plot the gradient norm on a log10 axis (floored at 1e-16).
  bool running_best{false};  ///< Draw the best objective so far instead of each value.
  std::string title{"Convergence"};  ///< Layout title.
};

/// @brief Draws objective value and gradient norm against iterations or evaluations for any
///        number of solvers: a 1 × 2 layout, or a single panel when no series has a gradient norm.
///
/// Each panel's subtitle lists every solver's final finite value. On log axes the values are
/// plotted as log10 with decade tick labels in data units, and anything at or below 1e-16 is drawn
/// at 1e-16 (the subtitle still reports the true final value).
/// @param series One history per solver.
/// @param options Axis choice, reference, log scales, running best and title.
/// @return The layout.
/// @throws std::invalid_argument For no series, mismatched row lengths, an Evaluations axis with
///         a series lacking evaluations, or no finite objective value.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_convergence({{.name = "GD", .objective = {4, 1, 0.25}, .gradient_norm = {4, 2, 1}}});
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - J. Nocedal and S. J. Wright (2006). Numerical Optimization, 2nd ed., Springer. Chapter 3.
/// @see convergence_series(), optimization_comparison()
[[nodiscard]] graphics::RLayout plot_convergence(const std::vector<ConvergenceSeries>& series, const ConvergenceOptions& options = {});

/// @brief Turns a recorded run into a ConvergenceSeries with one row per callback request.
///
/// Rows carry the stored objective of value requests and the stored gradient norm of gradient
/// requests; `evaluations` counts value and gradient requests so far. When @p objective is given,
/// the objective is also evaluated at every gradient-request point that has no stored value. This
/// is a diagnostic replay after the run (extra work, not counted in `evaluations`).
/// @param run A run from trace_optimize().
/// @param name Legend label.
/// @param objective Optional pure objective for replaying values at gradient requests.
/// @param kinds Callback kinds to keep, default value and gradient (Hessian, prox... requests are skipped).
/// @return The series.
/// @throws std::exception Objective errors propagate.
/// @par Example
/// @code
/// dm::optim::QuadraticObjective f({1}, {0});
/// const auto r = dm::optim::trace_optimize<dm::optim::DifferentiableFunction>(f, dm::optim::GradientDescent(), std::vector<double>{1});
/// const auto s = dm::optim::convergence_series(r, "GD", &f);
/// std::println("{}", s.objective.size() == s.gradient_norm.size()); // true
/// @endcode
[[nodiscard]] ConvergenceSeries convergence_series(const OptimizationRun& run, const std::string& name, ArbitraryFunction* objective = nullptr,
                                                   const std::vector<std::string>& kinds = {"value", "gradient"});

/// @brief One solver's path through a two-dimensional search space.
/// @par Example
/// @code
/// dm::optim::OptimizerPath p{.name = "GD", .points = {{0, 0}, {1, 1}}};
/// std::println("{}", p.points.size()); // 2
/// @endcode
struct OptimizerPath {
  std::string name;                         ///< Legend label.
  std::vector<std::array<double, 2>> points;  ///< Points in visiting order.
};

/// @brief Options for plot_optimizer_paths().
struct OptimizerPathOptions {
  std::array<double, 2> x_range{-2, 2};  ///< Horizontal extent of the contour grid.
  std::array<double, 2> y_range{-2, 2};  ///< Vertical extent of the contour grid.
  std::size_t grid{80};                 ///< Grid points per axis (at least 2).
  std::size_t levels{12};                ///< Number of contour bands (at least 2).
  /// Shade log10(f − min f + ε) instead of f, so the bottom of steep valleys keeps detail
  /// (ε is 10⁻⁶ of the grid's value range).
  bool log_levels{true};
  /// Point marked as a star-like cross (e.g. the known minimiser); NaN for none.
  std::array<double, 2> optimum{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
  std::string title{"Optimizer paths"};  ///< Title.
};

/// @brief Draws the iterates of one or several solvers over the banded contours of a 2-D objective.
///
/// The objective is shaded in equal bands of log10(f − min f + ε) (or of f), darker for lower
/// values, as a raster on the evaluation grid.
///
/// Each path is drawn as a line through its points, with a marker on each point for paths of at
/// most 150 points, a hollow start marker and a large end marker. Paths longer than 2000 points are
/// drawn through every k-th point (first and last always kept). Points outside the grid are clamped to its edge (and counted in
/// the subtitle) because plots do not clip.
/// @param f Objective on (x, y); non-finite values are left unshaded.
/// @param paths One path per solver.
/// @param options Grid, levels, optimum and title.
/// @return The plot; the subtitle gives each path's number of points and final objective. The
///         legend sits in a band above the shaded window.
/// @throws std::invalid_argument For no paths, an empty path, a non-finite point, an empty range,
///         fewer than 2 grid points or levels, or a grid without finite values.
/// @par Example
/// @code
/// const auto p = dm::optim::plot_optimizer_paths([](double x, double y) { return x * x + y * y; },
///                                                {{.name = "GD", .points = {{1, 1}, {0.5, 0.5}, {0, 0}}}});
/// std::println("{}", p.subtitle_text()); // GD: 3 points, final 0
/// @endcode
/// @see optimizer_path(), plot_convergence()
[[nodiscard]] graphics::RPlot plot_optimizer_paths(const std::function<double(double, double)>& f, const std::vector<OptimizerPath>& paths,
                                                   const OptimizerPathOptions& options = {});

/// @brief Extracts the points of a recorded two-dimensional run as an OptimizerPath.
///
/// The trace holds callback requests, not accepted iterates. For gradient-based solvers the
/// gradient requests are (nearly) the iterates, which is the default. Value requests include rejected
/// line-search and trust-region trials.
/// @param run A run from trace_optimize() on a two-dimensional problem.
/// @param name Legend label.
/// @param kind Callback kind whose points to keep, default gradient.
/// @param append_final Also append the returned coordinates when they differ from the last point.
/// @return The path.
/// @throws std::invalid_argument If the run is not two-dimensional.
/// @par Example
/// @code
/// dm::optim::QuadraticObjective f({1, 1}, {0, 0});
/// const auto r = dm::optim::trace_optimize<dm::optim::DifferentiableFunction>(f, dm::optim::GradientDescent(), std::vector<double>{1, 1});
/// std::println("{}", dm::optim::optimizer_path(r, "GD").points.front()[0]); // 1
/// @endcode
[[nodiscard]] OptimizerPath optimizer_path(const OptimizationRun& run, const std::string& name, const std::string& kind = "gradient",
                                           bool append_final = true);

/// @brief Members and fitness of a population, generation by generation.
/// @par Example
/// @code
/// dm::optim::PopulationHistory h{.positions = {{{0, 0}, {1, 1}}}, .fitness = {{0, 2}}};
/// std::println("{}", h.positions.size()); // 1
/// @endcode
struct PopulationHistory {
  std::vector<std::vector<std::vector<double>>> positions;  ///< positions[generation][member] = coordinates.
  std::vector<std::vector<double>> fitness;                 ///< fitness[generation][member] (lower is better).
};

/// @brief How population_history() reads a recorded run.
enum class PopulationReading {
  /// Each generation is the next block of evaluated points (trials, not necessarily survivors).
  EvaluatedTrials,
  /// One-to-one greedy replacement, as in differential evolution: the first block is the initial
  /// population, and each later trial replaces member i of the block when its value is no worse.
  GreedyReplacement
};

/// @brief Splits the value requests of a recorded population run into generations.
/// @param run A run from trace_optimize() whose solver evaluates @p population_size points per
///        generation, sequentially and with no extra value requests (true of DifferentialEvolution).
/// @param population_size Points per generation (at least 1).
/// @param reading EvaluatedTrials or GreedyReplacement.
/// @return One entry per complete generation; an incomplete final block is dropped.
/// @throws std::invalid_argument For a zero population size or fewer than @p population_size value requests.
/// @par Example
/// @code
/// dm::optim::OptimizationRun r;
/// for (double v : {3., 2., 1., 5.}) r.trace.record("value", {v}, v);
/// const auto h = dm::optim::population_history(r, 2, dm::optim::PopulationReading::GreedyReplacement);
/// std::println("{} {}", h.fitness[1][0], h.fitness[1][1]); // 1 2
/// @endcode
[[nodiscard]] PopulationHistory population_history(const OptimizationRun& run, std::size_t population_size,
                                                   PopulationReading reading = PopulationReading::EvaluatedTrials);

/// @brief Options for plot_population().
struct PopulationPlotOptions {
  /// Generations drawn as snapshots (up to 3; empty picks the first, a middle one and the last).
  std::vector<std::size_t> snapshots;
  std::array<std::size_t, 2> dims{0, 1};  ///< Coordinates shown in the snapshots.
  std::array<double, 2> x_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Snapshot window; NaN fits the data.
  std::array<double, 2> y_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Snapshot window; NaN fits the data.
  /// Objective of the two shown coordinates, shaded behind the snapshots; empty for none.
  std::function<double(double, double)> objective;
  bool log_shading{true};         ///< Shade log10(f − min) (true) or f (false); see plot_optimizer_paths().
  std::size_t shading_grid{70};   ///< Grid points per axis for the shading (at least 2).
  std::size_t shading_levels{12}; ///< Shading bands (at least 2); fewer bands keep rugged objectives' figures small.
  double reference{0.0};    ///< Subtracted from fitness before a log axis.
  bool log_fitness{true};   ///< Fitness panel on a log10 axis (floored at 1e-16).
  std::string title{"Population"};  ///< Layout title.
};

/// @brief Draws a population run: snapshots of member positions in up to three generations (top
///        row), and best, median and mean fitness by generation and population diversity by
///        generation (bottom row).
///
/// Diversity is the root-mean-square distance of the members from their centroid, over all
/// coordinates. In each snapshot the best member is drawn larger and outlined.
/// @param history Generations from population_history() or the solver itself.
/// @param options Snapshots, window, shading and fitness scale.
/// @return A 2 × 3 layout (the sixth panel is the fitness of every member in the last generation,
///         sorted).
/// @throws std::invalid_argument For an empty history, mismatched sizes, a snapshot past the last
///         generation, more than three snapshots, or a dimension out of range.
/// @par Example
/// @code
/// dm::optim::PopulationHistory h{.positions = {{{0, 0}, {2, 0}}, {{0, 0}, {0.5, 0}}}, .fitness = {{0, 4}, {0, 0.25}}};
/// std::println("{}", dm::optim::plot_population(h).panel_count()); // 6
/// @endcode
/// @par References
/// - R. Storn and K. Price (1997). Differential evolution: a simple and efficient heuristic for
///   global optimization over continuous spaces. Journal of Global Optimization 11, 341–359.
[[nodiscard]] graphics::RLayout plot_population(const PopulationHistory& history, const PopulationPlotOptions& options = {});

/// @brief Root-mean-square distance of the members from their centroid.
/// @param members One coordinate vector per member, all the same length.
/// @return The diversity (0 for one member).
/// @throws std::invalid_argument For no members or ragged coordinates.
/// @par Example
/// @code
/// std::println("{}", dm::optim::population_diversity({{0, 0}, {2, 0}})); // 1
/// @endcode
[[nodiscard]] double population_diversity(const std::vector<std::vector<double>>& members);

/// @brief Options for plot_pareto_front().
struct ParetoPlotOptions {
  std::vector<std::string> objective_names;  ///< One per objective; empty gives "f1", "f2", ...
  /// Known or reference front (objective vectors), drawn as a grey line (2 objectives, sorted by
  /// the first) or grey points (3 objectives); empty for none.
  std::vector<std::vector<double>> reference_front;
  std::string title{"Pareto front"};  ///< Layout title.
};

/// @brief Draws a set of objective vectors with its non-dominated front highlighted.
///
/// Two objectives: one panel with dominated points in grey, the front in colour joined by its
/// attainment staircase, and the reference front if given. Three objectives: three panels, one per
/// pair of objectives (projections; a point can look dominated in a projection without being so).
/// More objectives: a parallel-coordinates panel (see plot_parallel_coordinates()).
/// @param points Objective vectors (minimisation), all the same length (at least 2).
/// @param options Names, reference front and title.
/// @return The layout; subtitles give the number of non-dominated points.
/// @throws std::invalid_argument For no points, ragged or non-finite objectives, fewer than two
///         objectives, or a mismatched name or reference length.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_pareto_front({{0, 1}, {1, 0}, {1, 1}});
/// std::println("{}", l.panel_count()); // 1
/// @endcode
/// @par References
/// - K. Deb, A. Pratap, S. Agarwal and T. Meyarivan (2002). A fast and elitist multiobjective genetic
///   algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation 6(2), 182–197.
/// @see hypervolume(), plot_hypervolume(), plot_parallel_coordinates()
[[nodiscard]] graphics::RLayout plot_pareto_front(const std::vector<std::vector<double>>& points, const ParetoPlotOptions& options = {});

/// @brief Draws objective vectors in parallel coordinates: one vertical axis per objective, each
///        scaled to [0, 1] between its minimum and maximum over the points, one line per point.
///        Non-dominated points are coloured by their first objective; dominated ones are grey.
/// @param points Objective vectors, all the same length (at least 2).
/// @param objective_names One per objective; empty gives "f1", "f2", ...
/// @param title Title.
/// @return The plot; axis tick labels give each objective's range, and the subtitle the number
///         of non-dominated points.
/// @throws std::invalid_argument As plot_pareto_front().
/// @par Example
/// @code
/// const auto p = dm::optim::plot_parallel_coordinates({{0, 1, 2, 3}, {1, 0, 3, 2}});
/// std::println("{}", p.subtitle_text()); // 2 of 2 points non-dominated
/// @endcode
/// @par References
/// - A. Inselberg (1985). The plane with parallel coordinates. The Visual Computer 1, 69–91.
[[nodiscard]] graphics::RPlot plot_parallel_coordinates(const std::vector<std::vector<double>>& points,
                                                        const std::vector<std::string>& objective_names = {},
                                                        const std::string& title = "Parallel coordinates");

/// @brief One run's hypervolume per generation, for plot_hypervolume().
struct HypervolumeSeries {
  std::string name;            ///< Legend label.
  std::vector<double> values;  ///< Hypervolume per generation (generation 0 first).
};

/// @brief Draws hypervolume against generation for one or more runs, optionally as a share of a
///        known best (e.g. the hypervolume of the true front).
/// @param series One curve per run.
/// @param best Hypervolume of the true or reference front; NaN for none. When given, the y axis is
///        the fraction of it attained and a dashed line marks 1.
/// @param title Title.
/// @return The plot; the subtitle gives each run's final value (and share).
/// @throws std::invalid_argument For no series, an empty series, non-finite values, or a non-positive @p best.
/// @par Example
/// @code
/// const auto p = dm::optim::plot_hypervolume({{"A", {0.5, 0.8, 0.9}}}, 1.0);
/// std::println("{}", p.subtitle_text()); // final: A 0.9 (90%)
/// @endcode
[[nodiscard]] graphics::RPlot plot_hypervolume(const std::vector<HypervolumeSeries>& series, double best = std::numeric_limits<double>::quiet_NaN(),
                                               const std::string& title = "Hypervolume by generation");

/// @brief Options for plot_bayesian_optimization().
struct BayesianOptimizationPlotOptions {
  std::array<double, 2> x_range{0, 1};  ///< Search interval.
  std::function<double(double)> truth;  ///< True objective, drawn in black when given.
  double next{std::numeric_limits<double>::quiet_NaN()};  ///< Next query; NaN takes the acquisition's maximiser on the grid.
  double band_sd{2.0};                   ///< Half-width of the band in posterior standard deviations.
  std::size_t grid{301};                 ///< Evaluation points across the interval (at least 2).
  std::array<double, 2> y_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Surrogate panel limits; NaN fits.
  std::string acquisition_name{"expected improvement"};  ///< Acquisition panel label.
  std::string title{"Bayesian optimization"};             ///< Surrogate panel title.
};

/// @brief Draws one step of one-dimensional Bayesian optimization for any surrogate and acquisition:
///        the surrogate mean with a ± band_sd·sd band, the observations and the true function (top),
///        and the acquisition function (bottom), with the next query marked by a vertical grey line
///        in both.
/// @param posterior Surrogate posterior at x: {mean, standard deviation}.
/// @param acquisition Acquisition value at x (larger means more worth evaluating).
/// @param x_observed Evaluated points.
/// @param y_observed Their objective values.
/// @param options Interval, truth, next query, band and labels.
/// @return A 2 × 1 layout; the top subtitle gives the number of evaluations, the incumbent and the next query.
/// @throws std::invalid_argument For mismatched or empty observations, an empty interval, fewer
///         than 2 grid points, a non-positive band, or a non-finite posterior or acquisition value.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_bayesian_optimization(
///     [](double x) { return std::array<double, 2>{x * x, 0.1}; }, [](double x) { return 1 - x * x; }, {-1, 1}, {1, 1},
///     {.x_range = {-1, 1}});
/// std::println("{}", l.panel(0).subtitle_text()); // 2 evaluations; best 1 at x = -1; next query x = 0
/// @endcode
/// @par References
/// - D. R. Jones, M. Schonlau and W. J. Welch (1998). Efficient global optimization of expensive
///   black-box functions. Journal of Global Optimization 13, 455–492.
/// - B. Shahriari, K. Swersky, Z. Wang, R. P. Adams and N. de Freitas (2016). Taking the human out of
///   the loop: a review of Bayesian optimization. Proceedings of the IEEE 104(1), 148–175.
[[nodiscard]] graphics::RLayout plot_bayesian_optimization(const std::function<std::array<double, 2>(double)>& posterior,
                                                           const std::function<double(double)>& acquisition, const std::vector<double>& x_observed,
                                                           const std::vector<double>& y_observed, const BayesianOptimizationPlotOptions& options = {});

/// @brief One point of a barrier method's central path, for plot_feasible_region().
struct CentralPathPoint {
  double mu;                   ///< Barrier weight.
  std::array<double, 2> point; ///< Minimiser of the barrier problem for that weight.
};

/// @brief Options for plot_feasible_region().
struct FeasibleRegionOptions {
  std::array<double, 2> x_range{-2, 2};  ///< Horizontal extent.
  std::array<double, 2> y_range{-2, 2};  ///< Vertical extent.
  std::size_t grid{160};                 ///< Grid points per axis (at least 2).
  std::function<double(double, double)> objective;  ///< Shaded behind the region when given.
  bool log_shading{true};                ///< Shade log10(f − min) instead of f.
  std::vector<std::function<double(double, double)>> equalities;  ///< h(x) = 0 constraints, drawn as lines.
  std::vector<OptimizerPath> paths;      ///< Solver paths, drawn as in plot_optimizer_paths().
  std::vector<CentralPathPoint> central_path;  ///< Barrier central path, drawn dashed, with μ labels at exact powers of ten when present.
  std::array<double, 2> optimum{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};  ///< Marked with a cross; NaN for none.
  std::string title{"Feasible region"};  ///< Title.
};

/// @brief Draws the feasible region of two-dimensional constraints c_k(x) ≤ 0: the infeasible part
///        of the window greyed out, each constraint boundary c_k = 0 as a line, equality
///        constraints as lines, and optionally the objective's shading, solver paths, a barrier
///        method's central path and the optimum.
/// @param inequalities Constraint functions, feasible where every one is ≤ 0 (may be empty when
///        @p options has equalities).
/// @param options Window, objective, equalities, paths, central path and title.
/// @return The plot; the subtitle gives the feasible share of the window and, for each path, its
///         number of points and the largest violation along it.
/// @throws std::invalid_argument For no constraints, an empty window, fewer than 2 grid points, an
///         empty path, or a central path with a non-positive μ.
/// @par Example
/// @code
/// const auto p = dm::optim::plot_feasible_region({[](double x, double) { return -x; }}, {.x_range = {-1, 1}, .y_range = {0, 1}, .grid = 5});
/// std::println("{}", p.subtitle_text()); // 60% of the window feasible
/// @endcode
/// @par References
/// - S. Boyd and L. Vandenberghe (2004). Convex Optimization. Cambridge University Press, §11.2
///   (the central path).
/// @see plot_optimizer_paths(), plot_constraint_progress()
[[nodiscard]] graphics::RPlot plot_feasible_region(const std::vector<std::function<double(double, double)>>& inequalities,
                                                   const FeasibleRegionOptions& options = {});

/// @brief Constraint violation and objective of one run, row by row, for plot_constraint_progress().
struct ConstraintTrace {
  std::string name;               ///< Legend label.
  std::vector<double> violation;  ///< Constraint violation per row (≥ 0; 0 when feasible).
  std::vector<double> objective;  ///< Objective per row; empty when unknown.
};

/// @brief Replays violation and objective at the points of a recorded run's requests of one kind.
/// @param run A run from trace_optimize().
/// @param name Legend label.
/// @param violation Violation at a point, e.g. max(0, c(x)) or |h(x)| (≥ 0).
/// @param objective Optional pure objective to replay.
/// @param kind Callback kind whose points to use, default gradient.
/// @return The trace (one row per matching request).
/// @throws std::exception Callback errors propagate.
/// @par Example
/// @code
/// dm::optim::OptimizationRun r;
/// r.trace.record("gradient", {0.5}, NAN, 1);
/// const auto t = dm::optim::constraint_trace(r, "run", [](const std::vector<double>& x) { return std::abs(x[0] - 1); });
/// std::println("{}", t.violation[0]); // 0.5
/// @endcode
[[nodiscard]] ConstraintTrace constraint_trace(const OptimizationRun& run, const std::string& name,
                                               const std::function<double(const std::vector<double>&)>& violation,
                                               ArbitraryFunction* objective = nullptr, const std::string& kind = "gradient");

/// @brief Draws constraint violation (log scale, floored at 1e-16) and, when known, the objective
///        against iteration for one or more constrained runs: a 1 × 2 layout, or one panel when no
///        trace has objective values.
/// @param traces One trace per run.
/// @param optimum Constrained optimum value, drawn as a dashed line on the objective panel; NaN for none.
/// @param title Layout title.
/// @return The layout; subtitles give final values.
/// @throws std::invalid_argument For no traces, an empty or negative or non-finite violation, or a
///         mismatched objective length.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_constraint_progress({{"run", {1, 0.1, 0.01}, {0, 0.2, 0.25}}}, 0.25);
/// std::println("{}", l.panel(0).subtitle_text()); // final: run 0.01
/// @endcode
[[nodiscard]] graphics::RLayout plot_constraint_progress(const std::vector<ConstraintTrace>& traces,
                                                         double optimum = std::numeric_limits<double>::quiet_NaN(),
                                                         const std::string& title = "Constraint violation and objective");

/// @brief One proposed step of an iterative method, for plot_step_sizes().
struct StepRecord {
  double length;    ///< Euclidean length of the proposed step (> 0).
  bool accepted;    ///< Whether the method took the step.
  double radius{std::numeric_limits<double>::quiet_NaN()};  ///< Trust-region radius (or step bound) when proposed; NaN if none.
  double ratio{std::numeric_limits<double>::quiet_NaN()};   ///< Actual / predicted reduction; NaN if the method has no model.
};

/// @brief Reads trial steps from the value requests of a recorded run whose method accepts a trial
///        exactly when it strictly decreases the objective (e.g. TrustRegionNewton, compass search).
///
/// The first value request is the starting point. Each later one is a trial: its step length is the
/// distance from the current point, and it is accepted when its value is below the current value
/// (which then moves). Radius and ratio are left NaN. For line searches with other acceptance
/// rules (Wolfe, Armijo with curvature) the flags are only approximations.
/// @param run A run from trace_optimize().
/// @return One record per trial (zero-length trials are skipped).
/// @throws std::invalid_argument If the run has no value request.
/// @par Example
/// @code
/// dm::optim::OptimizationRun r;
/// r.trace.record("value", {0}, 4);
/// r.trace.record("value", {1}, 1);
/// r.trace.record("value", {3}, 2);
/// const auto s = dm::optim::step_records(r);
/// std::println("{} {} {}", s.size(), s[0].accepted, s[1].length); // 2 true 2
/// @endcode
[[nodiscard]] std::vector<StepRecord> step_records(const OptimizationRun& run);

/// @brief Draws step lengths per iteration (log scale), accepted and rejected steps marked apart,
///        with the trust-region radius when known; and, beside it, the actual-to-predicted ratio
///        with the usual 0.25 and 0.75 thresholds when known, otherwise the acceptance rate over a
///        moving window.
/// @param steps One record per proposed step.
/// @param window Moving-average window for the acceptance rate (at least 1).
/// @param title Layout title.
/// @return A 1 × 2 layout; the left subtitle gives the number accepted and the median accepted length.
/// @throws std::invalid_argument For no steps, a non-positive or non-finite length, or a zero window.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_step_sizes({{1, true, 1}, {2, false, 2}, {1, true, 1}});
/// std::println("{}", l.panel(0).subtitle_text()); // 2 of 3 steps accepted; median accepted length 1
/// @endcode
/// @par References
/// - A. R. Conn, N. I. M. Gould and P. L. Toint (2000). Trust-Region Methods. SIAM, Chapter 6.
/// - J. Nocedal and S. J. Wright (2006). Numerical Optimization, 2nd ed., Springer, Algorithm 4.1.
[[nodiscard]] graphics::RLayout plot_step_sizes(const std::vector<StepRecord>& steps, std::size_t window = 10, const std::string& title = "Steps");

/// @brief Draws a simulated-annealing run: temperature (log scale), acceptance rate over a moving
///        window, and the current and best objective, against iteration.
/// @param history From SimulatedAnnealing::optimize() with a history, or any annealer's record.
/// @param window Moving-average window for the acceptance rate (at least 1).
/// @param title Layout title.
/// @return A 1 × 3 layout; subtitles give the temperature range, the acceptance rate in the first
///         and last windows, and the final current and best values.
/// @throws std::invalid_argument For an empty or inconsistent history or a zero window.
/// @par Example
/// @code
/// dm::optim::AnnealingHistory h{.temperature = {1, 0.5}, .proposal_value = {2, 1}, .current_value = {2, 1}, .best_value = {2, 1}, .accepted = {1, 1}};
/// std::println("{}", dm::optim::plot_annealing(h, 1).panel_count()); // 3
/// @endcode
/// @par References
/// - S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi (1983). Optimization by simulated annealing. Science 220, 671–680.
[[nodiscard]] graphics::RLayout plot_annealing(const AnnealingHistory& history, std::size_t window = 200, const std::string& title = "Simulated annealing");

/// @brief Draws a parallel-tempering run: each ladder slot's proposal acceptance rate against its
///        temperature, the exchange acceptance rate of each adjacent pair, the slot occupied by
///        each walker over the sweeps, and the coldest slot's objective with the best so far.
/// @param history From ParallelTempering::optimize() with a history.
/// @param walkers Walkers whose slot paths are drawn (identities); empty draws up to four spread
///        over the ladder.
/// @param title Layout title.
/// @return A 2 × 2 layout; subtitles summarise acceptance, exchanges and round trips (a walker
///         travelling from the hottest slot to the coldest and back).
/// @throws std::invalid_argument For an empty or inconsistent history or an unknown walker.
/// @par Example
/// @code
/// dm::optim::QuadraticObjective f({1},{0});
/// dm::optim::ParallelTemperingOptions o; o.num_replicas = 3; o.max_sweeps = 20; o.swap_interval = 5;
/// std::vector<double> x{1}; dm::optim::TemperingHistory h;
/// (void)dm::optim::ParallelTempering(o).optimize(f, x, h);
/// std::println("{}", dm::optim::plot_tempering(h).panel_count()); // 4
/// @endcode
/// @par References
/// - R. H. Swendsen and J.-S. Wang (1986). Replica Monte Carlo simulation of spin glasses. Physical Review Letters 57, 2607–2609.
/// - D. J. Earl and M. W. Deem (2005). Parallel tempering: theory, applications, and new perspectives. PCCP 7, 3910–3916.
[[nodiscard]] graphics::RLayout plot_tempering(const TemperingHistory& history, const std::vector<std::size_t>& walkers = {},
                                               const std::string& title = "Parallel tempering");

/// @brief Options for plot_tour().
struct TourPlotOptions {
  std::vector<std::size_t> initial;  ///< Optional starting tour, drawn dashed underneath.
  std::vector<double> history_x;     ///< Optional x positions of the history (e.g. tour evaluations); empty uses 1, 2, ….
  std::vector<double> history;       ///< Optional incumbent length per history_x; drawn in a second panel when given.
  std::string history_label{"iteration"};  ///< x-axis label of the history panel.
  bool log_history_x{false};               ///< Log-scale x for the history (needs positive history_x).
  double optimum{std::numeric_limits<double>::quiet_NaN()};  ///< Known optimal length, drawn dashed; NaN if unknown.
  bool label_cities{true};           ///< Number the cities when there are at most 30.
  std::string title{"Tour"};         ///< Layout title.
};

/// @brief Draws a closed tour through cities in the plane, optionally over a dashed starting tour,
///        and beside it the incumbent length by iteration.
/// @param x City x coordinates.
/// @param y City y coordinates.
/// @param tour A permutation of 0 … n − 1; the closing edge is implied.
/// @param options Start (drawn thin and light underneath), history, optimum and labels.
/// @return A 1 × 1 or 1 × 2 layout. The tour subtitle gives the city count and length (and the
///         start's length); the history subtitle the final length and its gap to the optimum.
/// @throws std::invalid_argument For fewer than three cities, mismatched coordinates, a tour (or
///         start) that is not a permutation, or a history whose sizes differ.
/// @par Example
/// @code
/// const auto l = dm::optim::plot_tour({0, 1, 1, 0}, {0, 0, 1, 1}, {0, 1, 2, 3});
/// std::println("{}", l.panel(0).subtitle_text()); // 4 cities; length 4
/// @endcode
/// @par References
/// - D. L. Applegate, R. E. Bixby, V. Chvátal and W. J. Cook (2006). The Traveling Salesman Problem: A Computational Study. Princeton University Press.
/// @see iterated_lin_kernighan()
[[nodiscard]] graphics::RLayout plot_tour(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::size_t>& tour,
                                          const TourPlotOptions& options = {});

/// @brief Options for plot_assignment().
struct AssignmentPlotOptions {
  std::vector<std::string> row_names;     ///< Row (worker) names; empty uses 0, 1, ….
  std::vector<std::string> column_names;  ///< Column (task) names; empty uses 0, 1, ….
  bool show_values{true};                 ///< Print costs in the cells when the matrix has at most 225 cells.
  std::string title{"Assignment"};        ///< Plot title.
};

/// @brief Draws a cost matrix as a heat map (darker is cheaper) with the assigned cell of each row
///        outlined.
/// @param cost Rectangular cost matrix, rows by columns, finite.
/// @param assignment Column for each row; algorithms::kAssignmentUnmatched (or any value ≥ the
///        column count) leaves the row unmatched. Columns may not repeat.
/// @param options Names, cell values and title.
/// @return The plot; the subtitle gives the total cost, the matched-row count and how many rows
///         got their cheapest column.
/// @throws std::invalid_argument For an empty or ragged matrix, a non-finite cost, a wrong-length
///         assignment or a repeated column.
/// @par Example
/// @code
/// const auto p = dm::optim::plot_assignment({{1, 2}, {1, 100}}, {1, 0});
/// std::println("{}", p.subtitle_text()); // total cost 3; 2 of 2 rows matched; 1 at their cheapest column
/// @endcode
/// @par References
/// - H. W. Kuhn (1955). The Hungarian method for the assignment problem. Naval Research Logistics Quarterly 2, 83–97.
/// @see algorithms::hungarian()
[[nodiscard]] graphics::RPlot plot_assignment(const std::vector<std::vector<double>>& cost, const std::vector<std::size_t>& assignment,
                                              const AssignmentPlotOptions& options = {});

/// @brief Performance ratios r[p][s] = cost[p][s] / min over solvers of cost[p][·].
/// @param costs costs[p][s]: cost (evaluations, time, …) of solver s on problem p; NaN, infinite
///        or non-positive marks a failure.
/// @return Ratios ≥ 1, with +∞ for failures and for problems no solver solved.
/// @throws std::invalid_argument For no problems, no solvers or ragged rows.
/// @par Example
/// @code
/// const auto r = dm::optim::performance_ratios({{10, 20}, {30, NAN}});
/// std::println("{} {} {}", r[0][0], r[0][1], r[1][1]); // 1 2 inf
/// @endcode
/// @see plot_performance_profile()
[[nodiscard]] std::vector<std::vector<double>> performance_ratios(const std::vector<std::vector<double>>& costs);

/// @brief Options for plot_performance_profile().
struct PerformanceProfileOptions {
  double tau_max{std::numeric_limits<double>::quiet_NaN()};  ///< Right end of the τ axis; NaN uses the largest finite ratio (at least 2).
  std::string cost_label{"cost"};  ///< What the costs measure, used in the axis label.
  std::string title{"Performance profile"};  ///< Plot title.
};

/// @brief Draws a Dolan–Moré performance profile: for each solver, the share of problems it
///        solves within a factor τ of the best solver, against τ on a log2 scale.
///
/// The left end (τ = 1) is the share of problems on which the solver is best (ties count for
/// every tied solver); the right end approaches the share it solves at all.
/// @param solvers Solver names, one per column of @p costs.
/// @param costs costs[p][s] as for performance_ratios().
/// @param options τ range, labels and title.
/// @return The plot; the subtitle gives, per solver, the share best (τ = 1) and the share solved.
/// @throws std::invalid_argument For mismatched names and columns, or as performance_ratios().
/// @par Example
/// @code
/// const auto p = dm::optim::plot_performance_profile({"A", "B"}, {{10, 20}, {30, NAN}});
/// std::println("{}", p.subtitle_text()); // best / solved: A 100% / 100%, B 0% / 50%
/// @endcode
/// @par References
/// - E. D. Dolan and J. J. Moré (2002). Benchmarking optimization software with performance profiles. Mathematical Programming 91, 201–213.
/// - J. J. Moré and S. M. Wild (2009). Benchmarking derivative-free optimization algorithms. SIAM Journal on Optimization 20, 172–191.
/// @see performance_ratios()
[[nodiscard]] graphics::RPlot plot_performance_profile(const std::vector<std::string>& solvers, const std::vector<std::vector<double>>& costs,
                                                       const PerformanceProfileOptions& options = {});

/// @brief Options for plot_sensitivity().
struct SensitivityOptions {
  std::vector<double> half_widths;  ///< Half-width of each slice; empty uses max(0.5 |xᵢ|, 0.5).
  std::vector<std::string> names;   ///< Coordinate names; empty uses x0, x1, ….
  std::size_t points{101};          ///< Evaluations per slice (at least 5, odd keeps xᵢ itself on the grid).
  bool quadratic{true};             ///< Overlay the quadratic f(x) + c t² / 2 from a central second difference.
  std::size_t columns{0};           ///< Panels per row; 0 picks up to 3.
  std::string title{"Sensitivity"}; ///< Layout title.
};

/// @brief Draws the objective along each coordinate through a point (usually a reported optimum):
///        one panel per coordinate, f(x + t eᵢ) for t in [−wᵢ, wᵢ], with the local quadratic.
///
/// Flat slices mark poorly determined coordinates; a slice whose lowest value is not at t = 0
/// shows the point is not a minimum along that coordinate.
/// @param f Objective.
/// @param x The point; at least one coordinate.
/// @param options Slice widths, names, resolution and layout.
/// @return A layout with one panel per coordinate. Each subtitle gives the curvature c (second
///         difference with step wᵢ / 100), the rise at −wᵢ and +wᵢ, and, if a slice point is lower
///         than f(x), the lowest value and where it lies.
/// @throws std::invalid_argument For an empty point, wrong-length widths or names, a non-positive
///         width, fewer than 5 points, or a non-finite f(x).
/// @par Example
/// @code
/// const auto l = dm::optim::plot_sensitivity([](const std::vector<double>& v) { return v[0] * v[0] + 4 * v[1] * v[1]; }, {0, 0},
///                                            {.half_widths = {1, 1}, .quadratic = false});
/// std::println("{}", l.panel(1).subtitle_text()); // curvature 8; rise 4 at −1, 4 at +1
/// @endcode
/// @par References
/// - J. Nocedal and S. J. Wright (2006). Numerical Optimization, 2nd ed., Springer, §2.1 (second-order conditions).
/// - A. Saltelli et al. (2008). Global Sensitivity Analysis: The Primer. Wiley, Chapter 1 (one-at-a-time slices).
[[nodiscard]] graphics::RLayout plot_sensitivity(const std::function<double(const std::vector<double>&)>& f, const std::vector<double>& x,
                                                 const SensitivityOptions& options = {});

}  // namespace datamunge::optim
