#pragma once
/// @file rl_plots.hpp
/// @brief Model-agnostic reinforcement-learning figures: learning curves across seeds, grid-world
///        value, policy, action-value and visitation maps, trajectories over a grid, and state
///        variables against time.
///
/// Every function takes plain numbers (per-state vectors, per-episode returns, state indices), so
/// any agent — tabular, linear or deep — can be drawn the same way.

#include <datamunge/plot/plot.hpp>
#include <datamunge/rl/map_elites.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::rl {

/// @brief A rectangular grid world as glyphs, row 0 at the top: '#' wall, 'G' goal, 'S' start, '.'
///        open, any other glyph a special cell (e.g. '~' cliff) drawn with that glyph.
struct GridMap {
  int rows{0};              ///< Number of rows.
  int cols{0};              ///< Number of columns.
  std::vector<char> cells;  ///< rows × cols glyphs, row-major (state index r · cols + c).

  /// @brief Parses a rendered grid: one line per row, one glyph per cell, glyphs separated by
  ///        spaces (the format of environments::GridBase::Render()). An agent glyph 'A' is read as
  ///        the start cell, so render right after reset().
  /// @param text The rendered grid.
  /// @return The map.
  /// @throws std::invalid_argument For an empty grid or rows of different lengths.
  /// @par Example
  /// @code
  /// const auto m = dm::rl::GridMap::parse("A . G \n. # . \n");
  /// std::println("{} {} {}", m.rows, m.cols, m.cells[0]); // 2 3 S
  /// @endcode
  static GridMap parse(const std::string& text);
  /// @brief Whether state @p s is a wall.
  /// @param s State index.
  /// @return True for '#'.
  [[nodiscard]] bool wall(std::size_t s) const { return cells.at(s) == '#'; }
};

/// @brief Per-seed episode returns (and optionally lengths) of one agent.
struct LearningCurve {
  std::string name;                          ///< Legend name.
  std::vector<std::vector<double>> returns;  ///< returns[seed][episode].
  std::vector<std::vector<double>> lengths;  ///< lengths[seed][episode]; empty for none.
};

/// @brief Band drawn around the mean across seeds.
enum class SeedBand {
  StdDev,    ///< Mean ± one standard deviation across seeds.
  StdError,  ///< Mean ± one standard error.
  MinMax,    ///< Lowest to highest seed.
};

/// @brief Options for plot_learning_curves().
struct LearningCurveOptions {
  std::size_t window{20};          ///< Trailing moving-average window applied to each seed first.
  SeedBand band{SeedBand::StdDev};  ///< Band across seeds.
  std::string title;               ///< Layout title.
  std::string x_label{"episode"};  ///< x-axis label.
  /// Lower and upper limits of the return axis; NaN (the default) fits the data. Early episodes
  /// of a task with large penalties can otherwise flatten the rest of the curve. Curve and band
  /// values outside the limits are drawn at the limit, and the subtitle says so.
  std::array<double, 2> return_limits{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
};

/// @brief Draws, per agent, the mean across seeds of each seed's smoothed return (and episode
///        length, when given) with a band across seeds.
///
/// The return panel's subtitle gives each agent's mean over the final window of raw episodes.
/// @param curves Agents; every seed of every agent must have the same number of episodes.
/// @param options Smoothing, band and labels.
/// @return A layout with one panel (returns) or two (returns, lengths).
/// @throws std::invalid_argument For no curves, no seeds, ragged seeds, a zero window, or lengths
///         given for some agents only.
/// @par Example
/// @code
/// const auto l = dm::rl::plot_learning_curves({{"agent", {{0, 1, 2, 3}, {2, 3, 4, 5}}}}, {.window = 2});
/// std::println("{}", l.panel_count()); // 1
/// @endcode
/// @par References
/// - P. Henderson et al. (2018). Deep reinforcement learning that matters. AAAI.
/// @see graphics::moving_average()
[[nodiscard]] graphics::RLayout plot_learning_curves(const std::vector<LearningCurve>& curves, const LearningCurveOptions& options = {});

/// @brief Options for the grid maps.
struct GridPlotOptions {
  std::string title;               ///< Title.
  std::string value_label{"value"};///< Colour-bar label.
  int digits{1};                   ///< Decimals of the cell labels.
  bool annotate{true};             ///< Write each value in its cell.
  std::vector<graphics::RGBA> palette;  ///< Colour palette (empty: the ColorScale default).
};

/// @brief Draws one value per state over the grid (e.g. V(s)), walls dark, special cells marked by
///        their glyph, with a colour bar.
/// @param map The grid.
/// @param values One value per state (walls ignored; NaN draws grey and is left out of the scale,
///        e.g. for states the agent never occupies).
/// @param options Labels and colours.
/// @return The plot (axes hidden); the subtitle gives the value range over open cells.
/// @throws std::invalid_argument If values do not match the grid or no open cell has a finite value.
/// @par Example
/// @code
/// const auto m = dm::rl::GridMap::parse("S . G\n");
/// std::println("{}", dm::rl::plot_grid_values(m, {-2, -1, 0}).subtitle_text()); // values from -2 to 0
/// @endcode
/// @see plot_state_visits()
[[nodiscard]] graphics::RPlot plot_grid_values(const GridMap& map, const std::vector<double>& values, const GridPlotOptions& options = {});

/// @brief Grid moves in environments::GridBase action order: up, right, down, left, as (row, column) steps.
inline const std::vector<std::array<int, 2>> kGridMoves{{-1, 0}, {0, 1}, {1, 0}, {0, -1}};

/// @brief The greedy policy of action values as probabilities, ties shared equally.
/// @param q q[state][action].
/// @param tolerance Values within this of the maximum count as tied.
/// @return p[state][action]; a row with a non-finite value gives all zeros.
/// @throws std::invalid_argument For an empty table or ragged rows.
/// @par Example
/// @code
/// std::println("{}", dm::rl::greedy_probabilities({{1, 1, 0}})[0][1]); // 0.5
/// @endcode
[[nodiscard]] std::vector<std::vector<double>> greedy_probabilities(const std::vector<std::vector<double>>& q, double tolerance = 1e-9);

/// @brief Draws a policy over the grid: from each open, non-goal cell one arrow per action with
///        probability above 0.01, its length proportional to the probability (a deterministic
///        policy shows one full arrow per cell). Cells whose probabilities are all zero are skipped.
/// @param map The grid.
/// @param probabilities p[state][action].
/// @param moves (row, column) step of each action (default kGridMoves).
/// @param title Title.
/// @return The plot (axes hidden); the subtitle counts deterministic cells.
/// @throws std::invalid_argument If shapes do not match or a probability is negative or not finite.
/// @par Example
/// @code
/// const auto m = dm::rl::GridMap::parse("S . G\n");
/// const auto p = dm::rl::plot_grid_policy(m, {{0, 1, 0, 0}, {0, .5, .5, 0}, {1, 0, 0, 0}});
/// std::println("{}", p.subtitle_text()); // 1 of 2 cells deterministic
/// @endcode
/// @see greedy_probabilities()
[[nodiscard]] graphics::RPlot plot_grid_policy(const GridMap& map, const std::vector<std::vector<double>>& probabilities,
                                               const std::vector<std::array<int, 2>>& moves = kGridMoves, const std::string& title = "Policy");

/// @brief Draws action values as one grid map per action on a shared colour scale, each greedy
///        cell outlined. Non-finite values draw grey and are left out of the scale.
/// @param map The grid.
/// @param q q[state][action].
/// @param action_names One name per action (empty: "action k").
/// @param options Title, labels and colours (value_label labels the scale).
/// @return A layout with one panel per action (at most two per row).
/// @throws std::invalid_argument For mismatched shapes or no finite values.
/// @par Example
/// @code
/// const auto m = dm::rl::GridMap::parse("S G\n");
/// std::println("{}", dm::rl::plot_grid_q_values(m, {{0, 1}, {0, 0}}, {"a", "b"}).panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_grid_q_values(const GridMap& map, const std::vector<std::vector<double>>& q,
                                                   const std::vector<std::string>& action_names = {}, const GridPlotOptions& options = {});

/// @brief Draws action values as grouped bars, one group per state, the greedy bar outlined.
/// @param state_names One name per state.
/// @param q q[state][action].
/// @param action_names One name per action.
/// @param title Title.
/// @return The plot.
/// @throws std::invalid_argument For mismatched shapes.
/// @par Example
/// @code
/// std::println("{}", dm::rl::plot_q_value_bars({"s"}, {{1, 2}}, {"a", "b"}).x_label_text()); // state
/// @endcode
[[nodiscard]] graphics::RPlot plot_q_value_bars(const std::vector<std::string>& state_names, const std::vector<std::vector<double>>& q,
                                                const std::vector<std::string>& action_names, const std::string& title = "Action values");

/// @brief Draws visit counts over the grid, coloured on a log10(1 + count) scale and labelled with
///        the count.
/// @param map The grid.
/// @param counts One count per state.
/// @param title Title.
/// @return The plot; the subtitle reads "k of n open cells visited; v visits".
/// @throws std::invalid_argument For a size mismatch or negative counts.
/// @par Example
/// @code
/// const auto m = dm::rl::GridMap::parse("S . G\n");
/// std::println("{}", dm::rl::plot_state_visits(m, {5, 0, 1}).subtitle_text()); // 2 of 3 open cells visited; 6 visits
/// @endcode
[[nodiscard]] graphics::RPlot plot_state_visits(const GridMap& map, const std::vector<double>& counts, const std::string& title = "State visits");

/// @brief Draws state-index paths over the grid as lines through cell centres, jittered per path so
///        overlapping paths stay distinguishable, with start and end markers.
/// @param map The grid.
/// @param paths Visited state indices, one vector per rollout.
/// @param names One legend name per path (empty: "rollout k").
/// @param title Title.
/// @return The plot; the subtitle gives each path's step count.
/// @throws std::invalid_argument For no paths, an empty path, a state outside the grid, or a move
///         between non-adjacent cells (other than staying put or a reset to the start).
/// @par Example
/// @code
/// const auto m = dm::rl::GridMap::parse("S . G\n");
/// std::println("{}", dm::rl::plot_grid_trajectories(m, {{0, 1, 2}}).subtitle_text()); // rollout 1: 2 steps
/// @endcode
[[nodiscard]] graphics::RPlot plot_grid_trajectories(const GridMap& map, const std::vector<std::vector<std::size_t>>& paths,
                                                     const std::vector<std::string>& names = {}, const std::string& title = "Trajectories");

/// @brief Draws state variables against time for several rollouts, one panel per variable.
/// @param rollouts rollouts[k][t][j]: variable j at step t of rollout k (rollouts may differ in length).
/// @param variable_names One name per variable.
/// @param dt Time per step (the x axis is t · dt).
/// @param title Layout title.
/// @param rollout_names One legend name per rollout (empty: "rollout k").
/// @return A layout with one panel per variable (at most two per row); the legend is in the first.
/// @throws std::invalid_argument For no rollouts, empty rollouts, rows of the wrong width, dt ≤ 0, or
///         the wrong number of rollout names.
/// @par Example
/// @code
/// const auto l = dm::rl::plot_state_traces({{{0, 1}, {1, 0}}}, {"x", "v"}, 0.1);
/// std::println("{}", l.panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_state_traces(const std::vector<std::vector<std::vector<double>>>& rollouts,
                                                  const std::vector<std::string>& variable_names, double dt = 1.0,
                                                  const std::string& title = "State variables",
                                                  const std::vector<std::string>& rollout_names = {});

/// @brief One node of a search tree for plot_search_tree(): parents precede children.
struct SearchTreeNode {
  long parent{-1};       ///< Parent index; −1 for the root (exactly one root, at index 0).
  std::string label;     ///< Edge label, e.g. the incoming action.
  double visits{0};      ///< Visit count.
  double value{0};       ///< Value from the root player's point of view, in [−1, 1].
};

/// @brief Options for plot_search_tree().
struct SearchTreeOptions {
  int max_depth{3};             ///< Deepest level drawn (root = 0).
  std::size_t max_children{4};  ///< Most-visited children drawn per node; the rest are counted.
  double min_visits{1};         ///< Children with fewer visits are not drawn.
  std::string title{"Search tree"};  ///< Title.
};

/// @brief Draws the most-visited part of a search tree top-down: node area proportional to visits,
///        colour the value from the root player's view (red −1, white 0, blue +1), edges labelled
///        with the action and drawn wider for more visits, "visits | value" under each node, and
///        "+k more" beside nodes whose other children are hidden.
/// @param nodes The tree (e.g. converted from planning::Mcts::last_tree()).
/// @param options Depth, breadth and visit cut-offs.
/// @return The plot (axes hidden); the subtitle gives the root visits and the nodes drawn.
/// @throws std::invalid_argument For an empty tree, a root that is not node 0, a parent index that
///         does not precede its child, negative visits or a value outside [−1, 1].
/// @par Example
/// @code
/// const auto p = dm::rl::plot_search_tree({{-1, "root", 10, 0.2}, {0, "a", 7, 0.5}, {0, "b", 3, -0.4}});
/// std::println("{}", p.subtitle_text()); // root visits 10; 3 of 3 nodes drawn; labels: visits | value
/// @endcode
/// @par References
/// - C. B. Browne et al. (2012). A survey of Monte Carlo tree search methods. IEEE TCIAIG 4(1).
[[nodiscard]] graphics::RPlot plot_search_tree(const std::vector<SearchTreeNode>& nodes, const SearchTreeOptions& options = {});

/// @brief Draws what a prioritized replay buffer holds and what it samples: a histogram of
///        log10 priority, and the distribution of a per-transition quantity (reward, return, TD
///        target...) among stored transitions against the same distribution weighted by sampling
///        probability (priority / total). A quantity with at most 12 distinct values (e.g. rewards)
///        gets one labelled bar pair per value instead of histogram bins.
/// @param priorities One priority per stored transition (positive).
/// @param returns The quantity per stored transition.
/// @param bins Histogram bins (at least 1).
/// @param return_label Name of the quantity.
/// @param title Layout title.
/// @return A 1 × 2 layout; the left subtitle gives the sampling share of the top 10% of priorities.
/// @throws std::invalid_argument For empty or mismatched inputs, non-positive or non-finite priorities,
///         non-finite returns, or zero bins.
/// @par Example
/// @code
/// const auto l = dm::rl::plot_replay_distributions({1, 1, 8}, {0, 0, 1}, 2);
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - T. Schaul, J. Quan, I. Antonoglou and D. Silver (2016). Prioritized experience replay. ICLR.
[[nodiscard]] graphics::RLayout plot_replay_distributions(const std::vector<double>& priorities, const std::vector<double>& returns,
                                                          std::size_t bins = 30, const std::string& return_label = "return",
                                                          const std::string& title = "Replay buffer");

/// @brief Draws one curve per agent of a per-episode quantity (return, steps, reward share...),
///        faint raw values under a trailing moving average, optionally with the team total.
/// @param agent_names One name per agent.
/// @param values values[agent][episode]; all agents must have the same number of episodes.
/// @param window Moving-average window (at least 1).
/// @param value_label y-axis label.
/// @param team_total Also draw the sum over agents (dashed).
/// @param title Title.
/// @return The plot; the subtitle gives each agent's mean over the last @p window episodes.
/// @throws std::invalid_argument For no agents, mismatched names, ragged or empty series,
///         non-finite values, or a zero window.
/// @par Example
/// @code
/// const auto p = dm::rl::plot_agent_returns({"a", "b"}, {{1, 2, 3}, {0, 0, 1}}, 2);
/// std::println("{}", p.subtitle_text()); // last 2 episodes: a 2.5, b 0.5
/// @endcode
/// @see plot_learning_curves()
[[nodiscard]] graphics::RPlot plot_agent_returns(const std::vector<std::string>& agent_names, const std::vector<std::vector<double>>& values,
                                                 std::size_t window = 20, const std::string& value_label = "episode return",
                                                 bool team_total = false, const std::string& title = "Per-agent returns");

/// @brief Draws an agent-to-agent matrix (attention weights, message gains, measured influence...)
///        as an annotated heatmap: row = sending agent, column = receiving agent, diagonal outlined.
/// @param weights weights[from][to], square.
/// @param agent_names One name per agent.
/// @param value_label Colour-bar label.
/// @param title Title.
/// @return The plot; the subtitle compares the mean off-diagonal and diagonal entries.
/// @throws std::invalid_argument For a non-square or empty matrix, mismatched names or non-finite values.
/// @par Example
/// @code
/// const auto p = dm::rl::plot_agent_influence({{1, 0.5}, {0.25, 1}}, {"a", "b"});
/// std::println("{}", p.subtitle_text()); // mean between agents 0.375, mean self 1
/// @endcode
[[nodiscard]] graphics::RPlot plot_agent_influence(const std::vector<std::vector<double>>& weights, const std::vector<std::string>& agent_names,
                                                   const std::string& value_label = "weight", const std::string& title = "Agent interactions");

/// @brief Options for plot_qd_archive().
struct QdArchiveOptions {
  std::array<std::string, 2> descriptor_names{"descriptor 1", "descriptor 2"};  ///< Axis labels.
  std::string fitness_label{"fitness"};  ///< Colour-bar label.
  /// Colour range; NaN (the default) uses the range of the filled cells. Set it to share one scale
  /// between several archives (e.g. successive generations).
  std::array<double, 2> fitness_range{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
  std::string title{"Quality-diversity archive"};  ///< Title.
};

/// @brief Draws a quality-diversity archive as a heatmap over two behaviour descriptors: filled
///        cells coloured by their elite's fitness, empty cells left blank, the best elite outlined.
///
/// Subtitle: "k of n cells filled; best b (outlined); QD score q", where the QD score is the sum over filled
/// cells of (fitness − lowest colour-range value), so it grows with both coverage and quality.
/// @param fitness fitness[i · cols + j] for cell (i, j), i along descriptor 1; NaN marks an empty cell.
/// @param bins {cells along descriptor 1, cells along descriptor 2}.
/// @param widths Cell width along each descriptor (cells start at 0).
/// @param options Names, colour range and title.
/// @return The plot.
/// @throws std::invalid_argument For a size mismatch, non-positive bins or widths, or no filled cell.
/// @par Example
/// @code
/// const double e = std::nan("");
/// const auto p = dm::rl::plot_qd_archive({1, e, e, 3}, {2, 2}, {1, 1});
/// std::println("{}", p.subtitle_text()); // 2 of 4 cells filled; best 3 (outlined); QD score 2
/// @endcode
/// @par References
/// - J.-B. Mouret and J. Clune (2015). Illuminating search spaces by mapping elites. arXiv:1504.04909.
/// - J. K. Pugh, L. B. Soros and K. O. Stanley (2016). Quality diversity: a new frontier for
///   evolutionary computation. Frontiers in Robotics and AI 3:40.
[[nodiscard]] graphics::RPlot plot_qd_archive(const std::vector<double>& fitness, std::array<std::size_t, 2> bins, std::array<double, 2> widths,
                                              const QdArchiveOptions& options = {});

/// @brief plot_qd_archive() of a MapElites archive.
/// @param archive The archive.
/// @param options Names, colour range and title.
/// @return The plot.
/// @throws std::invalid_argument If the archive is empty.
/// @par Example
/// @code
/// dm::rl::MapElites a({2,2},{1.,1.});
/// a.insert({0.,0.},1.,{});
/// std::println("{}", dm::rl::plot_qd_archive(a).subtitle_text()); // 1 of 4 cells filled; best 1 (outlined); QD score 0
/// @endcode
[[nodiscard]] graphics::RPlot plot_qd_archive(const MapElites& archive, const QdArchiveOptions& options = {});

/// @brief One scalar logged during training (ε, policy entropy, TD error, a Q estimate, a loss...).
struct TrainingMonitor {
  std::string name;            ///< Panel title and y label.
  std::vector<double> steps;   ///< Step (or update) of each value, increasing.
  std::vector<double> values;  ///< Logged values.
  bool log10{false};           ///< Plot log10 of the averaged values (values must be ≥ 0, averages > 0).
};

/// @brief Draws each logged scalar in its own panel: the values faint (averaged in consecutive bins
///        when there are more than @p max_points), a trailing moving average on top, and in the
///        subtitle the mean of the first and the last @p window values. Log panels take log10 after
///        averaging, so exact zeros (e.g. a TD error of 0) are allowed.
/// @param monitors Logged scalars (at most two panels per row).
/// @param window Moving-average window (at least 1).
/// @param title Layout title.
/// @param max_points Points drawn per line at most (at least 2); keeps long logs small.
/// @return The layout.
/// @throws std::invalid_argument For no monitors, a zero window, max_points < 2, mismatched or empty
///         series, non-increasing steps, non-finite values, or on a log10 panel a negative value or an
///         average of zero.
/// @par Example
/// @code
/// const auto l = dm::rl::plot_training_monitors({{"epsilon", {0, 1, 2, 3}, {1, 0.5, 0.25, 0.125}}}, 2);
/// std::println("{}", l.panel_count()); // 1
/// @endcode
/// @see plot_learning_curves()
[[nodiscard]] graphics::RLayout plot_training_monitors(const std::vector<TrainingMonitor>& monitors, std::size_t window = 50,
                                                       const std::string& title = "Training monitors", std::size_t max_points = 1500);

} // namespace datamunge::rl
