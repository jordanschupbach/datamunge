#pragma once
/// @file som_plots.hpp
/// @brief U-matrix, component planes and hit counts for a fitted self-organising map codebook.

#include <datamunge/algorithms/self_organizing_map.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// @brief Unified distance matrix: for each unit, the mean Euclidean distance from its codebook
///        vector to those of its 4-connected grid neighbours (Ultsch and Siemon 1990).
///
/// High values mark boundaries between clusters on the map; low values mark cluster interiors.
/// @param som Fitted map with rows · cols codebook vectors.
/// @return rows × cols values, row r of the grid first.
/// @throws std::invalid_argument If the codebook size disagrees with the grid, or the grid has a single unit.
/// @par Example
/// @code
/// const dm::algorithms::SelfOrganizingMap m{1, 3, 1, {{0}, {1}, {3}}};
/// const auto u = dm::algorithms::som_u_matrix(m);
/// std::println("{} {} {}", u[0][0], u[0][1], u[0][2]); // 1 1.5 2
/// @endcode
/// @par References
/// - A. Ultsch and H. P. Siemon (1990). Kohonen's self organizing feature maps for exploratory data analysis. Proc. INNC'90, 305–308.
/// @see plot_som_u_matrix(), som_hit_counts()
[[nodiscard]] std::vector<std::vector<double>> som_u_matrix(const SelfOrganizingMap& som);

/// @brief Counts how many inputs have each unit as best-matching unit (lowest index on ties).
/// @param som Fitted map.
/// @param data Input rows with som.dim columns.
/// @return rows × cols counts.
/// @throws std::invalid_argument As som_bmu().
/// @par Example
/// @code
/// const dm::algorithms::SelfOrganizingMap m{1, 2, 1, {{0}, {2}}};
/// const auto h = dm::algorithms::som_hit_counts(m, {{0.1}, {1.9}, {2.5}});
/// std::println("{} {}", h[0][0], h[0][1]); // 1 2
/// @endcode
/// @see plot_som_hits()
[[nodiscard]] std::vector<std::vector<std::size_t>> som_hit_counts(const SelfOrganizingMap& som, const std::vector<std::vector<double>>& data);

/// @brief Draws the U-matrix as a heatmap over the map grid, map row 0 at the top (as in the
///        returned matrices), with grid indices as tick labels.
///
/// Subtitle: "mean neighbour distance a to b; median m".
/// @param som Fitted map.
/// @return The plot.
/// @throws std::invalid_argument As som_u_matrix().
/// @par Example
/// @code
/// const dm::algorithms::SelfOrganizingMap m{1, 3, 1, {{0}, {1}, {3}}};
/// std::println("{}", dm::algorithms::plot_som_u_matrix(m).subtitle_text()); // mean neighbour distance 1 to 2; median 1.5
/// @endcode
/// @see som_u_matrix()
[[nodiscard]] graphics::RPlot plot_som_u_matrix(const SelfOrganizingMap& som);

/// @brief Draws one heatmap per input dimension showing that coordinate of every codebook vector
///        (Kohonen's component planes), each with its own colour scale.
///
/// Panel titles are the names; subtitles read "a to b".
/// @param som Fitted map.
/// @param names One name per input dimension (empty uses "x1", "x2", …).
/// @param columns Panels per layout row (0 uses all dimensions in one row).
/// @return The layout.
/// @throws std::invalid_argument If names has the wrong length or the codebook disagrees with the grid.
/// @par Example
/// @code
/// const dm::algorithms::SelfOrganizingMap m{1, 2, 2, {{0, 5}, {1, 7}}};
/// std::println("{}", dm::algorithms::plot_som_component_planes(m, {"a", "b"}).panel(1).subtitle_text()); // 5 to 7
/// @endcode
/// @see plot_som_u_matrix()
[[nodiscard]] graphics::RLayout plot_som_component_planes(const SelfOrganizingMap& som, const std::vector<std::string>& names = {},
                                                          std::size_t columns = 0);

/// @brief Draws hit counts per unit as a heatmap with the count written in each cell.
///
/// With class labels, each non-empty cell also shows its majority class, and the subtitle adds
/// the share of inputs whose unit's majority class matches their own ("purity P%").
/// Subtitle: "N inputs on U of M units (E empty); most hits H".
/// @param som Fitted map.
/// @param data Input rows.
/// @param labels Optional class label per row (empty for none).
/// @return The plot.
/// @throws std::invalid_argument If labels has the wrong length, or as som_hit_counts().
/// @par Example
/// @code
/// const dm::algorithms::SelfOrganizingMap m{1, 2, 1, {{0}, {2}}};
/// std::println("{}", dm::algorithms::plot_som_hits(m, {{0.1}, {1.9}, {2.5}}).subtitle_text()); // 3 inputs on 2 of 2 units (0 empty); most hits 2
/// @endcode
/// @see som_hit_counts()
[[nodiscard]] graphics::RPlot plot_som_hits(const SelfOrganizingMap& som, const std::vector<std::vector<double>>& data,
                                            const std::vector<int>& labels = {});

} // namespace datamunge::algorithms
