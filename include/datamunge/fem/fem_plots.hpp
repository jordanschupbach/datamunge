#pragma once
/// @file fem_plots.hpp
/// @brief Figures for two-dimensional finite-element results: the mesh, the P1 solution field and
///        the error by element.
#include <datamunge/fem/mesh2d.hpp>
#include <datamunge/plot/plot.hpp>

#include <functional>
#include <string>
#include <vector>

namespace datamunge::fem {

/// @brief L2 error of a P1 field on each triangle, ‖u_h − u‖ over the element, by the
///        edge-midpoint rule (exact for quadratics).
/// @param mesh The mesh.
/// @param u Nodal values (one per mesh node).
/// @param exact The exact solution.
/// @return One error per triangle.
/// @throws std::invalid_argument If u does not have one value per node.
/// @par Example
/// @code
/// const auto m = dm::fem::make_rectangular_mesh2d(0, 0, 1, 1, 1, 1);
/// const auto e = dm::fem::element_l2_errors(m, {0, 1, 0, 1}, [](double x, double) { return x; });
/// std::println("{} {}", e.size(), e[0]); // 2 0
/// @endcode
[[nodiscard]] std::vector<double> element_l2_errors(const Mesh2D& mesh, const std::vector<double>& u, const std::function<double(double, double)>& exact);

/// @brief Options for plot_fem_2d().
struct FEMPlotOptions {
  std::function<double(double, double)> exact;  ///< Optional exact solution; adds the error-by-element panel.
  std::vector<int> boundary;                     ///< Optional boundary (e.g. Dirichlet) nodes, drawn as larger dots on the mesh.
  std::string value_label{"u"};                  ///< Name of the field.
  std::string title{"Finite-element solution"};  ///< Layout title.
};

/// @brief Draws a two-dimensional P1 result: the mesh (with boundary nodes), the field (each
///        triangle filled by the mean of its nodal values, with a colour bar), and, when the exact
///        solution is given, each triangle's L2 error on a log colour scale.
/// @param mesh The mesh.
/// @param u Nodal values.
/// @param options Exact solution, boundary nodes and labels.
/// @return A 1 × 2 or 1 × 3 layout. Subtitles give the node and triangle counts and the smallest
///         and largest angle; the field range; and the total L2 error with the largest element error.
/// @throws std::invalid_argument For an empty mesh, a wrong-length u, a boundary index out of range
///         or a degenerate triangle.
/// @par Example
/// @code
/// const auto m = dm::fem::make_rectangular_mesh2d(0, 0, 1, 1, 2, 2);
/// std::vector<double> u;
/// for (const auto& p : m.nodes) u.push_back(p.x);
/// const auto l = dm::fem::plot_fem_2d(m, u);
/// std::println("{}", l.panel(0).subtitle_text()); // 9 nodes, 8 triangles; angles 45° to 90°
/// @endcode
/// @par References
/// - S. C. Brenner and L. R. Scott (2008). The Mathematical Theory of Finite Element Methods, 3rd ed. Springer, §4.4 (interpolation error and mesh quality).
[[nodiscard]] graphics::RLayout plot_fem_2d(const Mesh2D& mesh, const std::vector<double>& u, const FEMPlotOptions& options = {});

}  // namespace datamunge::fem
