#pragma once
/// @file embedding_plots.hpp
/// @brief Annotated scatter plots of any two-dimensional embedding (PCA, MDS, Isomap, t-SNE, UMAP, …).

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/embedding_quality.hpp>
#include <datamunge/stats/optimization_trace.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_embedding_annotated().
struct EmbeddingPlotOptions {
  std::vector<std::string> groups;       ///< Categorical colouring, one per point (empty for none).
  std::vector<double> values;            ///< Continuous colouring, one per point, with a colour bar (used when groups is empty).
  std::string value_label;               ///< Colour-bar title for values.
  std::vector<std::string> point_labels; ///< Text per point; drawn for the points in label_points.
  std::vector<std::size_t> label_points; ///< Indices of points to label.
  bool hulls{false};                     ///< Draw the convex hull of each group.
  bool density_contours{false};          ///< Draw a kernel-density contour of each group, at half its peak.
  std::size_t column_x{0};               ///< Embedding column on the x axis.
  std::size_t column_y{1};               ///< Embedding column on the y axis.
  std::string title{"Embedding"};        ///< Plot title.
  std::string x_label;                   ///< X-axis label; empty uses "dimension i".
  std::string y_label;                   ///< Y-axis label; empty uses "dimension j".
  std::vector<double> window;            ///< Fixed plotting window {x0, x1, y0, y1}; empty fits the data (with legend headroom).
};

/// @brief Draws two columns of an embedding with annotations: points coloured by group (class
///        palette) or by a continuous value (viridis with a colour bar), labels for chosen points,
///        and per-group convex hulls or density contours.
///
/// Density contours use a Gaussian kernel with Scott's bandwidth per axis on a 60 × 60 grid and are
/// drawn at half of each group's peak density, in a darker shade of the group colour. With groups, the subtitle reads "G groups; mean
/// silhouette S in the embedding" (Euclidean, from silhouette_analysis()); with values, "colour:
/// LABEL from a to b"; otherwise "N points".
/// @param embedding Points (rows) by embedding dimensions.
/// @param options Colouring and annotations.
/// @return The plot.
/// @throws std::invalid_argument If a column is out of range, an annotation vector has the wrong length, a labelled index is out of range, values are not finite, or window does not have four entries.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> e(4, 2, {0, 0, 0.1, 0, 5, 5, 5.1, 5});
/// const auto p = dm::stats::plot_embedding_annotated(e, {.groups = {"a", "a", "b", "b"}, .hulls = true});
/// std::println("{}", p.subtitle_text()); // 2 groups; mean silhouette 0.986 in the embedding
/// @endcode
/// @par References
/// - L. van der Maaten and G. Hinton (2008). Visualizing data using t-SNE. JMLR 9, 2579–2605 (on reading embeddings).
/// - P. J. Rousseeuw (1987). Silhouettes. J. Comput. Appl. Math. 20, 53–65.
/// @see silhouette_analysis(), trustworthiness()
[[nodiscard]] graphics::RPlot plot_embedding_annotated(const linalg::DenseMatrix<double>& embedding, const EmbeddingPlotOptions& options = {});

/// @brief One named embedding for plot_neighbourhood_quality().
struct NamedEmbedding {
  std::string name;                       ///< Legend name.
  linalg::DenseMatrix<double> embedding;  ///< Points in the same row order as the data.
};

/// @brief Draws trustworthiness (left) and continuity (right) against neighbourhood size k = 1 …
///        @p max_k, one line per embedding.
///
/// Each panel's subtitle names the best embedding at @p report_k: "at k = K: NAME best (V)". Earlier
/// embeddings are drawn with wider lines, so curves that coincide stay distinguishable.
/// @param data Original points.
/// @param embeddings Embeddings to compare.
/// @param max_k Largest neighbourhood size (1 <= max_k < n/2).
/// @param report_k Neighbourhood size named in the subtitles (clamped to max_k).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If @p embeddings is empty, or as neighbourhood_quality().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(6, 1, {0, 1, 2, 3, 4, 5}), Y(6, 1, {0, 1, 2, 3, 5, 4});
/// const auto l = dm::stats::plot_neighbourhood_quality(X, {{"same", X}, {"swap", Y}}, 2, 2);
/// std::println("{}", l.panel(0).subtitle_text()); // at k = 2: same best (1)
/// @endcode
/// @par References
/// - J. Venna and S. Kaski (2001). Neighborhood preservation in nonlinear projection methods. ICANN 2001, 485–491.
/// @see neighbourhood_quality(), plot_co_ranking()
[[nodiscard]] graphics::RLayout plot_neighbourhood_quality(const linalg::DenseMatrix<double>& data, const std::vector<NamedEmbedding>& embeddings,
                                                           std::size_t max_k, std::size_t report_k = 10);

/// @brief Draws the top-left @p max_rank × @p max_rank block of a co-ranking matrix as a heatmap
///        of log(1 + count), data rank down the rows and embedding rank across the columns.
///
/// Counts right of the diagonal are *extrusions* (pairs further apart in the embedding), left of
/// it *intrusions* (closer). The subtitle reads "within rank R: P% on the diagonal, I% intrusions,
/// E% extrusions" (shares of the pairs whose data rank is at most R).
/// @param Q Co-ranking matrix from co_ranking_matrix().
/// @param max_rank Ranks shown.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If @p Q is not square or @p max_rank is 0 or larger than Q.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(3, 1, {0.0, 1.0, 3.0});
/// std::println("{}", dm::stats::plot_co_ranking(dm::stats::co_ranking_matrix(X, X), 2).subtitle_text()); // within rank 2: 100.0% on the diagonal, 0.0% intrusions, 0.0% extrusions
/// @endcode
/// @see co_ranking_matrix()
[[nodiscard]] graphics::RPlot plot_co_ranking(const linalg::DenseMatrix<double>& Q, std::size_t max_rank, const std::string& title = "Co-ranking matrix");

/// @brief Pairwise distances behind a Shepard diagram.
struct ShepardDiagram {
  std::vector<double> data_distance;      ///< Euclidean distance in the data, one per unordered pair (i < j, row-major).
  std::vector<double> embedded_distance;  ///< Euclidean distance in the embedding, same pairs.
  std::vector<double> disparity;          ///< Isotonic (non-decreasing) fit of embedded on data distance.
  double stress1{0};                      ///< Kruskal's stress-1: sqrt(Σ(d − d̂)² / Σ d²) over embedded distances d and disparities d̂.
  double spearman{0};                     ///< Spearman rank correlation of data and embedded distances (average ranks for ties).
};

/// @brief Computes the pairwise distances, monotone fit, stress-1 and rank correlation of any embedding.
///
/// Works for any method, including those with an arbitrary scale (t-SNE, UMAP): stress-1 uses the
/// isotonic fit, so it measures departures from *some* monotone relationship, not from equality.
/// @param data Original points, one per row.
/// @param embedding Embedded points, one per row, in the same order.
/// @return The diagram data.
/// @throws std::invalid_argument If the row counts differ or there are fewer than three rows.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(3, 1, {0.0, 1.0, 3.0}), Y(3, 1, {0.0, 2.0, 6.0});
/// const auto s = dm::stats::shepard_diagram(X, Y);
/// std::println("{} {}", s.stress1, s.spearman); // 0 1
/// @endcode
/// @par References
/// - J. B. Kruskal (1964). Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis. Psychometrika 29, 1–27.
/// - R. N. Shepard (1962). The analysis of proximities. Psychometrika 27, 125–140.
/// @see plot_shepard_diagram(), fit_isotonic()
[[nodiscard]] ShepardDiagram shepard_diagram(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding);

/// @brief Draws a Shepard diagram for any embedding: embedded against data distance for every
///        pair, with the isotonic fit in orange.
///
/// The subtitle reads "stress-1 S; Spearman R; P pairs".
/// @param data Original points.
/// @param embedding Embedded points in the same order.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument As shepard_diagram().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(3, 1, {0.0, 1.0, 3.0}), Y(3, 1, {0.0, 2.0, 6.0});
/// std::println("{}", dm::stats::plot_shepard_diagram(X, Y).subtitle_text()); // stress-1 0; Spearman 1; 3 pairs
/// @endcode
/// @par References
/// - J. B. Kruskal (1964). Psychometrika 29, 1–27.
/// @see shepard_diagram(), plot_shepard_comparison()
[[nodiscard]] graphics::RPlot plot_shepard_diagram(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding,
                                                   const std::string& title = "Shepard diagram");

/// @brief Draws plot_shepard_diagram() for several embeddings side by side, one panel each,
///        titled by name.
/// @param data Original points.
/// @param embeddings Embeddings to compare.
/// @return A 1 × m layout.
/// @throws std::invalid_argument If @p embeddings is empty, or as shepard_diagram().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(3, 1, {0.0, 1.0, 3.0}), Y(3, 1, {0.0, 3.0, 1.0});
/// const auto l = dm::stats::plot_shepard_comparison(X, {{"same", X}, {"swap", Y}});
/// std::println("{}", l.panel(1).subtitle_text()); // stress-1 0.378; Spearman -1; 3 pairs
/// @endcode
/// @see plot_shepard_diagram(), plot_neighbourhood_quality()
[[nodiscard]] graphics::RLayout plot_shepard_comparison(const linalg::DenseMatrix<double>& data, const std::vector<NamedEmbedding>& embeddings);

/// @brief Euclidean distances between all rows of @p points.
/// @param points Points, one per row.
/// @return The symmetric n × n distance matrix with a zero diagonal.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> P(2, 2, {0.0, 0.0, 3.0, 4.0});
/// std::println("{}", dm::stats::euclidean_distances(P)(0, 1)); // 5
/// @endcode
/// @see dimension_fit()
[[nodiscard]] linalg::DenseMatrix<double> euclidean_distances(const linalg::DenseMatrix<double>& points);

/// @brief How well embeddings of increasing dimension reproduce a set of reference distances.
struct DimensionFit {
  std::vector<std::size_t> dimension;    ///< Embedding dimension (columns), in input order.
  std::vector<double> residual_variance; ///< 1 − R², R the Pearson correlation of reference and embedded distances over all pairs.
  std::vector<double> stress1;           ///< Kruskal's stress-1 against the isotonic fit, as shepard_diagram().
};

/// @brief Computes residual variance and stress-1 of each embedding against reference distances.
///
/// Pass Euclidean distances of the data for linear methods, or the graph distances a method tries
/// to keep (e.g. Isomap's geodesic_distances()), as in Tenenbaum, de Silva and Langford (2000).
/// @param reference Symmetric n × n reference distances.
/// @param embeddings Embeddings, typically of dimension 1, 2, …, each with n rows.
/// @return The curves, one entry per embedding.
/// @throws std::invalid_argument If @p reference is not square, @p embeddings is empty, or a row count differs.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(3, 2, {0.0, 0.0, 1.0, 0.0, 0.0, 2.0});
/// const dm::linalg::DenseMatrix<double> Y(3, 1, {0.0, 1.0, 2.0});
/// const auto f = dm::stats::dimension_fit(dm::stats::euclidean_distances(X), {Y, X});
/// std::println("{:.3f} {}", f.residual_variance[0], f.residual_variance[1]); // 0.887 0
/// @endcode
/// @par References
/// - J. B. Tenenbaum, V. de Silva and J. C. Langford (2000). A global geometric framework for nonlinear dimensionality reduction. Science 290, 2319–2323.
/// - J. B. Kruskal (1964). Psychometrika 29, 1–27.
/// @see plot_dimension_selection(), shepard_diagram()
[[nodiscard]] DimensionFit dimension_fit(const linalg::DenseMatrix<double>& reference, const std::vector<linalg::DenseMatrix<double>>& embeddings);

/// @brief One method's curve for plot_dimension_selection().
struct NamedDimensionFit {
  std::string name;  ///< Legend name.
  DimensionFit fit;  ///< From dimension_fit().
};

/// @brief Draws residual variance (left) and stress-1 (right) against embedding dimension, one
///        line per method, with a grey guide line at @p threshold on the left.
///
/// The left subtitle names, for each method, the smallest dimension whose residual variance is
/// below @p threshold ("NAME: d = D"; "NAME: none" if no dimension qualifies), joined by "; ".
/// @param fits Curves to draw.
/// @param threshold Residual-variance level used for the subtitle and the guide line.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If @p fits is empty or a curve is empty.
/// @par Example
/// @code
/// const dm::stats::DimensionFit f{{1, 2}, {0.2, 0.01}, {0.3, 0.05}};
/// std::println("{}", dm::stats::plot_dimension_selection({{"m", f}}).panel(0).subtitle_text()); // below 0.05: m: d = 2
/// @endcode
/// @par References
/// - J. B. Tenenbaum, V. de Silva and J. C. Langford (2000). Science 290, 2319–2323 (Fig. 2).
/// @see dimension_fit()
[[nodiscard]] graphics::RLayout plot_dimension_selection(const std::vector<NamedDimensionFit>& fits, double threshold = 0.05);

/// @brief A symmetric k-nearest-neighbour graph.
struct NeighbourGraph {
  std::size_t k{0};                                      ///< Neighbours per point.
  std::vector<std::pair<std::size_t, std::size_t>> edges;///< Undirected edges (i < j), sorted; an edge exists when either point is among the other's k nearest.
  std::size_t components{0};                             ///< Connected components.
};

/// @brief Builds the union k-nearest-neighbour graph used by Isomap, LLE, Laplacian eigenmaps
///        and UMAP (Euclidean distances, ties broken by row order).
/// @param points Points, one per row.
/// @param k Neighbours per point, 1 <= k < n.
/// @return The graph.
/// @throws std::invalid_argument If @p k is out of range.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> P(4, 1, {0.0, 1.0, 10.0, 11.0});
/// const auto g = dm::stats::neighbour_graph(P, 1);
/// std::println("{} edges, {} components", g.edges.size(), g.components); // 2 edges, 2 components
/// @endcode
/// @see plot_neighbour_graph()
[[nodiscard]] NeighbourGraph neighbour_graph(const linalg::DenseMatrix<double>& points, std::size_t k);

/// @brief Options for plot_neighbour_graph().
struct NeighbourGraphPlotOptions {
  std::vector<double> values;   ///< Optional point colouring (viridis), one per point.
  double long_edge_factor{4.0}; ///< Edges longer than this multiple of the median drawn edge length are drawn in orange.
  std::string title{"Neighbour graph"}; ///< Plot title.
  std::string x_label{"dimension 1"};   ///< X-axis label.
  std::string y_label{"dimension 2"};   ///< Y-axis label.
};

/// @brief Draws a neighbour graph on any two-dimensional view of the same points: the data,
///        an embedding, or known intrinsic coordinates.
///
/// Edges much longer in the view than the median edge are drawn in orange: on an embedding or on
/// true coordinates they reveal shortcuts the graph took across a fold. The subtitle reads "E edges
/// (k = K), C component(s); L long edge(s) (> F× median)".
/// @param view Points to draw, n × 2 (extra columns are ignored).
/// @param graph Graph over the same n points, from neighbour_graph().
/// @param options Colouring and labels.
/// @return The plot.
/// @throws std::invalid_argument If @p view has fewer than two columns, an edge index is out of range, or values has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> P(4, 2, {0, 0, 1, 0, 2, 0, 30, 0});
/// const auto g = dm::stats::neighbour_graph(P, 1);
/// std::println("{}", dm::stats::plot_neighbour_graph(P, g).subtitle_text()); // 3 edges (k = 1), 1 component(s); 1 long edge(s) (> 4× median)
/// @endcode
/// @par References
/// - J. B. Tenenbaum, V. de Silva and J. C. Langford (2000). Science 290, 2319–2323.
/// - M. Balasubramanian and E. L. Schwartz (2002). The Isomap algorithm and topological stability. Science 295, 7 (short-circuit edges).
/// @see neighbour_graph()
[[nodiscard]] graphics::RPlot plot_neighbour_graph(const linalg::DenseMatrix<double>& view, const NeighbourGraph& graph,
                                                   const NeighbourGraphPlotOptions& options = {});

/// @brief Result of procrustes_2d().
struct Procrustes2D {
  linalg::DenseMatrix<double> aligned; ///< The embedding rotated, reflected if better, scaled and shifted onto the reference (n × 2).
  double rotation_degrees{0};          ///< Rotation applied, counter-clockwise, after any reflection.
  bool reflected{false};               ///< Whether the second axis was flipped first.
  double scale{1};                     ///< Scale factor applied.
  double residual{0};                  ///< Procrustes statistic m² in [0, 1]: 0 for a perfect match, after centring both and scaling both to unit size.
  double size_ratio{1};                ///< Root-mean-square size of the centred reference over that of the centred embedding; scale ≤ size_ratio, with equality for a perfect match.
};

/// @brief Aligns the first two columns of an embedding to a reference by the best similarity
///        transform (rotation, optional reflection, uniform scale, shift), in closed form.
///
/// Embeddings from t-SNE, UMAP and other methods are defined only up to rotation and
/// reflection; aligning them makes side-by-side panels comparable.
/// @param embedding Points to move, n × (≥ 2).
/// @param reference Target points, n × (≥ 2), same order.
/// @return The aligned points and the transform.
/// @throws std::invalid_argument If the row counts differ, there are fewer than two rows or two columns.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> R(3, 2, {0, 0, 1, 0, 0, 1});
/// const dm::linalg::DenseMatrix<double> E(3, 2, {0, 0, 0, 2, -2, 0});  // R turned 90° and doubled
/// const auto p = dm::stats::procrustes_2d(E, R);
/// std::println("{:.0f} {} {:.2f} {:.3f}", p.rotation_degrees, p.reflected, p.scale, p.residual); // -90 false 0.50 0.000
/// @endcode
/// @par References
/// - J. C. Gower (1975). Generalized Procrustes analysis. Psychometrika 40, 33–51.
/// @see plot_embedding_grid()
[[nodiscard]] Procrustes2D procrustes_2d(const linalg::DenseMatrix<double>& embedding, const linalg::DenseMatrix<double>& reference);

/// @brief Options for plot_embedding_grid().
struct EmbeddingGridOptions {
  std::vector<std::string> groups;   ///< Categorical colouring for every panel (empty for none).
  std::vector<double> values;        ///< Continuous colouring (used when groups is empty).
  std::string value_label;           ///< Colour-bar title.
  std::size_t columns{3};            ///< Panels per row.
  bool align{true};                  ///< Procrustes-align every panel to the first.
  linalg::DenseMatrix<double> data;  ///< Original points; when non-empty, each subtitle reports trustworthiness T(k).
  std::size_t k{10};                 ///< Neighbourhood size for T(k).
};

/// @brief Draws several embeddings of the same points (e.g. across perplexities or neighbour
///        counts) in one grid, coloured alike and optionally aligned to the first.
///
/// Each panel is plot_embedding_annotated() titled by the embedding's name. Aligned panels are
/// rotated and reflected by procrustes_2d() but scaled by its size_ratio, so every panel keeps the
/// reference's overall size (the least-squares scale would shrink poorly matching panels). Its subtitle joins,
/// as available: "T(k) = V" (with data), "silhouette S" (with groups) and "m² = R" (Procrustes
/// residual against the first panel, when aligning; omitted for the first).
/// @param embeddings Embeddings in display order.
/// @param options Colouring, layout and annotations.
/// @return The grid.
/// @throws std::invalid_argument If @p embeddings is empty or the row counts differ, or as plot_embedding_annotated().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> A(4, 2, {0, 0, 1, 0, 5, 5, 6, 5}), B(4, 2, {0, 0, 0, 1, -5, 5, -5, 6});
/// const auto l = dm::stats::plot_embedding_grid({{"a", A}, {"b", B}}, {.groups = {"x", "x", "y", "y"}});
/// std::println("{}", l.panel(1).subtitle_text()); // silhouette 0.859; m² = 0
/// @endcode
/// @see procrustes_2d(), plot_embedding_annotated(), trustworthiness()
[[nodiscard]] graphics::RLayout plot_embedding_grid(const std::vector<NamedEmbedding>& embeddings, const EmbeddingGridOptions& options = {});

/// @brief Draws an optimisation trace: the loss against iteration, with a grey line at the
///        phase change, followed by one panel per stored snapshot.
///
/// The loss panel's subtitle reads "LOSS: a at step S0, b at step P, c at step N": the first value,
/// the last value recorded at or before phase_change (omitted without a phase change or when it is
/// the first or last record), and the last value. Snapshot panels are titled "after S steps" and coloured by
/// @p groups when given.
/// @param trace Recorded trace, with at least one loss value.
/// @param groups Optional group per point for the snapshot panels.
/// @param columns Panels per row.
/// @return The layout (loss panel first).
/// @throws std::invalid_argument If the trace has no loss values or misaligned vectors.
/// @par Example
/// @code
/// dm::stats::OptimizationTrace t;
/// t.iteration = {0, 10, 20}; t.loss = {4, 2, 1.5}; t.phase_change = 10;
/// std::println("{}", dm::stats::plot_optimization_trace(t).panel(0).subtitle_text()); // loss: 4 at step 0, 2 at step 10, 1.5 at step 20
/// @endcode
/// @par References
/// - L. van der Maaten and G. Hinton (2008). Visualizing data using t-SNE. JMLR 9, 2579–2605.
/// @see TSNE::optimization_trace(), plot_embedding_annotated()
[[nodiscard]] graphics::RLayout plot_optimization_trace(const OptimizationTrace& trace, const std::vector<std::string>& groups = {},
                                                        std::size_t columns = 2);

/// @brief Draws an eigenvalue spectrum: each eigenvalue's share of the positive total as bars,
///        with the cumulative share as a line.
///
/// Negative eigenvalues (from indefinite kernels or rounding) are clipped to zero and counted in
/// the subtitle: "first K explain P%; N of M eigenvalues positive".
/// @param eigenvalues Eigenvalues in decreasing order.
/// @param shown Number of leading eigenvalues drawn (clamped to the count).
/// @param explained Number K of leading eigenvalues named in the subtitle.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If @p eigenvalues is empty, has no positive value, or a value is not finite.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_eigen_spectrum({3, 1, 0, -1e-12}, 4, 1).subtitle_text()); // first 1 explain 75%; 2 of 4 eigenvalues positive
/// @endcode
/// @par References
/// - B. Schölkopf, A. Smola and K.-R. Müller (1998). Nonlinear component analysis as a kernel eigenvalue problem. Neural Computation 10, 1299–1319.
/// @see plot_projection_contours()
[[nodiscard]] graphics::RPlot plot_eigen_spectrum(const std::vector<double>& eigenvalues, std::size_t shown = 10, std::size_t explained = 2,
                                                  const std::string& title = "Eigenvalue spectrum");

/// @brief Batch projector for plot_projection_contours(): maps m × 2 input points to m × k component scores.
using BatchProjector = std::function<linalg::DenseMatrix<double>(const linalg::DenseMatrix<double>&)>;

/// @brief Draws, for each requested component, filled contours of its score over a grid
///        covering the input data, with the data on top: what a (kernel) principal component
///        measures in input space.
///
/// Each panel's subtitle reads "range a to b over the window". The window is the data's bounding
/// box padded by 10%.
/// @param project Batch projector (e.g. wrapping KernelPCA::transform()).
/// @param x First input coordinate of the data.
/// @param y Second input coordinate of the data.
/// @param components Component indices to draw.
/// @param groups Optional group per data point (class palette).
/// @param resolution Grid points per axis.
/// @return A 1 × components.size() layout, panels titled "component c" (1-based).
/// @throws std::invalid_argument If @p x and @p y differ in length or are empty, @p components is empty, the projector returns the wrong shape, or a component index is out of range.
/// @par Example
/// @code
/// const dm::stats::BatchProjector f = [](const dm::linalg::DenseMatrix<double>& p) {
///   dm::linalg::DenseMatrix<double> out(p.rows(), 1);
///   for (std::size_t i = 0; i < p.rows(); ++i) out(i, 0) = p(i, 0) + p(i, 1);
///   return out;
/// };
/// const auto l = dm::stats::plot_projection_contours(f, {0, 1}, {0, 1}, {0});
/// std::println("{}", l.panel(0).subtitle_text()); // range -0.2 to 2.2 over the window
/// @endcode
/// @par References
/// - B. Schölkopf, A. Smola and K.-R. Müller (1998). Neural Computation 10, 1299–1319 (Fig. 2).
/// @see plot_eigen_spectrum(), KernelPCA::transform()
[[nodiscard]] graphics::RLayout plot_projection_contours(const BatchProjector& project, const std::vector<double>& x, const std::vector<double>& y,
                                                         const std::vector<std::size_t>& components, const std::vector<std::string>& groups = {},
                                                         std::size_t resolution = 50);

/// @brief Draws Markov eigenvalue decay across diffusion times: λ_k^t against mode k, one line
///        per time t.
///
/// The subtitle counts, for each time, the modes still above @p delta times the first mode's
/// power ("δ = D: t = T keeps K"), the usual reading of a diffusion map's effective dimension.
/// @param eigenvalues Nontrivial eigenvalues in decreasing order, each in [0, 1].
/// @param times Diffusion times (nonnegative).
/// @param delta Relative threshold in (0, 1).
/// @return The plot.
/// @throws std::invalid_argument If @p eigenvalues or @p times is empty, an eigenvalue is outside [0, 1], a time is negative, or @p delta is outside (0, 1).
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_diffusion_decay({0.9, 0.8, 0.5}, {1, 10}, 0.2).subtitle_text()); // δ = 0.2: t = 1 keeps 3; t = 10 keeps 2
/// @endcode
/// @par References
/// - R. R. Coifman and S. Lafon (2006). Diffusion maps. Appl. Comput. Harmon. Anal. 21, 5–30.
/// @see plot_diffusion_coordinates(), DiffusionMaps
[[nodiscard]] graphics::RPlot plot_diffusion_decay(const std::vector<double>& eigenvalues, const std::vector<double>& times, double delta = 0.1);

/// @brief Draws diffusion coordinates λ_k^t ψ_k for the first two modes at several times, on
///        shared axes, so the faster decay of the second mode is visible as the map flattens.
///
/// Each panel is titled "t = T" with subtitle "axis 2 / axis 1 scale R", where R = (λ2/λ1)^t. All
/// panels share one square window, the largest extent over all times.
/// @param base_coordinates Coordinates at time 0 (ψ, e.g. DiffusionMaps with diffusion_time = 0), n × (≥ 2).
/// @param eigenvalues Eigenvalues of those modes, at least two.
/// @param times Diffusion times.
/// @param groups Optional group per point (class palette).
/// @param values Optional continuous colouring per point (used when groups is empty).
/// @param value_label Colour-bar title for values.
/// @return A 1 × times.size() layout.
/// @throws std::invalid_argument If there are fewer than two coordinates or eigenvalues, @p times is empty, a time is negative, or groups or values has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> psi(3, 2, {-1, 1, 0, -2, 1, 1});
/// const auto l = dm::stats::plot_diffusion_coordinates(psi, {0.9, 0.45}, {0, 2});
/// std::println("{}", l.panel(1).subtitle_text()); // axis 2 / axis 1 scale 0.25
/// @endcode
/// @see plot_diffusion_decay(), DiffusionMaps
[[nodiscard]] graphics::RLayout plot_diffusion_coordinates(const linalg::DenseMatrix<double>& base_coordinates, const std::vector<double>& eigenvalues,
                                                           const std::vector<double>& times, const std::vector<std::string>& groups = {},
                                                           const std::vector<double>& values = {}, const std::string& value_label = "");

} // namespace datamunge::stats
