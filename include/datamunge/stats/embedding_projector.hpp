#pragma once
/// @file embedding_projector.hpp
/// @brief An embedding projector for any learned vectors: a 2-D view (PCA, or coordinates from
///        t-SNE/UMAP) coloured by group, with point names and links from chosen points to their
///        nearest neighbours in the original space, and a check of how well the view keeps them.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Distance used to find neighbours in the embedding space.
enum class EmbeddingMetric {
  Cosine,     ///< 1 − cosine similarity (zero vectors are maximally far).
  Euclidean,  ///< Euclidean distance.
};

/// @brief The @p k nearest other points to point @p i, closest first (ties: lower index first).
/// @param points N points of equal dimension.
/// @param i Query index.
/// @param k Neighbours (at most N − 1).
/// @param metric Distance.
/// @return Neighbour indices.
/// @throws std::invalid_argument For a bad index, ragged or non-finite points, or k ≥ N.
/// @par Example
/// @code
/// std::println("{}", dm::stats::embedding_neighbours({{0, 0}, {1, 0}, {5, 0}}, 0, 1, dm::stats::EmbeddingMetric::Euclidean)[0]); // 1
/// @endcode
/// @see neighbour_agreement()
[[nodiscard]] std::vector<std::size_t> embedding_neighbours(const std::vector<std::vector<double>>& points, std::size_t i, std::size_t k,
                                                            EmbeddingMetric metric = EmbeddingMetric::Cosine);

/// @brief Share of all points' @p k nearest neighbours that carry the point's own group label.
/// @param points N points.
/// @param groups One label per point.
/// @param k Neighbours per point.
/// @param metric Distance.
/// @return Agreement in [0, 1].
/// @throws std::invalid_argument As embedding_neighbours(), or if groups has the wrong length.
/// @par Example
/// @code
/// std::println("{}", dm::stats::neighbour_agreement({{0}, {1}, {9}, {10}}, {"a", "a", "b", "b"}, 1, dm::stats::EmbeddingMetric::Euclidean)); // 1
/// @endcode
/// @see plot_embedding_projector()
[[nodiscard]] double neighbour_agreement(const std::vector<std::vector<double>>& points, const std::vector<std::string>& groups, std::size_t k,
                                         EmbeddingMetric metric = EmbeddingMetric::Cosine);

/// @brief First two principal-component scores of the points (centred, not scaled), with the
///        share of total variance they hold.
struct EmbeddingProjection {
  std::vector<double> x, y;  ///< Scores on components 1 and 2.
  double explained{};        ///< Share of variance on the two components, in [0, 1].
};

/// @brief Projects points onto their first two principal components (power iteration on the
///        covariance matrix with deflation; component signs fixed so the largest |loading| is positive).
/// @param points N ≥ 2 points of dimension ≥ 2.
/// @return Scores and explained share.
/// @throws std::invalid_argument For fewer than two points, dimension below two, ragged or non-finite points.
/// @par Example
/// @code
/// const auto p = dm::stats::pca_projection({{1, 0}, {-1, 0}, {0, 0.5}, {0, -0.5}});
/// std::println("{} {}", p.x[0], p.explained); // 1 1
/// @endcode
/// @see plot_embedding_projector()
[[nodiscard]] EmbeddingProjection pca_projection(const std::vector<std::vector<double>>& points);

/// @brief Options for plot_embedding_projector().
struct EmbeddingProjectorOptions {
  std::vector<std::string> groups;                 ///< Colour groups, one per point (empty: one colour).
  std::vector<std::string> names;                  ///< Point names drawn beside the points (empty: none).
  std::vector<std::size_t> queries;                ///< Points linked to their k nearest neighbours.
  std::size_t k{3};                                ///< Neighbours linked per query and used for the agreement check.
  EmbeddingMetric metric{EmbeddingMetric::Cosine}; ///< Neighbour distance in the original space.
  std::vector<double> x, y;                        ///< Precomputed 2-D coordinates (t-SNE, UMAP); empty: PCA.
  std::string method{"PCA"};                       ///< Name of the view used in the subtitle when x, y are given.
  std::string title{"Embedding projector"};        ///< Plot title.
};

/// @brief Draws the embedding projector: points in a 2-D view coloured by group, optional names,
///        and grey links from each query to its k nearest neighbours in the ORIGINAL space, so a
///        neighbour drawn far away shows what the view distorts.
///
/// Subtitle: "PCA (P% of variance)" or the given method, then, when groups are given,
/// "; k-NN same group: D-D a%, 2-D b%" comparing neighbour agreement before and after projection
/// (the 2-D check uses Euclidean distance in the view).
/// @param points N points (the embeddings).
/// @param options Groups, names, queries, view.
/// @return The plot.
/// @throws std::invalid_argument For inconsistent sizes, a bad query, or k ≥ N.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_embedding_projector({{1, 0, 0}, {0.9, 0.1, 0}, {0, 1, 0}, {0, 0.9, 0.1}},
///                                                    {.groups = {"a", "a", "b", "b"}, .k = 1});
/// std::println("{}", p.subtitle_text()); // PCA (100.0% of variance); 1-NN same group: 3-D 100.0%, 2-D 100.0%
/// @endcode
/// @par References
/// - D. Smilkov et al. (2016). Embedding Projector: interactive visualization and interpretation of embeddings. arXiv:1611.05469.
/// @see pca_projection(), neighbour_agreement(), TSNE, UMAP
[[nodiscard]] graphics::RPlot plot_embedding_projector(const std::vector<std::vector<double>>& points, const EmbeddingProjectorOptions& options = {});

} // namespace datamunge::stats
