#pragma once
/// @file recommender_plots.hpp
/// @brief Recommender graphics for any factor model or ranker: users and items in a shared
///        latent-factor plane, and precision at k from per-user candidate rankings.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_latent_factors().
struct LatentFactorPlotOptions {
  std::size_t factor_x{0};               ///< Factor on the x axis (0-based).
  std::size_t factor_y{1};               ///< Factor on the y axis.
  std::vector<double> item_values;       ///< Optional value per item for colour (e.g. mean rating); empty for one colour.
  std::string item_value_label{"value"}; ///< Colour-bar label.
  std::vector<std::string> item_labels;  ///< Optional label per item (empty for none).
  std::string title{"Latent factors"};   ///< Plot title.
};

/// @brief Draws users (small grey points) and items (larger points, optionally coloured by a value)
///        on two latent factors. A user's predicted preference for an item is their dot product, so
///        items far out in a user's direction rank highest for that user.
///
/// Subtitle: "U users, I items, rank d; these factors hold P% of the item-factor sum of squares".
/// @param users Users × d factor matrix.
/// @param items Items × d factor matrix.
/// @param options Factors, colours and labels.
/// @return The plot.
/// @throws std::invalid_argument If the ranks differ, a factor is out of range, either matrix is empty, or an optional vector has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> u(1, 2, {1, 0}), v(2, 2, {1, 0, 0, 1});
/// std::println("{}", dm::stats::plot_latent_factors(u, v).subtitle_text()); // 1 users, 2 items, rank 2; these factors hold 100.0% of the item-factor sum of squares
/// @endcode
/// @par References
/// - Y. Koren, R. Bell and C. Volinsky (2009). Matrix factorization techniques for recommender systems. Computer 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
/// @see plot_precision_at_k()
[[nodiscard]] graphics::RPlot plot_latent_factors(const linalg::DenseMatrix<double>& users, const linalg::DenseMatrix<double>& items,
                                                  const LatentFactorPlotOptions& options = {});

/// @brief Precision at k for one ranker.
struct PrecisionAtK {
  std::string name;               ///< Ranker name.
  std::vector<double> precision;  ///< precision[k−1] for k = 1 … max_k.
  std::vector<std::size_t> users; ///< Users averaged at each k (those with at least k candidates).
};

/// @brief Mean precision at k over users: for each user, rank their candidates by score
///        (descending; ties keep candidate order) and count relevant ones among the top k.
///
/// Users with fewer than k candidates are left out at that k (and counted in `users`).
/// @param name Ranker name.
/// @param scores Per-user candidate scores.
/// @param relevant Per-user relevance flags aligned with scores (nonzero = relevant).
/// @param max_k Largest k.
/// @return Precision for k = 1 … max_k (NaN where no user has k candidates).
/// @throws std::invalid_argument If the outer or inner sizes disagree, max_k is zero, or a score is not finite.
/// @par Example
/// @code
/// const auto p = dm::stats::precision_at_k("r", {{0.9, 0.1, 0.5}}, {{1, 0, 0}}, 3);
/// std::println("{} {} {:.3f}", p.precision[0], p.precision[1], p.precision[2]); // 1 0.5 0.333
/// @endcode
/// @see plot_precision_at_k()
[[nodiscard]] PrecisionAtK precision_at_k(const std::string& name, const std::vector<std::vector<double>>& scores,
                                          const std::vector<std::vector<int>>& relevant, std::size_t max_k);

/// @brief Draws precision at k for several rankers with an optional chance baseline.
///
/// Subtitle: "at k = K: NAME P; …" for the largest k every curve defines, then "; chance B" when
/// a baseline is given.
/// @param curves Rankers (at least one, equal max_k).
/// @param baseline Chance precision (share of relevant candidates), or NaN to omit.
/// @return The plot.
/// @throws std::invalid_argument If curves is empty or the curves differ in length.
/// @par Example
/// @code
/// const dm::stats::PrecisionAtK a{"a", {1.0, 0.5}, {1, 1}};
/// std::println("{}", dm::stats::plot_precision_at_k({a}, 0.25).subtitle_text()); // at k = 2: a 0.5; chance 0.25
/// @endcode
/// @see precision_at_k()
[[nodiscard]] graphics::RPlot plot_precision_at_k(const std::vector<PrecisionAtK>& curves, double baseline = std::nan(""));

} // namespace datamunge::stats
