#pragma once
/// @file compositional_plots.hpp
/// @brief Figures for compositional data: ternary diagrams with centre and prediction regions,
/// the clr covariance biplot and the balance dendrogram of a sequential binary partition.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws three-part compositions in a ternary diagram with, for each group, its
/// compositional centre, a confidence region for the centre and a prediction region.
///
/// Each group's rows are closed and mapped to isometric log-ratio (ilr) coordinates \f$z\f$,
/// where the logistic-normal model makes them bivariate normal. With \f$n\f$ rows, mean
/// \f$\bar z\f$ and covariance \f$S\f$, the region for the centre is
/// \f$(\bar z-\mu)^\top S^{-1}(\bar z-\mu)\le\frac{2(n-1)}{n(n-2)}F_{2,n-2}(q)\f$ (Hotelling), and
/// the prediction region for a new composition uses \f$\frac{2(n-1)(n+1)}{n(n-2)}F_{2,n-2}(q)\f$.
/// Both ellipses are mapped back to the simplex, where they become curved. The large markers
/// are the compositional centres (closed geometric means), the inverse ilr of \f$\bar z\f$.
/// Groups with fewer than four rows get a centre but no regions.
/// @param x Strictly positive compositions (n × 3); rows need not be closed.
/// @param parts Names of the parts at the bottom-left, bottom-right and top corners.
/// @param groups Optional group per row; empty treats all rows as one group.
/// @param level Coverage q of both regions.
/// @return A ternary plot with one colour per group.
/// @throws std::invalid_argument If x does not have three columns, has a nonpositive entry,
///         if groups has the wrong length, or if level is not in (0, 1).
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(5, 3, {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1});
/// std::println("{}", dm::stats::plot_ternary(x, {"a", "b", "c"}).title_text()); // Ternary diagram
/// @endcode
/// @par References
/// - J. Aitchison (1986). *The Statistical Analysis of Compositional Data*, chapters 6 and 7.
///   Chapman and Hall. doi:10.1007/978-94-009-4109-0
/// - V. Pawlowsky-Glahn, J. J. Egozcue and R. Tolosana-Delgado (2015). *Modeling and Analysis of
///   Compositional Data*, section 5.6. Wiley. doi:10.1002/9781119003144
/// @see ternary_frame(), compositional_center(), ilr()
[[nodiscard]] graphics::RPlot plot_ternary(const linalg::DenseMatrix<double>& x, const std::array<std::string, 3>& parts,
                                           const std::vector<std::string>& groups = {}, double level = 0.95);

/// @brief Draws the covariance biplot of centred log-ratio (clr) coordinates.
///
/// The clr coordinates are centred and decomposed as \f$C=V\Lambda V^\top\f$. Rows are drawn as
/// standardized scores \f$z_iv_k/\sqrt{\lambda_k}\f$, and each part as a ray to
/// \f$(v_{j1}\sqrt{\lambda_1},v_{j2}\sqrt{\lambda_2})\f$. A ray's length approximates the standard
/// deviation of that part's clr coordinate, and the distance between the tips of two rays (a
/// *link*) approximates the standard deviation of their log-ratio, \f$\log(x_j/x_k)\f$; with three
/// parts both are exact. Rays are stretched by one stated factor to fill the plot; both axes
/// use the same scale.
/// @param x Strictly positive compositions (n × D, D ≥ 3).
/// @param parts One name per part.
/// @param groups Optional group per row (colours the points); empty draws one colour.
/// @return The biplot.
/// @throws std::invalid_argument If D < 3, n < 3, a size does not match, an entry is not
///         positive, or the compositions do not vary.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(5, 3, {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1});
/// std::println("{}", dm::stats::plot_clr_biplot(x, {"a", "b", "c"}).title_text()); // clr biplot
/// @endcode
/// @par References
/// - J. Aitchison and M. Greenacre (2002). "Biplots of compositional data". *Journal of the Royal
///   Statistical Society C* 51(4), 375-392. doi:10.1111/1467-9876.00275
/// @see clr(), variation_matrix(), plot_biplot()
[[nodiscard]] graphics::RPlot plot_clr_biplot(const linalg::DenseMatrix<double>& x, const std::vector<std::string>& parts,
                                              const std::vector<std::string>& groups = {});

/// @brief Draws the balance dendrogram of a sequential binary partition.
///
/// The partition's balances form a binary tree whose leaves are the parts, with each balance's
/// denominator parts on the left and its numerator parts on the right. At each node, a thick
/// vertical bar rises from the node's horizontal line by the sample variance of that balance,
/// so the tree shows how the total variance (the sum of the balance variances) divides among
/// the balances. The horizontal line is the balance axis, with zero at its centre and the same
/// scale at every node; positive values lie towards the numerator. On it, a shaded bar spans
/// the balance's quartiles, a tick marks its median and dots mark each group's mean.
/// @param x Strictly positive compositions (n × D).
/// @param partition D × (D - 1) sign matrix, as for balance_basis(): column k marks the numerator
///        (+1) and denominator (-1) parts of balance k. It must be a sequential binary partition.
/// @param parts One name per part.
/// @param groups Optional group per row; empty draws one overall mean per node.
/// @return The dendrogram.
/// @throws std::invalid_argument If the sizes do not match, an entry of x is not positive, or the
///         partition is not a sequential binary partition.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(5, 3, {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1});
/// const dm::linalg::DenseMatrix<double> sbp(3, 2, {1, 0, -1, 1, -1, -1});
/// std::println("{}", dm::stats::plot_balance_dendrogram(x, sbp, {"a", "b", "c"}).title_text()); // Balance dendrogram
/// @endcode
/// @par References
/// - J. J. Egozcue and V. Pawlowsky-Glahn (2005). "Groups of parts and their balances in
///   compositional data analysis". *Mathematical Geology* 37(7), 795-828.
///   doi:10.1007/s11004-005-7381-9
/// - J. J. Egozcue and V. Pawlowsky-Glahn (2006). "Simplicial geometry for compositional data".
///   In *Compositional Data Analysis in the Geosciences*, Geological Society Special Publication
///   264, 145-159. doi:10.1144/GSL.SP.2006.264.01.11
/// @see balance_basis(), ilr()
[[nodiscard]] graphics::RPlot plot_balance_dendrogram(const linalg::DenseMatrix<double>& x,
                                                      const linalg::DenseMatrix<double>& partition,
                                                      const std::vector<std::string>& parts,
                                                      const std::vector<std::string>& groups = {});

} // namespace datamunge::stats
