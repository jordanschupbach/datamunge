#pragma once
/// @file contingency_plots.hpp
/// @brief Contingency-table figures: mosaic and association plots shaded by Pearson residuals,
/// and fourfold displays of stratified 2 × 2 tables.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Pearson residuals \f$(o_{ij}-e_{ij})/\sqrt{e_{ij}}\f$ of an r × c table under
/// independence, row-major, with \f$e_{ij}=n_{i+}n_{+j}/n\f$.
/// @param table Counts, row-major.
/// @param nrows Number of rows.
/// @param ncols Number of columns.
/// @return The residuals (0 for a cell with zero expected count).
/// @throws std::invalid_argument For a size mismatch, a negative count or an empty table.
/// @par Example
/// @code
/// const auto r = dm::stats::pearson_residuals({10, 0, 0, 10}, 2, 2);
/// std::println("{:.3f}", r[0]); // 2.236
/// @endcode
/// @par References
/// - A. Agresti (2013). *Categorical Data Analysis*, 3rd ed. Wiley, section 2.4.5.
/// @see plot_mosaic(), chi_squared_test_independence()
std::vector<double> pearson_residuals(const std::vector<double>& table, std::size_t nrows, std::size_t ncols);

/// @brief Mosaic plot: the table as tiles with area proportional to the cell counts, split first
/// by row (widths are the row proportions) and then by column within each row, shaded by
/// Pearson residual.
///
/// Shading follows Friendly (1994): blue above and red below the count expected under
/// independence, pale for \f$2\le|r|<4\f$, strong for \f$|r|\ge4\f$, and grey otherwise. The
/// subtitle gives Pearson's X² (without continuity correction). Column labels are placed beside
/// the tiles of the first row.
/// @param table Counts, row-major.
/// @param nrows Number of rows.
/// @param ncols Number of columns.
/// @param row_names Row category names (empty: "R1", …).
/// @param col_names Column category names (empty: "C1", …).
/// @param row_label Name of the row variable (the x-axis label).
/// @param col_label Name of the column variable (the y-axis label).
/// @return The plot.
/// @throws std::invalid_argument As pearson_residuals(), or for a name count that does not match.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_mosaic({10, 20, 30, 5}, 2, 2, {"a", "b"}, {"x", "y"});
/// std::println("{}", p.title_text()); // Mosaic plot
/// @endcode
/// @par References
/// - M. Friendly (1994). "Mosaic displays for multi-way contingency tables". *Journal of the
///   American Statistical Association* 89(425), 190-200. doi:10.1080/01621459.1994.10476460
/// - J. A. Hartigan and B. Kleiner (1981). "Mosaics for contingency tables". In *Computer
///   Science and Statistics: Proceedings of the 13th Symposium on the Interface*, 268-273.
/// @see plot_association(), pearson_residuals()
[[nodiscard]] graphics::RPlot plot_mosaic(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                                          const std::vector<std::string>& row_names = {},
                                          const std::vector<std::string>& col_names = {},
                                          const std::string& row_label = "", const std::string& col_label = "");

/// @brief Association plot: for each cell a bar of height equal to its Pearson residual and width
/// proportional to \f$\sqrt{e_{ij}}\f$, so that its area is proportional to \f$o_{ij}-e_{ij}\f$,
/// drawn on one baseline per row and shaded as plot_mosaic().
/// @param table Counts, row-major.
/// @param nrows Number of rows.
/// @param ncols Number of columns.
/// @param row_names Row category names (empty: "R1", …).
/// @param col_names Column category names (empty: "C1", …).
/// @param row_label Name of the row variable (the y-axis label).
/// @param col_label Name of the column variable (the x-axis label).
/// @return The plot.
/// @throws std::invalid_argument As plot_mosaic().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_association({10, 20, 30, 5}, 2, 2);
/// std::println("{}", p.title_text()); // Association plot
/// @endcode
/// @par References
/// - J. Cohen (1980). "Trend analysis the easy way". *Educational and Psychological Measurement*
///   40(3), 565-568. doi:10.1177/001316448004000301
/// - M. Friendly (1992). "Graphical methods for categorical data". *SAS User Group International
///   Conference Proceedings* 17, 1367-1373.
/// @see plot_mosaic()
[[nodiscard]] graphics::RPlot plot_association(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                                               const std::vector<std::string>& row_names = {},
                                               const std::vector<std::string>& col_names = {},
                                               const std::string& row_label = "", const std::string& col_label = "");

/// @brief Fourfold display of one or more 2 × 2 tables: each table as four quarter circles whose
/// areas are its cell proportions after standardizing both margins to equal halves, which keeps
/// the odds ratio, with rings for the confidence limits of the odds ratio.
///
/// After standardization the cells are \f$\sqrt\psi/\{2(1+\sqrt\psi)\}\f$ on the diagonal and
/// \f$1/\{2(1+\sqrt\psi)\}\f$ off it, so the diagonal quadrants are larger exactly when the odds
/// ratio ψ exceeds 1. Diagonal quadrants are blue and off-diagonal ones red; they are drawn
/// strongly when the Woolf interval excludes 1 and the rings for the two limits overlap
/// otherwise. A table with a zero cell gets 0.5 added to every cell. Raw counts are written in
/// the corners.
/// @param tables Each table as {n11, n12, n21, n22} (row-major).
/// @param strata Stratum names (empty: "Stratum 1", …).
/// @param row_names Names of the two rows.
/// @param col_names Names of the two columns.
/// @param confidence Coverage of the odds-ratio rings.
/// @param columns Panels per row of the layout.
/// @return A layout with one panel per table.
/// @throws std::invalid_argument For no tables, a negative count, an all-zero row or column,
///         two names that are not two, confidence outside (0, 1), or zero columns.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_fourfold({{20, 10, 10, 20}, {5, 5, 5, 5}}, {}, {"a", "b"}, {"x", "y"});
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - M. Friendly (1994). "A fourfold display for 2 by 2 by K tables". Technical Report 217,
///   Psychology Department, York University.
/// - S. E. Fienberg (1975). Discussion of P. J. Bickel, E. A. Hammel and J. W. O'Connell, "Sex
///   bias in graduate admissions: data from Berkeley". *Science* 187(4175), 398-404.
///   doi:10.1126/science.187.4175.398
/// @see plot_mosaic()
[[nodiscard]] graphics::RLayout plot_fourfold(const std::vector<std::array<double, 4>>& tables,
                                              const std::vector<std::string>& strata,
                                              const std::vector<std::string>& row_names,
                                              const std::vector<std::string>& col_names, double confidence = 0.95,
                                              std::size_t columns = 3);

} // namespace datamunge::stats
