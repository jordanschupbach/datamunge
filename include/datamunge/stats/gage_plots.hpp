#pragma once
/// @file gage_plots.hpp
/// @brief Gage R&R figure: components of variation, measurements by part and by operator, and
/// the operator-by-part interaction.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/gage_rr.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Gage R&R display, as in the standard six-pack of measurement-system software: the
/// components of variation as % contribution, % study variation and (with a tolerance)
/// % tolerance (top left); every measurement by part with the part means (top right); the
/// measurements by operator with operator means (bottom left); and the operator-by-part means,
/// one line per operator (bottom right).
///
/// Parallel lines in the interaction panel mean no operator-by-part interaction; a large spread of
/// the part means relative to the scatter within each part means a capable measurement system.
/// @param values Measurements ordered by part, then operator, then replicate (as gage_rr()).
/// @param parts Number of parts.
/// @param operators Number of operators.
/// @param replicates Replicates per part and operator.
/// @param options Options passed to gage_rr().
/// @param operator_names Operator names (empty: "Operator A", …).
/// @param units Measurement axis label (empty: "Measurement").
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument As gage_rr(), or for a name count that does not match.
/// @par Example
/// @code
/// std::vector<double> y;
/// for (int p = 0; p < 5; ++p)
///     for (int o = 0; o < 2; ++o)
///         for (int r = 0; r < 2; ++r) y.push_back(p + 0.1 * o + 0.05 * r);
/// std::println("{}", dm::stats::plot_gage_rr(y, 5, 2, 2).panel_count()); // 4
/// @endcode
/// @par References
/// - Automotive Industry Action Group (2010). *Measurement Systems Analysis Reference Manual*,
///   4th ed. AIAG, chapter III.
/// - R. K. Burdick, C. M. Borror and D. C. Montgomery (2003). "A review of methods for
///   measurement systems capability analysis". *Journal of Quality Technology* 35(4), 342-354.
///   doi:10.1080/00224065.2003.11980232
/// @see gage_rr()
[[nodiscard]] graphics::RLayout plot_gage_rr(const std::vector<double>& values, std::size_t parts, std::size_t operators,
                                             std::size_t replicates, const GageOptions& options = {},
                                             const std::vector<std::string>& operator_names = {},
                                             const std::string& units = "");

} // namespace datamunge::stats
