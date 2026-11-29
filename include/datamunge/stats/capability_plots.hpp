#pragma once
/// @file capability_plots.hpp
/// @brief Process-capability figure: histogram against the specification limits with the within
/// and overall normal densities, and the capability indices with their confidence intervals.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/process_capability.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Process-capability display: a histogram of the data with the specification limits
/// (red), the target (grey), and the normal densities with the within (short-term, dashed) and
/// overall (long-term, solid) standard deviations (left); and Cp, Cpk, Pp, Ppk and Cpm with their
/// confidence intervals against the conventional 1.33 benchmark (right).
///
/// Indices that need a missing limit are omitted. The left subtitle gives the observed and the
/// expected (overall, normal-theory) parts per million outside the limits; a large gap between
/// them is a sign of non-normal tails.
/// @param subgroups Rational subgroups in time order (one subgroup per value for individuals).
/// @param options Limits, target, within-sigma estimator and confidence (process_capability()).
/// @param x_label Measurement axis label (empty: "Measurement").
/// @param benchmark Reference line on the index panel.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As process_capability(), or when neither limit is given.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> g{{9.9, 10.1, 10.0}, {10.2, 9.8, 10.0}, {10.1, 9.9, 10.05}};
/// const auto l = dm::stats::plot_process_capability(g, {.lsl = 9.4, .usl = 10.6});
/// std::println("{}", l.panel(1).title_text()); // Capability indices
/// @endcode
/// @par References
/// - D. C. Montgomery (2019). *Introduction to Statistical Quality Control*, 8th ed. Wiley,
///   chapter 8.
/// - S. Kotz and N. L. Johnson (2002). "Process capability indices — a review, 1992-2000".
///   *Journal of Quality Technology* 34(1), 2-19. doi:10.1080/00224065.2002.11980119
/// @see process_capability()
[[nodiscard]] graphics::RLayout plot_process_capability(const std::vector<std::vector<double>>& subgroups,
                                                        const CapabilityOptions& options,
                                                        const std::string& x_label = "", double benchmark = 1.33);

} // namespace datamunge::stats
