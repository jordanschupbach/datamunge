#pragma once
/// @file acceptance_plots.hpp
/// @brief Acceptance-sampling curves: operating characteristic, average outgoing quality,
/// average total inspection and average sample number.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/acceptance_sampling.hpp>

#include <cstddef>
#include <limits>
#include <optional>

namespace datamunge::stats {

/// @brief Options for plot_acceptance_sampling().
struct AcceptancePlotOptions {
    std::size_t lot_size{1000};                                  ///< Lot size N for AOQ and ATI.
    double aql{std::numeric_limits<double>::quiet_NaN()};       ///< Producer's quality level (NaN: not marked).
    double producer_risk{0.05};                                  ///< α marked at the AQL.
    double rql{std::numeric_limits<double>::quiet_NaN()};       ///< Consumer's quality level (NaN: not marked).
    double consumer_risk{0.10};                                  ///< β marked at the RQL.
    double max_quality{std::numeric_limits<double>::quiet_NaN()}; ///< Right end of the quality axis (NaN: where P(accept) falls below 1%).
    SamplingModel model{SamplingModel::binomial};                ///< Binomial or Poisson.
};

/// @brief Acceptance-sampling performance curves for a single plan and, optionally, a double
/// plan with rectifying inspection: the OC curve with the producer's and consumer's risk points
/// (top left), AOQ with the AOQL marked (top right), ATI (bottom left) and the average sample
/// number (bottom right, flat at n for the single plan).
/// @param single Single sampling plan.
/// @param double_plan Optional double sampling plan drawn alongside.
/// @param options Lot size, risk points, axis range and model.
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument For the hypergeometric model, a lot smaller than a plan's total
///         sample, or invalid plans (as acceptance_probability() and double_plan_performance()).
/// @par Example
/// @code
/// const auto l = dm::stats::plot_acceptance_sampling({110, 3}, dm::stats::DoublePlan{60, 1, 4, 80, 4});
/// std::println("{}", l.panel(0).title_text()); // Operating characteristic
/// @endcode
/// @par References
/// - D. C. Montgomery (2019). *Introduction to Statistical Quality Control*, 8th ed. Wiley,
///   chapter 15.
/// - E. G. Schilling and D. V. Neubauer (2017). *Acceptance Sampling in Quality Control*, 3rd ed.
///   CRC Press.
/// @see acceptance_probability(), rectifying_performance(), double_plan_performance()
[[nodiscard]] graphics::RLayout plot_acceptance_sampling(const AttributePlan& single,
                                                         const std::optional<DoublePlan>& double_plan = std::nullopt,
                                                         const AcceptancePlotOptions& options = {});

} // namespace datamunge::stats
