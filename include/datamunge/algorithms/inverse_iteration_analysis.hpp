#pragma once
/// @file inverse_iteration_analysis.hpp
/// @brief Original rounded/exact eigenvalue fixtures and native actual-iterate graphics.
#include <algorithm>
#include <datamunge/algorithms/inverse_iteration.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
namespace datamunge::algorithms {
/// @brief Build the original rounded-basis matrix or its exact-basis control.
/// Computes Q*diag(2,5,9)*Q^T in original i/j/k order. Rounded Q uses the
/// original four-decimal entries and is not exactly orthogonal; eigenvalues
/// therefore differ from 2,5,9. The control divides integer Q entries by three,
/// so its eigenvalues agree to floating precision. Owned fixed 3x3 output,
/// constant work/storage, no shared state or retained references.
/// @param rounded True(default) preserves original four-decimal Q; false uses thirds.
/// @return Owned finite symmetric original or control matrix.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto a=dm::algorithms::inverse_iteration_fixture(false);
/// std::print("{:.6f}\n",dm::algorithms::inverse_iteration(a,5.05,12).value); // 5.000000
/// @endcode
/// @see inverse_iteration_trace()
std::vector<std::vector<double>> inverse_iteration_fixture(bool rounded = true);
/// @brief Draw one actual normalized-iterate transition using a native Diagram.
/// Shows the first two components and actual Rayleigh/residual diagnostics;
/// higher-dimensional vectors are identified by their complete dimension.
/// Validates visited sizes, chronology and shown finite fields, not complete
/// provenance of an edited trace. No solve/replay, mutation or retained references.
/// O(1) graphic primitives and label storage.
/// @param trace Borrowed producing trace.
/// @param step Destination solve index, default1, strictly between0 and steps.size().
/// @return Owned fitted native concept diagram.
/// @throws std::out_of_range On an absent transition.
/// @throws std::invalid_argument On inconsistent visited metadata or fewer than two components.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::inverse_iteration_trace({{2,0},{0,5}},2.1,{1});
/// std::print("{}\n",dm::algorithms::inverse_iteration_diagram(t).to_svg().empty()); // false
/// @endcode
/// @see inverse_iteration_trace()
graphics::Diagram inverse_iteration_diagram(
    const InverseIterationTrace& trace,
    std::size_t                  step = 1);
/// @brief Plot log10 of actual residuals with an explicit positive display floor.
/// Plots log10(max(residual,floor)); the vertical axis is explicitly transformed,
/// not a claimed logarithmic renderer setting. Complete point quota across all
/// supplied traces is checked before graphics; scalar diagnostic validation costs
/// O(total points). No solves/replay, input mutation or retained references.
/// Does not validate complete provenance of caller-edited histories. Output owns
/// O(total points) plot data; copied traces are not made internally.
/// @param traces Borrowed nonempty actual traces, each with at least one step.
/// @param labels Borrowed nonempty legend labels, one per trace.
/// @param floor Finite positive display floor in original matrix units, default1e-18.
/// @param max_points Complete retained point cap, default10000; zero disables.
/// @return Owned plot with transformed residual axis and legend, ready to save.
/// @throws std::invalid_argument On labels, empty trace, invalid residual/floor or chronology.
/// @throws std::length_error On point quota, count overflow or iteration beyond exact double integers.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::inverse_iteration_trace({{2,0},{0,5}},2.1,{4});
/// std::print("{}\n",dm::algorithms::inverse_iteration_residual_plot({t},{"actual"}).to_svg().empty()); // false
/// @endcode
/// @see inverse_iteration_trace()
graphics::RPlot inverse_iteration_residual_plot(
    const std::vector<InverseIterationTrace>& traces,
    const std::vector<std::string>&           labels,
    double                                    floor      = 1e-18,
    std::size_t                               max_points = 10000);
} // namespace datamunge::algorithms
