#pragma once
/// @file itp_analysis.hpp
/// @brief Native diagrams and matched-callback-axis graphics for actual ITP histories.
#include <algorithm>
#include <cmath>
#include <datamunge/algorithms/bisection.hpp>
#include <datamunge/algorithms/itp.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <format>
#include <limits>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Draw the three recorded ITP stages from one actual projection trial.
/// Displays owned scalar snapshots; no callback/solver replay, mutation or
/// retained references. Validates visited finite fields and bracket membership,
/// not complete provenance or all algebra in a caller-edited history. Constant
/// primitive count and label storage.
/// @param trace Borrowed actual ITP history.
/// @param step Zero-based candidate record, default0; must be a projection trial.
/// @return Owned fitted native concept Diagram.
/// @throws std::out_of_range On absent step.
/// @throws std::invalid_argument On a midpoint-only record or inconsistent shown metadata.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::itp_trace([](double x){return x*x*x-2;},0,2,{.125,0,100,0});
/// std::print("{}\n",dm::algorithms::itp_stage_diagram(t).to_svg().empty()); // false
/// @endcode
/// @see itp_trace()
graphics::Diagram itp_stage_diagram(const ItpTrace& trace, std::size_t step = 0);
/// @brief Compare actual ITP/bisection residuals or pre-evaluation bracket half-widths.
/// Horizontal coordinates count callbacks, starting at three after both initial
/// endpoints. Requires nonempty histories with exactly two endpoint calls plus
/// their candidate records. residual=false plots wide pre-evaluation half-width;
/// true plots abs(actual callback). Vertical coordinates are explicitly
/// log10(max(value,floor)), not a logarithmic renderer setting. Complete combined
/// point admission precedes graphics. Validates displayed scalar values, not
/// callback identity/equal protocols or full history provenance; callers must
/// choose matched functions/stopping controls. No replay, mutation or retained
/// references. O(total points) validation, owned plot data and storage.
/// @param itp Borrowed actual projection/final-midpoint history.
/// @param bisection Borrowed actual midpoint history.
/// @param residual False(default) for bracket half-width, true for callback residual.
/// @param floor Finite positive display floor, default1e-18 in selected vertical units.
/// @param max_points Complete combined plot count cap, default10000; zero disables.
/// @return Owned native plot with labels/legend, ready for title/limits/save_svg().
/// @throws std::invalid_argument On histories, callback counts or invalid displayed values/floor.
/// @throws std::length_error On point/count cap overflow.
/// @throws std::overflow_error On unrepresentable double display values.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto f=[](double x){return x*x-2;};
/// const auto a=dm::algorithms::itp_trace(f,1,2);
/// const auto b=dm::algorithms::bisection_trace(f,1,2);
/// std::print("{}\n",dm::algorithms::itp_bisection_plot(a,b).to_svg().empty()); // false
/// @endcode
/// @see itp_trace(), bisection_trace()
graphics::RPlot itp_bisection_plot(
    const ItpTrace&       itp,
    const BisectionTrace& bisection,
    bool                  residual   = false,
    double                floor      = 1e-18,
    std::size_t           max_points = 10000);
} // namespace datamunge::algorithms
