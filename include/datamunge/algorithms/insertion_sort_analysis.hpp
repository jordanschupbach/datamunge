#pragma once
/// @file insertion_sort_analysis.hpp
/// @brief Original insertion-sort workload profile and bounded actual-step diagrams.
#include <algorithm>
#include <cstdint>
#include <datamunge/algorithms/insertion_sort.hpp>
#include <datamunge/plot/diagram.hpp>
#include <format>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief One actual original-workload input and its three producing work records.
/// Random means one permutation from an evolving std::mt19937/std::shuffle
/// stream, not an empirical mean or a portable permutation specification.
/// @par Example
/// @code
/// const dm::algorithms::InsertionSortProfileRow r;std::print("{}\n",r.n); // 0
/// @endcode
/// @see insertion_sort_example_profile()
struct InsertionSortProfileRow {
  std::size_t       n{0};     ///< Actual input size.
  std::vector<int>  shuffled; ///< Owned actual shuffled [0,n) input.
  InsertionSortWork random;   ///< Actual work sorting that permutation.
  InsertionSortWork sorted;   ///< Actual work sorting [0,n).
  InsertionSortWork reversed; ///< Actual work sorting its reversal.
};
/// @brief Reproduce the original evolving seed-one shuffled/sorted/reversed workload.
/// Sizes step,2*step,...<=maximum; defaults reproduce all40 original draws.
/// Complete retained input count sum(step*i) and int-key bounds are admitted
/// before allocation/RNG work. std::shuffle's mapping is toolchain-specific.
/// Each row calls the shared sorting kernel three times, no copied instrumented
/// algorithm. O(sum n²) worst work/O(sum n) owned inputs plus O(maximum) scratch;
/// no mutation, shared state or retained references. Counters exclude generation.
/// @param maximum Largest permitted size, default200; zero yields no rows, at most INT_MAX.
/// @param step Positive size increment, default5.
/// @param seed MT19937 initial seed, default1.
/// @param max_values Complete retained shuffled-value cap, default million; zero disables.
/// @return Owned actual inputs and three selected producing counters per size.
/// @throws std::invalid_argument On step zero.
/// @throws std::length_error On int-key/count overflow or exceeded complete value cap.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto p=dm::algorithms::insertion_sort_example_profile(5);
/// std::print("{} {}\n",p.size(),p[0].sorted.comparisons); // 1 4
/// @endcode
/// @see insertion_sort_run()
std::vector<InsertionSortProfileRow> insertion_sort_example_profile(
    std::size_t   maximum    = 200,
    std::size_t   step       = 5,
    std::uint32_t seed       = 1,
    std::size_t   max_values = 1000000);
/// @brief Draw one actual insertion boundary without sorting or replaying prefixes.
/// Shows the preceding owned state, actual held key/destination/counts and actual
/// after state. Validates visited dimensions and complete original identity/value
/// bindings, not the mathematical origin of an arbitrarily edited history.
/// Complete display admission precedes validation scratch/layout; O(n) label and
/// validation storage. No mutation, retained references or shared state.
/// @param trace Borrowed original/result/actual insertion records.
/// @param step Zero-based actual insertion record, default0.
/// @param max_elements Complete displayed input cap, default16; zero disables.
/// @return Owned fitted native concept Diagram.
/// @throws std::out_of_range On absent step.
/// @throws std::invalid_argument On visited shape/key/identity errors.
/// @throws std::length_error On exceeded nonzero complete display cap.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::insertion_sort_trace({3,1,2});
/// std::print("{}\n",dm::algorithms::insertion_sort_step_diagram(t).to_svg().empty()); // false
/// @endcode
/// @see insertion_sort_trace()
graphics::Diagram insertion_sort_step_diagram(
    const InsertionSortTrace& trace,
    std::size_t               step         = 0,
    std::size_t               max_elements = 16);
} // namespace datamunge::algorithms
