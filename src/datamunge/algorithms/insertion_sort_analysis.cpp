/// @file insertion_sort_analysis.cpp
/// @brief C++ adapters for native insertion-sort profiles and step diagrams.
#include <datamunge/algorithms/insertion_sort_analysis.h>

#include <datamunge/algorithms/insertion_sort_analysis.hpp>
#include <optional>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {
struct Shuffle {
  std::uint32_t               seed;
  std::optional<std::mt19937> rng;
};

datamunge_status shuffle(void* user, int* values, std::size_t n) noexcept {
  return base::guard([&] {
    auto& stream = *static_cast<Shuffle*>(user);
    if (!stream.rng)
      stream.rng.emplace(stream.seed);
    std::shuffle(values, values + n, *stream.rng);
  });
}

InsertionSortWork take(const datamunge_algorithms_InsertionSortWork& native) {
  return {native.comparisons, native.shifts, native.placements};
}
} // namespace

std::vector<InsertionSortProfileRow> insertion_sort_example_profile(
    std::size_t   maximum,
    std::size_t   step,
    std::uint32_t seed,
    std::size_t   max_values) {
  Shuffle                                   stream{seed, {}};
  datamunge_algorithms_InsertionSortProfile native{};
  base::check(datamunge_algorithms_insertion_sort_example_profile(
      maximum, step, max_values, shuffle, &stream, &native));
  const base::Handle<
      datamunge_algorithms_InsertionSortProfile,
      datamunge_algorithms_InsertionSortProfile_free>
                                       owner(&native);
  std::vector<InsertionSortProfileRow> result;
  result.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& row = native.rows[i];
    result.push_back(
        {row.n,
         {row.shuffled, row.shuffled + row.n},
         take(row.random),
         take(row.sorted),
         take(row.reversed)});
  }
  return result;
}

graphics::Diagram insertion_sort_step_diagram(
    const InsertionSortTrace& trace,
    std::size_t               index,
    std::size_t               max_elements) {
  const bool                                 present = index < trace.steps.size();
  datamunge_algorithms_InsertionSortStep     metadata{};
  datamunge_algorithms_InsertionSortStepView states{};
  if (present) {
    const auto& step   = trace.steps[index];
    const auto& before = index == 0 ? trace.original : trace.steps[index - 1].values;
    metadata           = {
        step.index, step.key, step.key_identity, step.destination, step.comparisons, step.shifts};
    states = {
        before.data(),
        before.size(),
        step.values.data(),
        step.values.size(),
        step.identities.data(),
        step.identities.size()};
  }
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_insertion_sort_step_diagram(
      trace.original.data(),
      trace.original.size(),
      present ? &metadata : nullptr,
      index,
      states,
      max_elements,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
