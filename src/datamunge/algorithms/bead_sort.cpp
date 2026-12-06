/// @file bead_sort.cpp
/// @brief C++ adapters for bead sorting and gravity simulation.

#include <datamunge/algorithms/bead_sort.h>
#include <datamunge/algorithms/sorting_hybrid.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

#include <memory>

namespace datamunge::algorithms {

std::vector<unsigned> conjugate_partition(const std::vector<unsigned>& parts) {
  unsigned* columns = nullptr;
  std::size_t width = 0;
  base::check(datamunge_algorithms_conjugate_partition(parts.data(), parts.size(), &columns, &width));
  const std::unique_ptr<unsigned, decltype(&datamunge_free)> owner(columns, datamunge_free);
  if (!width) return {};
  return {columns, columns + width};
}

std::vector<unsigned> bead_columns(const std::vector<unsigned>& a) { return conjugate_partition(a); }

void bead_sort(std::vector<unsigned>& a) {
  base::check(datamunge_algorithms_bead_sort(a.data(), a.size()));
}

BeadFall bead_sort_gravity(const std::vector<unsigned>& a) {
  datamunge_algorithms_BeadFall fall{};
  base::check(datamunge_algorithms_bead_sort_gravity(a.data(), a.size(), &fall));
  const base::Handle<datamunge_algorithms_BeadFall, datamunge_algorithms_BeadFall_free> owner(&fall);
  BeadFall out;
  out.before.resize(fall.rows);
  out.after.resize(fall.rows);
  if (fall.cols) {
    for (std::size_t r = 0; r < fall.rows; ++r) {
      const auto offset = r * fall.cols;
      out.before[r].assign(fall.before + offset, fall.before + offset + fall.cols);
      out.after[r].assign(fall.after + offset, fall.after + offset + fall.cols);
    }
  }
  out.ticks = fall.ticks;
  out.bead_moves = fall.bead_moves;
  if (fall.ticks) out.moves_per_tick.assign(fall.moves_per_tick, fall.moves_per_tick + fall.ticks);
  return out;
}

} // namespace datamunge::algorithms
