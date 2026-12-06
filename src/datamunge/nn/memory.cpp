/// @file memory.cpp
/// @brief Process-wide relaxed atomic accounting for tensor-buffer allocation lifetimes.

#include "datamunge/nn/memory.hpp"

#include <datamunge/nn/memory.h>

namespace datamunge::nn {

namespace detail {

void note_storage_alloc(std::int64_t nbytes) { datamunge_nn_note_storage_alloc(nbytes); }
void note_storage_free(std::int64_t nbytes) { datamunge_nn_note_storage_free(nbytes); }

}  // namespace detail

std::int64_t live_memory_bytes() { return datamunge_nn_live_memory_bytes(); }
std::int64_t peak_memory_bytes() { return datamunge_nn_peak_memory_bytes(); }
void reset_peak_memory() { datamunge_nn_reset_peak_memory(); }
std::int64_t total_allocated_bytes() { return datamunge_nn_total_allocated_bytes(); }
std::int64_t live_storage_count() { return datamunge_nn_live_storage_count(); }

PeakMemoryScope::PeakMemoryScope() {
  reset_peak_memory();
  baseline_ = live_memory_bytes();
}
std::int64_t PeakMemoryScope::peak_above_baseline() const { return peak_memory_bytes() - baseline_; }
std::int64_t PeakMemoryScope::live_above_baseline() const { return live_memory_bytes() - baseline_; }

}  // namespace datamunge::nn
