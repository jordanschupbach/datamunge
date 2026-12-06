/// @file number_theory_extra.cpp
/// @brief C++ wrappers over the C bounded Fermat kernel (number_theory_extra.h).
#include "int128_bridge.hpp"

#include <datamunge/algorithms/number_theory_extra.h>
#include <datamunge/algorithms/number_theory_extra.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts a C outcome.
FermatOutcome convert(const datamunge_algorithms_FermatOutcome& c) {
  FermatOutcome o;
  o.n               = c.n;
  o.returned_factor = c.returned_factor;
  o.cofactor        = c.cofactor;
  o.start_a         = c.start_a;
  o.last_a          = c.last_a;
  o.last_b          = c.last_b;
  o.proper_split    = c.proper_split;
  o.stop            = static_cast<FermatStop>(c.stop);
  o.trials          = c.trials;
  o.increments      = c.increments;
  return o;
}
} // namespace

std::uint64_t fermat_factor(std::uint64_t n) {
  return fermat_factor_work(n).returned_factor;
}
FermatOutcome fermat_factor_work(std::uint64_t n, std::size_t max_trials) {
  datamunge_algorithms_FermatOutcome c{};
  base::check(datamunge_algorithms_fermat_factor_work(n, max_trials, &c));
  return convert(c);
}
FermatTrace fermat_factor_trace(std::uint64_t n, std::size_t max_trials, std::size_t max_entries) {
  datamunge_algorithms_FermatTrace c{};
  base::check(datamunge_algorithms_fermat_factor_trace(n, max_trials, max_entries, &c));
  base::Handle<datamunge_algorithms_FermatTrace, datamunge_algorithms_FermatTrace_free> owned(&c);
  FermatTrace t;
  t.outcome = convert(c.outcome);
  t.rows.reserve(c.row_count);
  for (std::size_t i = 0; i < c.row_count; ++i)
    t.rows.push_back({c.rows[i].a, wide_bridge::to_unsigned(c.rows[i].difference), c.rows[i].b, c.rows[i].square});
  t.captured_entries = c.captured_entries;
  return t;
}
std::string_view fermat_stop_name(FermatStop stop) noexcept {
  return datamunge_algorithms_fermat_stop_name(static_cast<datamunge_algorithms_FermatStop>(stop));
}

} // namespace datamunge::algorithms
