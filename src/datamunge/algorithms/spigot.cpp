/// @file spigot.cpp
/// @brief C++ API over the C e spigot (datamunge/algorithms/spigot.h).
#include <datamunge/algorithms/spigot.h>
#include <datamunge/algorithms/spigot.hpp>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
/// @brief Private invocation-local checked producing helpers.
namespace {
/// @brief Runs the C spigot and converts its result.
/// @param requested Fractional count.
/// @param o Policies.
/// @param capture Retain actual outer states.
/// @return Certified actual stream.
SpigotRun run(int requested, const SpigotOptions& o, bool capture) {
  const datamunge_algorithms_SpigotOptions c{o.max_digits, o.max_column_updates, o.max_history_values};
  datamunge_algorithms_SpigotRun t{};
  base::check(datamunge_algorithms_spigot_e_run(requested, &c, capture, &t));
  struct Owner {
    datamunge_algorithms_SpigotRun* p;
    ~Owner() { datamunge_algorithms_SpigotRun_free(p); }
  } owner{&t};
  SpigotRun r;
  r.digits.assign(t.digits, t.digits_size);
  r.columns        = t.columns;
  r.column_updates = t.column_updates;
  r.certified      = t.certified;
  for (std::size_t i = 0; i < 10; ++i)
    r.frequencies[i] = t.frequencies[i];
  r.history.reserve(t.history_count);
  const std::size_t width = t.columns + 1;
  for (std::size_t j = 0; j < t.history_count; ++j) {
    const int* row = t.history_remainders + j * width;
    r.history.push_back({t.history[j].index, t.history[j].digit, std::vector<int>(row, row + width)});
  }
  return r;
}
} // namespace
SpigotRun spigot_e_run(int n, const SpigotOptions& o) {
  return run(n, o, false);
}
SpigotRun spigot_e_trace(int n, const SpigotOptions& o) {
  return run(n, o, true);
}
std::string spigot_e(int n) {
  return spigot_e_run(n).digits;
}
} // namespace datamunge::algorithms
