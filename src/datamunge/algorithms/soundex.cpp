/// @file soundex.cpp
/// @brief C++ wrappers over the C ASCII Soundex producer (soundex.h).
#include <datamunge/algorithms/soundex.h>
#include <datamunge/algorithms/soundex.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert the owned result.
SoundexRun run(const std::string& name, const SoundexOptions& o, bool capture) {
  datamunge_algorithms_SoundexRun c{};
  base::check(
      datamunge_algorithms_soundex_run(base::text(name), {o.max_bytes, o.max_history_values}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SoundexRun* r;
    ~Free() { datamunge_algorithms_SoundexRun_free(r); }
  } guard{&c};
  SoundexRun r;
  r.code.assign(c.code, name.empty() ? 0 : 4);
  r.scanned_bytes  = c.scanned_bytes;
  r.emitted_digits = c.emitted_digits;
  r.padding        = c.padding;
  r.history.reserve(c.history_size);
  for (std::size_t i = 0; i < c.history_size; ++i) {
    const auto& s = c.history[i];
    r.history.push_back({s.offset, s.original, s.uppercase, s.group, s.previous, s.action,
                         std::string(s.partial, s.partial_size)});
  }
  return r;
}
} // namespace
SoundexRun soundex_run(const std::string& name, const SoundexOptions& o) {
  return run(name, o, false);
}
SoundexRun soundex_trace(const std::string& name, const SoundexOptions& o) {
  return run(name, o, true);
}
std::string soundex(const std::string& name) {
  char code[5];
  datamunge_algorithms_soundex(base::text(name), code);
  return std::string(code, name.empty() ? 0 : 4);
}
std::vector<std::string> soundex_example_names() {
  std::size_t count = 0;
  const auto* names = datamunge_algorithms_soundex_example_names(&count);
  return {names, names + count};
}
std::map<std::string, std::vector<std::string>> soundex_groups(
    const std::vector<std::string>& names) {
  if (names.size() > 1000000)
    throw std::length_error("soundex: rows");
  std::map<std::string, std::vector<std::string>> groups;
  for (const auto& name : names)
    groups[soundex(name)].push_back(name);
  return groups;
}
} // namespace datamunge::algorithms
