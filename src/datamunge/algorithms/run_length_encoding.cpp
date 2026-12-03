/// @file run_length_encoding.cpp
/// @brief C++ wrappers over the C raw-byte run scanners and append producer (run_length_encoding.h).
#include <datamunge/algorithms/run_length_encoding.h>
#include <datamunge/algorithms/run_length_encoding.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical raw-byte compression implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Convert and release a C result.
RLERun take(datamunge_algorithms_RLERun& c) {
  struct Free {
    datamunge_algorithms_RLERun* r;
    ~Free() { datamunge_algorithms_RLERun_free(r); }
  } guard{&c};
  RLERun out;
  out.text.assign(c.text, c.text_size);
  out.runs.reserve(c.runs_size);
  for (std::size_t i = 0; i < c.runs_size; ++i)
    out.runs.push_back({c.runs[i].symbol, c.runs[i].count});
  out.decoding      = c.decoding;
  out.comparisons   = c.comparisons;
  out.emitted_bytes = c.emitted_bytes;
  out.steps.reserve(c.steps_size);
  for (std::size_t i = 0; i < c.steps_size; ++i) {
    const auto& s = c.steps[i];
    out.steps.push_back({s.run_index, s.begin, s.end, s.symbol, s.comparisons});
  }
  return out;
}
/// @brief Encode through C.
RLERun encode(const std::string& text, const RLEOptions& o, bool capture) {
  datamunge_algorithms_RLERun c{};
  base::check(datamunge_algorithms_rle_encode_run(
      base::text(text), {o.max_bytes, o.max_runs, o.max_trace_entries}, capture ? 1 : 0, &c));
  return take(c);
}
/// @brief Decode through C.
RLERun decode(const std::vector<Run>& runs, const RLEOptions& o, bool capture) {
  std::vector<datamunge_algorithms_Run> in;
  in.reserve(runs.size());
  for (const auto& r : runs)
    in.push_back({r.symbol, r.count});
  datamunge_algorithms_RLERun c{};
  base::check(datamunge_algorithms_rle_decode_run(
      in.data(), in.size(), {o.max_bytes, o.max_runs, o.max_trace_entries}, capture ? 1 : 0, &c));
  return take(c);
}
} // namespace
RLERun rle_encode_run(const std::string& t, const RLEOptions& o) {
  return encode(t, o, false);
}
RLERun rle_encode_trace(const std::string& t, const RLEOptions& o) {
  return encode(t, o, true);
}
RLERun rle_decode_run(const std::vector<Run>& r, const RLEOptions& o) {
  return decode(r, o, false);
}
RLERun rle_decode_trace(const std::vector<Run>& r, const RLEOptions& o) {
  return decode(r, o, true);
}
std::vector<Run> rle_encode(const std::string& t) {
  return encode(t, {}, false).runs;
}
std::string rle_decode(const std::vector<Run>& r) {
  return decode(r, {}, false).text;
}
std::size_t rle_encoded_cells(const std::vector<Run>& r) {
  return r.size();
}
std::string rle_example_pattern(std::size_t size, bool alternating, std::size_t max_bytes) {
  if ((max_bytes && size > max_bytes) || size > std::string{}.max_size())
    base::check(datamunge_algorithms_rle_example_pattern(size, alternating ? 1 : 0, max_bytes, nullptr));
  std::string out(size, '\0');
  base::check(datamunge_algorithms_rle_example_pattern(size, alternating ? 1 : 0, max_bytes, out.data()));
  return out;
}
} // namespace datamunge::algorithms
