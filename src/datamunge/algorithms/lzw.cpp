/// @file lzw.cpp
/// @brief C++ wrapper over the C LZW producers (datamunge/algorithms/lzw.h).
#include <datamunge/algorithms/lzw.h>
#include <datamunge/algorithms/lzw.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C encoder analysis.
LZWEncodeAnalysis from_c(const datamunge_algorithms_LZWEncodeAnalysis& a) {
  LZWEncodeAnalysis out;
  out.codes.assign(a.codes, a.codes + a.code_count);
  out.work = {a.work.input_bytes, a.work.lookups,          a.work.candidate_bytes,
              a.work.insertions,  a.work.dictionary_bytes, a.work.emissions};
  return out;
}
/// @brief Converts a C decoder analysis.
LZWDecodeAnalysis from_c(const datamunge_algorithms_LZWDecodeAnalysis& a) {
  LZWDecodeAnalysis out;
  out.data.assign(a.data ? a.data : "", a.size);
  out.work = {a.work.codes, a.work.insertions, a.work.special_cases, a.work.dictionary_bytes,
              a.work.emitted_bytes};
  return out;
}
} // namespace
std::vector<int> lzw_encode(const std::string& data) {
  return lzw_encode_analyze(data).codes;
}
LZWEncodeAnalysis lzw_encode_analyze(const std::string& data) {
  struct Owner {
    datamunge_algorithms_LZWEncodeAnalysis a{};
    ~Owner() { datamunge_algorithms_LZWEncodeAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lzw_encode_analyze(data.data(), data.size(), &o.a));
  return from_c(o.a);
}
LZWEncodeTrace lzw_encode_trace(const std::string& data, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_LZWEncodeTrace t{};
    ~Owner() { datamunge_algorithms_LZWEncodeTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_lzw_encode_trace(data.data(), data.size(), max_entries, &o.t));
  LZWEncodeTrace t;
  t.input.assign(o.t.input, o.t.input_size);
  t.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    t.steps.push_back({s.input_index, s.byte, s.flush, std::string(s.prefix, s.prefix_size),
                       std::string(s.candidate, s.candidate_size), s.known, s.emitted_code,
                       s.learned_code});
  }
  t.analysis         = from_c(o.t.analysis);
  t.captured_entries = o.t.captured_entries;
  return t;
}
std::string lzw_decode(const std::vector<int>& codes) {
  return lzw_decode_analyze(codes, 0).data;
}
LZWDecodeAnalysis lzw_decode_analyze(const std::vector<int>& codes, std::size_t max_output_bytes) {
  struct Owner {
    datamunge_algorithms_LZWDecodeAnalysis a{};
    ~Owner() { datamunge_algorithms_LZWDecodeAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lzw_decode_analyze(codes.data(), codes.size(), max_output_bytes, &o.a));
  return from_c(o.a);
}
LZWDecodeTrace lzw_decode_trace(
    const std::vector<int>& codes,
    std::size_t             max_output_bytes,
    std::size_t             max_entries) {
  struct Owner {
    datamunge_algorithms_LZWDecodeTrace t{};
    ~Owner() { datamunge_algorithms_LZWDecodeTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_lzw_decode_trace(
      codes.data(), codes.size(), max_output_bytes, max_entries, &o.t));
  LZWDecodeTrace t;
  t.input.assign(o.t.input, o.t.input + o.t.input_count);
  t.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    t.steps.push_back({s.input_index, s.code, s.special, std::string(s.entry, s.entry_size),
                       s.learned_code, std::string(s.learned_entry, s.learned_entry_size),
                       s.output_begin, s.output_end});
  }
  t.analysis         = from_c(o.t.analysis);
  t.captured_entries = o.t.captured_entries;
  return t;
}
std::string lzw_classic_text() {
  return datamunge_algorithms_lzw_classic_text();
}
} // namespace datamunge::algorithms
