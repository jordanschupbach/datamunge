/// @file move_to_front.cpp
/// @brief C++ wrappers over the C move-to-front kernel (datamunge/algorithms/move_to_front.h).
#include <datamunge/algorithms/move_to_front.h>
#include <datamunge/algorithms/move_to_front.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Encode with optional steps.
MTFAnalysis encode(const std::string& data, std::vector<MTFStep>* steps) {
  MTFAnalysis                               r;
  datamunge_algorithms_MTFWork              w{};
  std::vector<datamunge_algorithms_MTFStep> c(steps ? data.size() : 0);
  r.indices.resize(data.size());
  base::check(datamunge_algorithms_mtf_encode(data.data(), data.size(), r.indices.data(), &w, steps ? c.data() : nullptr));
  r.comparisons = w.comparisons;
  r.shifts      = w.shifts;
  if (steps) {
    steps->reserve(c.size());
    for (auto& s : c)
      steps->push_back({s.index, s.byte, s.rank, s.front_before, s.comparisons, s.shifts});
  }
  return r;
}
/// @brief Decode with optional steps.
MTFAnalysis decode(const std::vector<int>& indices, std::vector<MTFStep>* steps) {
  base::check(datamunge_algorithms_mtf_validate(indices.data(), indices.size()));
  MTFAnalysis                               r;
  datamunge_algorithms_MTFWork              w{};
  std::vector<datamunge_algorithms_MTFStep> c(steps ? indices.size() : 0);
  r.bytes.resize(indices.size());
  base::check(datamunge_algorithms_mtf_decode(indices.data(), indices.size(), r.bytes.data(), &w, steps ? c.data() : nullptr));
  r.comparisons = w.comparisons;
  r.shifts      = w.shifts;
  if (steps) {
    steps->reserve(c.size());
    for (auto& s : c)
      steps->push_back({s.index, s.byte, s.rank, s.front_before, s.comparisons, s.shifts});
  }
  return r;
}
} // namespace
std::vector<int> mtf_encode(const std::string& data) {
  return encode(data, nullptr).indices;
}
std::string mtf_decode(const std::vector<int>& indices) {
  return decode(indices, nullptr).bytes;
}
MTFAnalysis mtf_encode_analyze(const std::string& data) {
  return encode(data, nullptr);
}
MTFAnalysis mtf_decode_analyze(const std::vector<int>& indices) {
  return decode(indices, nullptr);
}
MTFTrace mtf_encode_trace(const std::string& data, std::size_t cap) {
  MTFTrace t;
  base::check(datamunge_algorithms_mtf_trace_quota(data.size(), cap, &t.captured_entries));
  t.input_bytes = data;
  t.result      = encode(data, &t.steps);
  return t;
}
MTFTrace mtf_decode_trace(const std::vector<int>& indices, std::size_t cap) {
  base::check(datamunge_algorithms_mtf_validate(indices.data(), indices.size()));
  MTFTrace t;
  t.decoding = true;
  base::check(datamunge_algorithms_mtf_trace_quota(indices.size(), cap, &t.captured_entries));
  t.input_indices = indices;
  t.result        = decode(indices, &t.steps);
  return t;
}
MTFIndexSummary mtf_index_summary(const std::vector<int>& indices) {
  datamunge_algorithms_MTFIndexSummary c;
  base::check(datamunge_algorithms_mtf_index_summary(indices.data(), indices.size(), &c));
  MTFIndexSummary s;
  for (std::size_t i = 0; i < 256; ++i)
    s.histogram[i] = c.histogram[i];
  s.count        = c.count;
  s.zeros        = c.zeros;
  s.one_to_three = c.one_to_three;
  s.four_or_more = c.four_or_more;
  s.mean         = c.mean;
  s.median       = c.median;
  s.entropy_bits = c.entropy_bits;
  return s;
}
std::string mtf_demo_text() {
  return datamunge_algorithms_mtf_demo_text();
}
} // namespace datamunge::algorithms
