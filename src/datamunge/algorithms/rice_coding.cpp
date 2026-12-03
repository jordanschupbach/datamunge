/// @file rice_coding.cpp
/// @brief C++ wrappers over the C Rice coding API (rice_coding.h).
#include <datamunge/algorithms/rice_coding.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical power-of-two integer coding implementation.
namespace datamunge::algorithms {
namespace {
GolombTrace take(datamunge_algorithms_GolombTrace& c) {
  base::Handle<datamunge_algorithms_GolombTrace, datamunge_algorithms_GolombTrace_free> owned(&c);
  GolombTrace t;
  golomb_detail_c::append(t, c);
  t.bits.assign(c.bits, c.bits + c.bit_count);
  return t;
}
} // namespace
GolombTrace rice_encode_trace(const std::vector<std::uint64_t>& values, int k, std::size_t cap) {
  datamunge_algorithms_GolombTrace c{};
  base::check(datamunge_algorithms_rice_encode_trace(values.data(), values.size(), k, cap, &c));
  return take(c);
}
GolombTrace rice_decode_trace(const std::vector<bool>& bits, int k, int count, std::size_t cap) {
  std::vector<unsigned char> raw(bits.begin(), bits.end());
  datamunge_algorithms_GolombTrace c{};
  base::check(datamunge_algorithms_rice_decode_trace(raw.data(), raw.size(), k, count, cap, &c));
  return take(c);
}
std::vector<RiceLengthRow>
rice_length_study(int max_k, std::size_t largest, double half_life, std::size_t max_bits) {
  datamunge_algorithms_RiceLengthRow* rows = nullptr;
  std::size_t                         n    = 0;
  base::check(datamunge_algorithms_rice_length_study(max_k, largest, half_life, max_bits, &rows, &n));
  base::CBuffer<datamunge_algorithms_RiceLengthRow> owned(rows);
  std::vector<RiceLengthRow> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({rows[i].k, rows[i].parameter, rows[i].mean_bits, rows[i].normalization, rows[i].emitted_bits});
  return out;
}
} // namespace datamunge::algorithms
