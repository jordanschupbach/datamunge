/// @file ntt_multiplication.cpp
/// @brief C++ wrappers over the C NTT multiplication API (ntt_multiplication.h).
#include <datamunge/algorithms/ntt_multiplication.h>
#include <datamunge/algorithms/ntt_multiplication.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using CRun = datamunge_algorithms_NTTMultiplicationRun;
std::vector<std::uint64_t> words(const std::uint64_t* p, std::size_t n) {
  return n ? std::vector<std::uint64_t>(p, p + n) : std::vector<std::uint64_t>();
}
NTTMultiplicationRun solve(const std::string& a, const std::string& b, const NTTMultiplicationOptions& o, bool capture) {
  const datamunge_algorithms_NTTMultiplicationOptions co{o.max_digits, o.max_transform_size, o.max_trace_entries};
  CRun c{};
  base::check(
      capture ? datamunge_algorithms_ntt_multiply_trace(a.data(), a.size(), b.data(), b.size(), &co, &c)
              : datamunge_algorithms_ntt_multiply_run(a.data(), a.size(), b.data(), b.size(), &co, &c));
  base::Handle<CRun, datamunge_algorithms_NTTMultiplicationRun_free> owned(&c);
  NTTMultiplicationRun r;
  r.product                = std::string(c.product, c.product_size);
  r.first                  = std::string(c.first, c.first_size);
  r.second                 = std::string(c.second, c.second_size);
  r.transform_size         = c.transform_size;
  r.bit_reversal_visits    = c.bit_reversal_visits;
  r.bit_reversal_swaps     = c.bit_reversal_swaps;
  r.butterflies            = c.butterflies;
  r.modular_products       = c.modular_products;
  r.root_products          = c.root_products;
  r.pointwise_products     = c.pointwise_products;
  r.inverse_scale_products = c.inverse_scale_products;
  r.carry_updates          = c.carry_updates;
  r.first_padded           = words(c.first_padded, c.first_padded_count);
  r.second_padded          = words(c.second_padded, c.second_padded_count);
  r.pointwise              = words(c.pointwise, c.pointwise_count);
  r.coefficients           = words(c.coefficients, c.coefficient_count);
  r.stages.reserve(c.stage_count);
  for (std::size_t i = 0; i < c.stage_count; ++i) {
    const auto& s = c.stages[i];
    r.stages.push_back(
        {static_cast<NTTTransform>(s.transform), static_cast<NTTPhase>(s.phase), s.length, s.root, s.butterflies,
         words(s.values, s.value_count)});
  }
  r.carries.reserve(c.carry_count);
  for (std::size_t i = 0; i < c.carry_count; ++i) {
    const auto& k = c.carries[i];
    r.carries.push_back({k.index, k.coefficient, k.before, k.digit, k.after});
  }
  return r;
}
} // namespace
NTTMultiplicationRun
ntt_multiply_run(const std::string& a, const std::string& b, const NTTMultiplicationOptions& o) {
  return solve(a, b, o, false);
}
NTTMultiplicationRun
ntt_multiply_trace(const std::string& a, const std::string& b, const NTTMultiplicationOptions& o) {
  return solve(a, b, o, true);
}
std::string ntt_mul(const std::string& a, const std::string& b) {
  char*       out  = nullptr;
  std::size_t size = 0;
  base::check(datamunge_algorithms_ntt_mul(a.data(), a.size(), b.data(), b.size(), &out, &size));
  base::CBuffer<char> owned(out);
  return std::string(out, size);
}
} // namespace datamunge::algorithms
