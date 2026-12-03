/// @file pearson_hashing.cpp
/// @brief C++ API over the C Pearson hashing (datamunge/algorithms/pearson_hashing.h).
#include <algorithm>
#include <datamunge/algorithms/pearson_hashing.h>
#include <datamunge/algorithms/pearson_hashing.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
const std::array<std::uint8_t, 256>& pearson_default_table() {
  /// @brief Copy of the C library's fixed permutation.
  static const std::array<std::uint8_t, 256> T = [] {
    std::array<std::uint8_t, 256> t{};
    const std::uint8_t* c = datamunge_algorithms_pearson_default_table();
    std::copy(c, c + 256, t.begin());
    return t;
  }();
  return T;
}
std::uint8_t pearson_hash(const std::string& d, const std::array<std::uint8_t, 256>& t) {
  std::uint8_t out = 0;
  base::check(datamunge_algorithms_pearson_hash(d.data(), d.size(), t.data(), &out));
  return out;
}
PearsonTrace
pearson_hash_trace(const std::string& d, const std::array<std::uint8_t, 256>& t, std::size_t cap) {
  datamunge_algorithms_PearsonTrace c{};
  base::check(datamunge_algorithms_pearson_hash_trace(d.data(), d.size(), t.data(), cap, &c));
  struct Owner {
    datamunge_algorithms_PearsonTrace* p;
    ~Owner() { datamunge_algorithms_PearsonTrace_free(p); }
  } owner{&c};
  PearsonTrace r;
  r.hash = c.hash;
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.index, s.byte, s.before, s.table_index, s.after});
  }
  return r;
}
std::uint64_t
pearson_hash_wide(const std::string& d, int w, const std::array<std::uint8_t, 256>& t) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_pearson_hash_wide(d.data(), d.size(), w, t.data(), &out));
  return out;
}
} // namespace datamunge::algorithms
