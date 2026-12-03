/// @file kadane.cpp
/// @brief C++ API over the C Kadane kernel (datamunge/algorithms/kadane.h).
#include <datamunge/algorithms/kadane.h>
#include <datamunge/algorithms/kadane.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
MaxSubarray kadane(const std::vector<int>& a) {
  datamunge_algorithms_MaxSubarray r{};
  base::check(datamunge_algorithms_kadane(a.data(), a.size(), &r));
  return {r.sum, r.begin, r.end};
}
KadaneTrace kadane_trace(const std::vector<int>& a, std::size_t cap) {
  datamunge_algorithms_KadaneTrace t{};
  base::check(datamunge_algorithms_kadane_trace(a.data(), a.size(), cap, &t));
  struct Owner {
    datamunge_algorithms_KadaneTrace* p;
    ~Owner() { datamunge_algorithms_KadaneTrace_free(p); }
  } owner{&t};
  KadaneTrace r;
  r.result = {t.result.sum, t.result.begin, t.result.end};
  r.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    r.steps.push_back({s.index, s.value, static_cast<KadaneAction>(s.action), s.running_before, s.running_after,
                       s.running_begin, s.best_after, s.best_begin, s.best_end, s.best_changed});
  }
  return r;
}
} // namespace datamunge::algorithms
