/// @file kahan.cpp
/// @brief C++ API over the C Kahan kernels (datamunge/algorithms/kahan.h).
#include <datamunge/algorithms/kahan.h>
#include <datamunge/algorithms/kahan.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C record.
/// @param s The C record.
/// @return The C++ record.
KahanStep convert(const datamunge_algorithms_KahanStep& s) {
  KahanStep r;
  r.index             = s.index;
  r.value             = s.value;
  r.sum_before        = s.sum_before;
  r.correction_before = s.correction_before;
  r.adjusted          = s.adjusted;
  r.total             = s.total;
  r.correction_after  = s.correction_after;
  return r;
}
} // namespace
KahanStep KahanAccumulator::add(double value) {
  datamunge_algorithms_KahanAccumulator a{sum_, correction_, count_};
  datamunge_algorithms_KahanStep s{};
  base::check(datamunge_algorithms_KahanAccumulator_add(&a, value, &s));
  sum_        = a.sum;
  correction_ = a.correction;
  count_      = a.count;
  return convert(s);
}
void KahanAccumulator::add_repeated(double value, std::size_t n) {
  datamunge_algorithms_KahanAccumulator a{sum_, correction_, count_};
  base::check(datamunge_algorithms_KahanAccumulator_add_repeated(&a, value, n));
  sum_        = a.sum;
  correction_ = a.correction;
  count_      = a.count;
}
double kahan_sum(const std::vector<double>& xs) {
  return datamunge_algorithms_kahan_sum(xs.data(), xs.size());
}
KahanTrace kahan_trace(const std::vector<double>& xs, std::size_t cap) {
  datamunge_algorithms_KahanTrace t{};
  base::check(datamunge_algorithms_kahan_trace(xs.data(), xs.size(), cap, &t));
  struct Owner {
    datamunge_algorithms_KahanTrace* p;
    ~Owner() { datamunge_algorithms_KahanTrace_free(p); }
  } owner{&t};
  KahanTrace r;
  r.sum = t.sum;
  r.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i)
    r.steps.push_back(convert(t.steps[i]));
  return r;
}
} // namespace datamunge::algorithms
