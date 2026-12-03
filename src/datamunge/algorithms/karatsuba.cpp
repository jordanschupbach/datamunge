/// @file karatsuba.cpp
/// @brief C++ API over the C Karatsuba kernel (datamunge/algorithms/karatsuba.h).
#include <datamunge/algorithms/karatsuba.h>
#include <datamunge/algorithms/karatsuba.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
std::string karatsuba_multiply(const std::string& a, const std::string& b) {
  char* out = nullptr;
  base::check(datamunge_algorithms_karatsuba_multiply(base::text(a), base::text(b), &out));
  return base::take_string(out);
}
KaratsubaTrace karatsuba_trace(const std::string& a, const std::string& b, KaratsubaOptions o) {
  datamunge_algorithms_KaratsubaTrace t{};
  base::check(datamunge_algorithms_karatsuba_trace(
      base::text(a), base::text(b), {o.max_input_digits, o.max_calls, o.max_depth}, &t));
  struct Owner {
    datamunge_algorithms_KaratsubaTrace* p;
    ~Owner() { datamunge_algorithms_KaratsubaTrace_free(p); }
  } owner{&t};
  KaratsubaTrace r;
  r.left    = a;
  r.right   = b;
  r.product = std::string(t.product, t.product_size);
  r.work    = {t.work.recursive_calls, t.work.schoolbook_leaves, t.work.digit_products, t.work.max_depth};
  r.calls.reserve(t.call_count);
  for (std::size_t i = 0; i < t.call_count; ++i) {
    const auto& c = t.calls[i];
    r.calls.push_back({c.parent, static_cast<KaratsubaRole>(c.role), c.depth, c.left_digits, c.right_digits, c.split,
                       c.leaf, c.product_digits});
  }
  return r;
}
} // namespace datamunge::algorithms
