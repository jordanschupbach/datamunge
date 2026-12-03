/// @file shamir_secret_sharing.cpp
/// @brief C++ wrappers over the C prime-field Shamir kernels (shamir_secret_sharing.h).
#include <datamunge/algorithms/shamir_secret_sharing.h>
#include <datamunge/algorithms/shamir_secret_sharing.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
static_assert(sizeof(SecretShare) == sizeof(datamunge_algorithms_SecretShare));
/// @brief The C options.
datamunge_algorithms_ShamirOptions c_options(const ShamirOptions& o) {
  return {o.max_shares, o.max_coefficients, o.max_products, o.max_trace_entries};
}
/// @brief C view of shares.
std::vector<datamunge_algorithms_SecretShare> c_shares(const std::vector<SecretShare>& s) {
  std::vector<datamunge_algorithms_SecretShare> out;
  out.reserve(s.size());
  for (const auto& v : s)
    out.push_back({v.x, v.y});
  return out;
}
/// @brief Runs the C split and converts.
ShamirSplitRun split(
    std::uint64_t                     secret,
    unsigned                          n,
    const std::vector<std::uint64_t>& c,
    std::uint64_t                     p,
    const ShamirOptions&              o,
    bool                              capture) {
  const auto                          co = c_options(o);
  datamunge_algorithms_ShamirSplitRun r{};
  base::check(datamunge_algorithms_shamir_split_run(secret, n, c.data(), c.size(), p, &co, capture, &r));
  base::Handle<datamunge_algorithms_ShamirSplitRun, datamunge_algorithms_ShamirSplitRun_free> owned(&r);
  ShamirSplitRun out;
  out.shares.reserve(r.share_count);
  for (std::size_t i = 0; i < r.share_count; ++i)
    out.shares.push_back({r.shares[i].x, r.shares[i].y});
  out.modular_products = r.modular_products;
  if (r.coefficient_count)
    out.coefficients.assign(r.coefficients, r.coefficients + r.coefficient_count);
  out.steps.reserve(r.step_count);
  for (std::size_t i = 0; i < r.step_count; ++i) {
    const auto& e = r.steps[i];
    out.steps.push_back({e.share_index, e.degree, e.power, e.coefficient, e.before, e.term, e.after});
  }
  return out;
}
/// @brief Runs the C combine and converts.
ShamirCombineRun
combine(const std::vector<SecretShare>& s, std::uint64_t p, const ShamirOptions& o, bool capture) {
  const auto                            co = c_options(o);
  const auto                            cs = c_shares(s);
  datamunge_algorithms_ShamirCombineRun r{};
  base::check(datamunge_algorithms_shamir_combine_run(cs.data(), cs.size(), p, &co, capture, &r));
  base::Handle<datamunge_algorithms_ShamirCombineRun, datamunge_algorithms_ShamirCombineRun_free> owned(&r);
  ShamirCombineRun out;
  out.secret           = r.secret;
  out.modular_products = r.modular_products;
  out.inverse_products = r.inverse_products;
  out.terms.reserve(r.term_count);
  for (std::size_t i = 0; i < r.term_count; ++i) {
    const auto& t = r.terms[i];
    out.terms.push_back({t.index, t.numerator, t.denominator, t.inverse, t.basis, t.term, t.partial});
  }
  return out;
}
} // namespace
ShamirSplitRun shamir_split_run(
    std::uint64_t                     s,
    unsigned                          n,
    const std::vector<std::uint64_t>& c,
    std::uint64_t                     p,
    const ShamirOptions&              o) {
  return split(s, n, c, p, o, false);
}
ShamirSplitRun shamir_split_trace(
    std::uint64_t                     s,
    unsigned                          n,
    const std::vector<std::uint64_t>& c,
    std::uint64_t                     p,
    const ShamirOptions&              o) {
  return split(s, n, c, p, o, true);
}
ShamirCombineRun
shamir_combine_run(const std::vector<SecretShare>& s, std::uint64_t p, const ShamirOptions& o) {
  return combine(s, p, o, false);
}
ShamirCombineRun
shamir_combine_trace(const std::vector<SecretShare>& s, std::uint64_t p, const ShamirOptions& o) {
  return combine(s, p, o, true);
}
std::vector<SecretShare>
shamir_split(std::uint64_t s, unsigned n, const std::vector<std::uint64_t>& c, std::uint64_t p) {
  return shamir_split_run(s, n, c, p).shares;
}
std::uint64_t shamir_combine(const std::vector<SecretShare>& s, std::uint64_t p) {
  return shamir_combine_run(s, p).secret;
}
std::vector<std::uint64_t> shamir_quadratic_completion(
    const std::vector<SecretShare>& s,
    std::uint64_t                   candidate,
    std::uint64_t                   p) {
  const auto    cs = c_shares(s);
  std::uint64_t out[2]{};
  base::check(datamunge_algorithms_shamir_quadratic_completion(cs.data(), cs.size(), candidate, p, out));
  return {out[0], out[1]};
}
} // namespace datamunge::algorithms
