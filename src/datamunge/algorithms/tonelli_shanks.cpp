/// @file tonelli_shanks.cpp
/// @brief C++ wrappers over the C Tonelli-Shanks kernel (tonelli_shanks.h).
#include <datamunge/algorithms/tonelli_shanks.h>
#include <datamunge/algorithms/tonelli_shanks.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C kernel and converts its output.
TonelliRun execute(std::uint64_t n, std::uint64_t p, const TonelliOptions& o, bool capture) {
  const datamunge_algorithms_TonelliOptions co{o.max_nonresidue_tests, o.max_products, o.max_history_values};
  datamunge_algorithms_TonelliRun           c{};
  base::check(datamunge_algorithms_tonelli_shanks_run(n, p, &co, capture, &c));
  base::Handle<datamunge_algorithms_TonelliRun, datamunge_algorithms_TonelliRun_free> owned(&c);
  TonelliRun r;
  r.result           = {c.result.exists, c.result.root};
  r.reduced          = c.reduced;
  r.odd_part         = c.odd_part;
  r.twos             = c.twos;
  r.euler            = c.euler;
  r.nonresidue       = c.nonresidue;
  r.nonresidue_tests = c.nonresidue_tests;
  r.products         = c.products;
  r.refinements      = c.refinements;
  r.candidates.reserve(c.candidate_count);
  for (std::size_t i = 0; i < c.candidate_count; ++i)
    r.candidates.push_back({c.candidates[i].candidate, c.candidates[i].euler});
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    TonelliStep step;
    step.M_before = s.M_before;
    step.i        = s.i;
    step.squares.assign(c.squares + s.square_begin, c.squares + s.square_begin + s.square_count);
    step.b          = s.b;
    step.c_after    = s.c_after;
    step.t_after    = s.t_after;
    step.root_after = s.root_after;
    r.steps.push_back(std::move(step));
  }
  return r;
}
} // namespace
TonelliRun tonelli_shanks_run(std::uint64_t n, std::uint64_t p, const TonelliOptions& options) {
  return execute(n, p, options, false);
}
TonelliRun tonelli_shanks_trace(std::uint64_t n, std::uint64_t p, const TonelliOptions& options) {
  return execute(n, p, options, true);
}
ModSqrt tonelli_shanks(std::uint64_t n, std::uint64_t p) {
  return tonelli_shanks_run(n, p).result;
}
} // namespace datamunge::algorithms
