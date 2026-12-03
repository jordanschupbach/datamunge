#pragma once
/// @file miser.hpp
/// @brief Checked recursive stratified integration with actual pilot and leaf samples.
#include <datamunge/algorithms/miser.h>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief Integral estimate and the native plug-in estimator variance.
/// Leaf variance uses (mean(f squared)-mean(f) squared)/n, clipped to zero;
/// it is not an unbiased sample-variance estimate or a confidence guarantee.
/// @par Example
/// @code
/// auto r=dm::algorithms::miser_integrate([](const auto&){return 2.;},{0},{1},20);
/// std::print("{} {}\n",r.value,r.variance); // 2 0
/// @endcode
/// @see miser_integrate()
struct MiserResult {
  double value{0};    ///< Estimated integral in function-times-volume units.
  double variance{0}; ///< Native estimated variance in squared integral units.
};
/// @brief One actual callback evaluation, labeled pilot versus retained leaf.
/// @par Example
/// @code
/// auto t=dm::algorithms::miser_trace([](const auto&){return 2.;},{0},{1},2);
/// std::print("{}\n",t.samples.size()); // 2
/// @endcode
/// @see MiserTrace
struct MiserSample {
  std::size_t node{0}; ///< Actual preorder recursion-node ID.
  bool pilot{false};   ///< True for an axis/allocation pilot discarded from the final estimator.
  std::vector<double> point;    ///< Owned actual coordinates passed to the callback.
  double              value{0}; ///< Actual returned finite callback value.
};
/// @brief Actual region, split/allocation and returned estimate for one recursion call.
/// Leaf nodes have pilot_calls=0 and split_dimension=0 placeholder. Child budgets
/// sum to calls minus pilot_calls; pilot observations are not reused in leaves.
/// @par Example
/// @code
/// auto t=dm::algorithms::miser_trace([](const auto&){return 1.;},{0},{1},128);
/// std::print("{}\n",t.nodes.front().pilot_calls); // 16
/// @endcode
/// @see MiserTrace
struct MiserNode {
  std::vector<double> lower;          ///< Owned actual lower region bounds.
  std::vector<double> upper;          ///< Owned actual upper region bounds.
  long                calls{0};       ///< Actual requested evaluations for this region, at least2.
  long                pilot_calls{0}; ///< Actual pilot evaluations, zero for leaf.
  std::size_t         split_dimension{0}; ///< Actual minimum-sum-stddev axis for a split.
  double              left_sd{0};         ///< Actual selected left-half pilot population SD.
  double              right_sd{0};        ///< Actual selected right-half pilot population SD.
  long                left_calls{0};  ///< Actual allocated left recursion budget, zero for leaf.
  long                right_calls{0}; ///< Actual allocated right recursion budget, zero for leaf.
  MiserResult         result;         ///< Actual returned region estimate/variance.
};
/// @brief Owned actual sample and recursive allocation history.
/// Capture units are original2d bounds, each node record plus its2d bounds,
/// and each sample record plus its d coordinates. Quota excludes scalar fields
/// within records and temporary pilot accumulators. All callbacks are observable;
/// a quota failure can occur after earlier evaluations and returns no partial trace.
/// @par Example
/// @code
/// auto t=dm::algorithms::miser_trace([](const auto&){return 1.;},{0},{1},2);
/// std::print("{}\n",t.evaluations); // 2
/// @endcode
/// @see miser_trace()
struct MiserTrace {
  std::vector<double>      lower;    ///< Owned original lower bounds.
  std::vector<double>      upper;    ///< Owned original upper bounds.
  long                     calls{0}; ///< Original complete sample budget.
  std::uint64_t            seed{0};  ///< Original xorshift seed, zero uses documented fallback.
  MiserResult              result;   ///< Actual final estimate.
  std::vector<MiserNode>   nodes;    ///< Actual preorder region records, completed on return.
  std::vector<MiserSample> samples;  ///< Actual callback order, pilots and leaves.
  std::size_t evaluations{0};        ///< Actual callback evaluations, exactly calls on success.
  std::size_t captured_entries{0};   ///< Actual admitted capture units.
};
/// @brief Private callback bridge to the C producer (datamunge/algorithms/miser.h).
namespace detail {
/// @brief Callable plus reusable coordinate vector handed to the C trampoline.
/// @tparam F Callable accepting const std::vector<double>& and returning double.
template<class F>
struct MiserCall {
  F&                  f;  ///< The integrand.
  std::vector<double> pt; ///< Coordinates passed to f.
};
/// @brief C trampoline: copies the point and runs the callable under base::guard().
/// @tparam F Callable type.
/// @param point Coordinates from the C producer.
/// @param dim Dimension.
/// @param user The MiserCall.
/// @param value Receives f(point).
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception held for base::check().
template<class F>
datamunge_status miser_trampoline(const double* point, std::size_t dim, void* user, double* value) {
  return base::guard([&] {
    auto& call = *static_cast<MiserCall<F>*>(user);
    call.pt.assign(point, point + dim);
    const std::vector<double>& cpt = call.pt;
    *value                         = call.f(cpt);
  });
}
} // namespace detail
/// @brief Integrate a callable over a finite box with an exact evaluation budget.
/// Uses the original xorshift stream,10percent pilots (minimum16), midpoint
/// axis minimizing the sum of pilot SDs, and proportional remaining allocation.
/// Calls below64 are plain leaves. The legacy32-sample allocation clamps are
/// preserved, including leaves smaller than32 when a split budget is64..79.
/// Pilots guide allocation but are discarded from the final estimate. At least
/// two calls are required, correcting legacy silent overspending below two.
/// Successful calls evaluate f exactly calls times. No error-rate or confidence
/// guarantee; quasi-random stream correlations and adaptation remain relevant.
/// Work O(d*calls) excluding callbacks; recursion and scratch O(d*log calls).
/// @tparam F Callable accepting const std::vector<double>& and returning double.
/// @param f Owned callable; callback exceptions propagate, side effects remain.
/// @param a Nonempty finite lower bounds, copied.
/// @param b Matching finite strictly higher bounds, copied.
/// @param calls Complete evaluation budget, at least2.
/// @param seed Xorshift seed, default1; zero uses a fixed nonzero fallback.
/// @return Integral and native clipped plug-in variance estimate.
/// @throws std::invalid_argument If box or budget is invalid, before any callback.
/// @throws std::domain_error If callback returns nonfinite data.
/// @throws std::overflow_error If geometry or statistics cannot be represented.
/// @par Example
/// @code
/// auto r=dm::algorithms::miser_integrate([](const auto&){return 2.;},{0},{1},20);
/// std::print("{}\n",r.value); // 2
/// @endcode
/// @par References
/// - W. H. Press and G. R. Farrar (1990), Recursive stratified sampling for multidimensional Monte Carlo integration, Computers in Physics4,190–195, doi:10.1063/1.4822899.
/// @see miser_trace()
template<class F>
MiserResult miser_integrate(
    F                   f,
    std::vector<double> a,
    std::vector<double> b,
    long                calls,
    std::uint64_t       seed = 1) {
  if (a.size() != b.size())
    throw std::invalid_argument("MISER: nonempty matching box and at least two calls required");
  detail::MiserCall<F>             call{f, {}};
  datamunge_algorithms_MiserResult r{};
  base::check(datamunge_algorithms_miser_integrate(
      &detail::miser_trampoline<F>, &call, a.data(), b.data(), a.size(), calls, seed, &r));
  return {r.value, r.variance};
}
/// @brief Capture actual callback points and region allocations of the same integrator.
/// Same stream, scheduling and result as miser_integrate(), without replay.
/// Actual quota admission precedes each stored evaluation/region. Earlier callback
/// side effects remain if a later quota or callback fails. History O(d*calls).
/// @tparam F Callable accepting a coordinate vector and returning double.
/// @param f Owned integrand, exceptions propagate.
/// @param a Owned original lower bounds.
/// @param b Owned original upper bounds.
/// @param calls Exact callback budget, at least2.
/// @param seed Xorshift seed, default1, zero uses fallback.
/// @param max_entries Capture cap, default1000000; zero disables.
/// @return Owned actual original bounds, samples, nodes and estimate.
/// @throws std::invalid_argument If box/budget is invalid, before callbacks.
/// @throws std::domain_error If callback returns nonfinite data.
/// @throws std::overflow_error If geometry/statistics are unrepresentable.
/// @throws std::length_error If capture admission exceeds quota.
/// @throws std::bad_alloc If allocation fails.
/// @par Example
/// @code
/// auto t=dm::algorithms::miser_trace([](const auto&){return 1.;},{0},{1},2);
/// std::print("{}\n",t.samples.size()); // 2
/// @endcode
/// @see MiserTrace, miser_integrate()
template<class F>
MiserTrace miser_trace(
    F                   f,
    std::vector<double> a,
    std::vector<double> b,
    long                calls,
    std::uint64_t       seed        = 1,
    std::size_t         max_entries = 1000000) {
  if (a.size() != b.size())
    throw std::invalid_argument("MISER: nonempty matching box and at least two calls required");
  detail::MiserCall<F>            call{f, {}};
  datamunge_algorithms_MiserTrace c{};
  base::check(datamunge_algorithms_miser_trace(
      &detail::miser_trampoline<F>, &call, a.data(), b.data(), a.size(), calls, seed, max_entries, &c));
  struct Owner {
    datamunge_algorithms_MiserTrace* p;
    ~Owner() { datamunge_algorithms_MiserTrace_free(p); }
  } owner{&c};
  const std::size_t d = c.dim;
  MiserTrace        t;
  t.lower            = std::move(a);
  t.upper            = std::move(b);
  t.calls            = calls;
  t.seed             = seed;
  t.result           = {c.result.value, c.result.variance};
  t.evaluations      = c.evaluations;
  t.captured_entries = c.captured_entries;
  t.nodes.reserve(c.node_count);
  for (std::size_t i = 0; i < c.node_count; ++i) {
    const auto& n  = c.nodes[i];
    const auto* bd = c.node_bounds + i * 2 * d;
    MiserNode   node;
    node.lower.assign(bd, bd + d);
    node.upper.assign(bd + d, bd + 2 * d);
    node.calls           = n.calls;
    node.pilot_calls     = n.pilot_calls;
    node.split_dimension = n.split_dimension;
    node.left_sd         = n.left_sd;
    node.right_sd        = n.right_sd;
    node.left_calls      = n.left_calls;
    node.right_calls     = n.right_calls;
    node.result          = {n.result.value, n.result.variance};
    t.nodes.push_back(std::move(node));
  }
  t.samples.reserve(c.sample_count);
  for (std::size_t i = 0; i < c.sample_count; ++i) {
    const auto& sm = c.samples[i];
    t.samples.push_back({sm.node, sm.pilot, std::vector<double>(c.points + i * d, c.points + (i + 1) * d), sm.value});
  }
  return t;
}
/// @brief One native replicated original Gaussian MISER-versus-plain comparison.
/// @par Example
/// @code
/// auto r=dm::algorithms::miser_gaussian_comparison({2000},2);
/// std::print("{}\n",r.front().calls); // 2000
/// @endcode
/// @see miser_gaussian_comparison()
struct MiserComparison {
  long   calls{0};      ///< Exact calls per independent method/run.
  int    replicates{0}; ///< Seeds1..replicates for MISER,1001..1000+replicates for plain.
  double miser_rms{0};  ///< Root mean squared error against exact finite-box integral.
  double plain_rms{0};  ///< Same metric for original MT19937-64 plain comparator.
};
/// @brief Evaluate the original centered narrow Gaussian over two coordinates.
/// @param point Exactly two finite coordinates.
/// @return exp(-200*((x-.5)^2+(y-.5)^2)).
/// @throws std::invalid_argument If shape or coordinates are invalid.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::miser_gaussian({.5,.5})); // 1
/// @endcode
/// @see miser_gaussian_integral()
double miser_gaussian(const std::vector<double>& point);
/// @brief Return the analytic finite-unit-square integral of the original Gaussian.
/// @return pi/200 times erf(sqrt(50)) squared; not the infinite-plane approximation alone.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::miser_gaussian_integral()>0); // true
/// @endcode
/// @see miser_gaussian()
double miser_gaussian_integral();
/// @brief Run the original budget/seed comparison in the native library.
/// Plain comparator preserves MT19937-64 seed1000+seed and uniform_real_distribution.
/// Finite-replicate RMS values are observations, not universal superiority/rates.
/// @param budgets Exact per-run calls, each at least2; empty allowed.
/// @param replicates Positive replicate count, default16, at most10000.
/// @return Owned original-order budget summaries.
/// @throws std::invalid_argument If budget or replicate count is invalid.
/// @throws std::length_error If replicate count exceeds10000.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::miser_gaussian_comparison({2000},2).size()); // 1
/// @endcode
/// @see MiserComparison
std::vector<MiserComparison> miser_gaussian_comparison(
    const std::vector<long>& budgets,
    int                      replicates = 16);
} // namespace datamunge::algorithms
