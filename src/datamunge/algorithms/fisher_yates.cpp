/// @file fisher_yates.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/fisher_yates.h).
#include <datamunge/algorithms/fisher_yates.h>
#include <datamunge/algorithms/fisher_yates.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
/// @brief Helpers for fisher_yates.cpp.
namespace {
/// @brief Copy of a C int array (empty for a null pointer).
/// @param p Borrowed values.
/// @param n Count.
/// @return Owned vector.
std::vector<int> ints(const int* p, std::size_t n) {
  return n ? std::vector<int>(p, p + n) : std::vector<int>{};
}
/// @brief Converts a C outcome.
/// @param c Borrowed C outcome.
/// @return Owned C++ outcome.
ShuffleOutcome convert(const datamunge_algorithms_ShuffleOutcome& c) {
  ShuffleOutcome out;
  out.values           = ints(c.values, c.size);
  out.stages           = c.stages;
  out.nontrivial_swaps = c.nontrivial_swaps;
  out.random_words     = c.random_words;
  return out;
}
/// @brief Runs a C census producer and converts (and releases) its census.
/// @param fn Producer taking the output census.
/// @return Owned C++ census.
template <class Fn>
ShuffleCensus census(Fn&& fn) {
  struct Owner {
    datamunge_algorithms_ShuffleCensus c{};
    ~Owner() { datamunge_algorithms_ShuffleCensus_free(&c); }
  } owner;
  base::check(fn(&owner.c));
  const auto&   c = owner.c;
  ShuffleCensus out;
  out.outcomes   = c.outcomes;
  out.work_units = c.work_units;
  out.by_position.reserve(c.n);
  for (std::size_t p = 0; p < c.n; ++p)
    out.by_position.emplace_back(c.by_position + p * c.n, c.by_position + (p + 1) * c.n);
  for (std::size_t k = 0; k < c.permutation_count; ++k)
    out.permutation_counts.emplace_hint(
        out.permutation_counts.end(), ints(c.permutations + k * c.n, c.n), c.permutation_counts[k]);
  return out;
}
} // namespace

std::vector<int> fisher_yates_shuffle(const std::vector<int>& items, std::uint64_t seed) {
  return fisher_yates_shuffle_work(items, seed).values;
}
ShuffleOutcome fisher_yates_shuffle_work(const std::vector<int>& items, std::uint64_t seed) {
  struct Owner {
    datamunge_algorithms_ShuffleOutcome c{};
    ~Owner() { datamunge_algorithms_ShuffleOutcome_free(&c); }
  } owner;
  base::check(
      datamunge_algorithms_fisher_yates_shuffle_work(items.data(), items.size(), seed, &owner.c));
  return convert(owner.c);
}
ShuffleTrace fisher_yates_shuffle_trace(
    const std::vector<int>& items,
    std::uint64_t           seed,
    std::size_t             max_entries) {
  struct Owner {
    datamunge_algorithms_ShuffleTrace c{};
    ~Owner() { datamunge_algorithms_ShuffleTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_fisher_yates_shuffle_trace(
      items.data(), items.size(), seed, max_entries, &owner.c));
  const auto&  c = owner.c;
  ShuffleTrace out;
  out.input   = ints(c.input, c.input_size);
  out.outcome = convert(c.outcome);
  out.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    out.steps.push_back({s.i, s.j, s.at_i, s.at_j, s.random_words});
  }
  return out;
}
std::vector<int> fisher_yates_from_choices(
    const std::vector<int>&         items,
    const std::vector<std::size_t>& choices) {
  std::vector<int> out(items.size());
  base::check(datamunge_algorithms_fisher_yates_from_choices(
      items.data(), items.size(), choices.data(), choices.size(), out.data()));
  return out;
}
ShuffleCensus fisher_yates_seed_census(
    std::size_t   n,
    std::uint64_t first_seed,
    std::uint64_t trials,
    std::size_t   max_work) {
  return census([&](datamunge_algorithms_ShuffleCensus* out) {
    return datamunge_algorithms_fisher_yates_seed_census(n, first_seed, trials, max_work, out);
  });
}
ShuffleCensus shuffle_choice_census(std::size_t n, ShuffleCensusRule rule, std::size_t max_work) {
  return census([&](datamunge_algorithms_ShuffleCensus* out) {
    return datamunge_algorithms_shuffle_choice_census(n, static_cast<int>(rule), max_work, out);
  });
}
} // namespace datamunge::algorithms
