#pragma once
/// @file patience_sort.hpp
/// @brief Leftmost-greater-or-equal pile dealing and deterministic min-heap extraction.
#include <datamunge/algorithms/patience_sort.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief Actual integer deal decision and post-deal pile tops.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::patience_sort_trace({2,1}).deals[1].pile); // 0
/// @endcode
struct PatienceDeal {
  int              value;       ///< Incoming value.
  std::size_t      pile;        ///< Leftmost pile with top >= value, or newly appended pile.
  std::size_t      comparisons; ///< Actual binary-search top comparisons.
  std::vector<int> tops;        ///< Actual tops immediately after placing value.
};
/// @brief Owned integer producer histories and sorted output.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::patience_sort_trace({2,1}).sorted); // [1, 2]
/// @endcode
struct PatienceTrace {
  std::vector<int>          sorted; ///< Nondecreasing output from actual heap extractions.
  std::vector<PatienceDeal> deals;  ///< Actual incoming-value decisions.
  std::vector<std::vector<int>>
      piles; ///< Complete piles after dealing, before extraction; bottom to top.
  std::vector<std::size_t>
      extracted_piles; ///< Actual min-heap pop pile ids; ties prefer smaller id.
};
/// @brief Internal shared generic patience-sort kernel.
namespace patience_detail {
/// @brief Generic C++ deal and heap merge for element types without a C kernel.
/// @tparam T Copyable ordered value supporting >= and pair ordering.
/// @param a Input/output values; changed only after a complete merge.
template<class T>
void generic_sort(std::vector<T>& a) {
  std::vector<std::vector<T>> piles;
  for (const T& x : a) {
    std::size_t lo = 0, hi = piles.size();
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (piles[mid].back() >= x)
        hi = mid;
      else
        lo = mid + 1;
    }
    if (lo == piles.size())
      piles.push_back({x});
    else
      piles[lo].push_back(x);
  }
  using Item = std::pair<T, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
  for (std::size_t i = 0; i < piles.size(); ++i)
    pq.emplace(piles[i].back(), i);
  std::vector<T> out;
  out.reserve(a.size());
  while (!pq.empty()) {
    const auto [val, i] = pq.top();
    pq.pop();
    out.push_back(val);
    piles[i].pop_back();
    if (!piles[i].empty())
      pq.emplace(piles[i].back(), i);
  }
  a.swap(out);
}
/// @brief Deal, optionally observe integer states, and heap-merge without replay.
/// int, std::int64_t, float and double run the C kernels (datamunge/algorithms/patience_sort.h);
/// other types use generic_sort().
/// @tparam T Copyable ordered value supporting >= and pair ordering.
/// @param a Input/output values; changed only after a complete merge.
/// @param trace Optional integer observer, valid only for T=int.
/// @param cap Retained scalar cap, zero disables policy.
template<class T>
void kernel(std::vector<T>& a, PatienceTrace* trace, std::size_t cap) {
  if constexpr (std::is_same_v<T, int>) {
    if (trace) {
      datamunge_algorithms_PatienceTrace t{};
      base::check(datamunge_algorithms_patience_sort_trace(a.data(), a.size(), cap, &t));
      struct Owner {
        datamunge_algorithms_PatienceTrace* p;
        ~Owner() { datamunge_algorithms_PatienceTrace_free(p); }
      } owner{&t};
      trace->deals.reserve(t.size);
      for (std::size_t k = 0; k < t.size; ++k) {
        const auto& d = t.deals[k];
        trace->deals.push_back({d.value, d.pile, d.comparisons,
                                std::vector<int>(t.tops + d.tops_offset, t.tops + d.tops_offset + d.tops_size)});
      }
      trace->piles.reserve(t.pile_count);
      for (std::size_t p = 0; p < t.pile_count; ++p)
        trace->piles.emplace_back(t.pile_values + t.pile_offsets[p], t.pile_values + t.pile_offsets[p + 1]);
      trace->extracted_piles.assign(t.extracted_piles, t.extracted_piles + t.size);
      trace->sorted.assign(t.sorted, t.sorted + t.size);
      a = trace->sorted;
    } else {
      base::check(datamunge_algorithms_patience_sort_i32(a.data(), a.size()));
    }
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    base::check(datamunge_algorithms_patience_sort_i64(a.data(), a.size()));
  } else if constexpr (std::is_same_v<T, double>) {
    base::check(datamunge_algorithms_patience_sort_f64(a.data(), a.size()));
  } else if constexpr (std::is_same_v<T, float>) {
    base::check(datamunge_algorithms_patience_sort_f32(a.data(), a.size()));
  } else {
    (void)trace;
    (void)cap;
    generic_sort(a);
  }
}
} // namespace patience_detail
/// @brief Sort in place by leftmost top >= value dealing and a min-heap merge.
/// Pile count equals strictly increasing LIS length for a total order, including
/// duplicates. Not stable. O(n log n) comparisons, O(n) working storage. Empty is
/// valid. No state or references survive; concurrent separate inputs are safe.
/// @tparam T Copyable total-order value supporting >= and pair ordering.
/// @param a Borrowed input/output vector, replaced only after complete merge.
/// @par Example
/// @code
/// std::vector<int>a{3,1,2};dm::algorithms::patience_sort(a);std::print("{}\n",a); // [1, 2, 3]
/// @endcode
/// @par References
/// - D. Aldous and P. Diaconis (1999), Longest Increasing Subsequences: From
///   Patience Sorting to the Baik-Deift-Johansson Theorem, doi:10.1090/S0273-0979-99-00796-X.
template<class T>
void patience_sort(std::vector<T>& a) {
  patience_detail::kernel(a, nullptr, 0);
}
/// @brief Retain actual integer deals, complete piles and heap-source ids.
/// Worst-case O(n^2) retained tops; no second deal/replay is used.
/// @param a Owned integer input, copied for lvalues.
/// @param max_entries Retained logical integers/records cap, default one million;
/// counts deals, their tops, piles and their values, extracted ids and sorted
/// values; zero disables policy. Excludes bytes, allocator overhead and peak RAM.
/// @return Owned producer histories and sorted output.
/// @throws std::length_error If history policy or representable storage is exceeded.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::patience_sort_trace({2,2,1}).piles.size()); // 1
/// @endcode
inline PatienceTrace patience_sort_trace(std::vector<int> a, std::size_t max_entries = 1000000) {
  PatienceTrace t;
  patience_detail::kernel(a, &t, max_entries);
  return t;
}
} // namespace datamunge::algorithms
