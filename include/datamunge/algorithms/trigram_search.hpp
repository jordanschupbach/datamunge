/// @file trigram_search.hpp
/// @brief Deterministic padded-byte trigram sets and stable Jaccard rankings.
#pragma once

// Trigram search: fuzzy string matching for when the exact spelling is unknown.
// A string is represented by the set of its 3-character substrings (trigrams);
// two strings are similar when their trigram sets overlap. The Jaccard overlap
// gives a similarity score robust to typos, insertions, and small edits.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <datamunge/algorithms/trigram_search.h>
#include <datamunge/base/bridge.hpp>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

/// @brief Build padded ASCII-case-folded distinct byte trigrams.
/// Two leading spaces and one trailing space; ASCII A-Z only are folded. O(n log n) comparisons, O(n) storage; calls independent.
/// @param s Arbitrary bytes, including embedded NUL; empty yields empty.
/// @return Owned trigram set.
/// @par Example
/// @code
/// auto grams=dm::algorithms::trigrams("A"); //two trigrams
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline std::set<std::string> trigrams(const std::string& s) {
  char*       grams = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_trigrams(base::text(s), &grams, &count));
  base::CBuffer<char>   owned(grams);
  std::set<std::string> out;
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_hint(out.end(), grams + 3 * i, 3);
  return out;
}

/// @brief Compute padded-byte trigram Jaccard similarity.
/// @param a First string.
/// @param b Second string.
/// @return Intersection/union, or1 for two empty sets.
/// @par Example
/// @code
/// double score=dm::algorithms::trigram_similarity("cat","cat"); //1
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline double trigram_similarity(const std::string& a, const std::string& b) {
  double out = 0;
  base::check(datamunge_algorithms_trigram_similarity(base::text(a), base::text(b), &out));
  return out;
}

/// @brief Rank candidates by descending trigram Jaccard similarity.
/// @param candidates Borrowed strings; empty accepted.
/// @param query Borrowed query string.
/// @return Owned score,index pairs; ties retain input order.
/// @par Example
/// @code
/// auto ranked=dm::algorithms::trigram_search({"cat","bat"},"cat");
/// @endcode
/// @par References
/// - Actual canonical producer; report derives the recurrence.
/// @see Related legacy convenience overloads in this header.
inline std::vector<std::pair<double, std::size_t>> trigram_search(
    const std::vector<std::string>& candidates,
    const std::string&              query) {
  std::vector<datamunge_text> views;
  views.reserve(candidates.size());
  for (const auto& c : candidates)
    views.push_back(base::text(c));
  std::vector<datamunge_algorithms_TrigramScore> c(candidates.size());
  base::check(
      datamunge_algorithms_trigram_search(views.data(), views.size(), base::text(query), c.data()));
  std::vector<std::pair<double, std::size_t>> scored;
  scored.reserve(c.size());
  for (const auto& e : c)
    scored.emplace_back(e.score, e.index);
  return scored;
}

} // namespace datamunge::algorithms
