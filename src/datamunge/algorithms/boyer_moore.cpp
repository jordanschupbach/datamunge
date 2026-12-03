/// @file boyer_moore.cpp
/// @brief C++ API over the C Boyer-Moore search (datamunge/algorithms/boyer_moore.h).
#include <datamunge/algorithms/boyer_moore.h>
#include <datamunge/algorithms/boyer_moore.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>

namespace datamunge::algorithms {
namespace {
/// @brief Copies C tables.
/// @param t The C tables.
/// @return The C++ tables.
BoyerMooreTables convert(const datamunge_algorithms_BoyerMooreTables& t) {
  BoyerMooreTables out;
  std::copy(std::begin(t.last),std::end(t.last),out.last.begin());
  out.good_suffix.assign(t.good_suffix,t.good_suffix+t.good_suffix_count);
  return out;
}
/// @brief Owns C tables for the duration of the conversion.
struct TablesOwner {
  datamunge_algorithms_BoyerMooreTables t{};
  ~TablesOwner() {datamunge_algorithms_BoyerMooreTables_free(&t);}
};
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_BoyerMooreTrace t{};
  ~TraceOwner() {datamunge_algorithms_BoyerMooreTrace_free(&t);}
};
} // namespace

BoyerMooreTables boyer_moore_tables(const std::string& pattern) {
  TablesOwner owner;
  base::check(datamunge_algorithms_boyer_moore_tables(base::text(pattern),&owner.t));
  return convert(owner.t);
}

std::vector<std::size_t> boyer_moore_search(const std::string& text,const std::string& pattern) {
  std::size_t* matches=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_boyer_moore_search(base::text(text),base::text(pattern),&matches,&count));
  base::CBuffer<std::size_t> owned(matches);
  return std::vector<std::size_t>(matches,matches+count);
}

BoyerMooreTrace boyer_moore_trace(const std::string& text,const std::string& pattern) {
  TraceOwner owner;
  base::check(datamunge_algorithms_boyer_moore_trace(base::text(text),base::text(pattern),&owner.t));
  const auto& t=owner.t;
  BoyerMooreTrace out;
  out.tables=convert(t.tables);
  out.matches.assign(t.matches,t.matches+t.match_count);
  out.alignments.reserve(t.alignment_count);
  for (std::size_t i=0;i<t.alignment_count;++i) {
    const auto& a=t.alignments[i];
    out.alignments.push_back({a.position,a.mismatch_index,a.matched_suffix_length,a.text_byte,a.bad_character_shift,
                              a.good_suffix_shift,a.shift,a.comparisons,a.matched});
  }
  out.text_size=t.text_size;out.pattern_size=t.pattern_size;out.comparisons=t.comparisons;
  return out;
}
} // namespace datamunge::algorithms
