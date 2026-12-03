/// @file dice_coefficient.cpp
/// @brief C++ API over the C Dice kernels (datamunge/algorithms/dice_coefficient.h).
#include <datamunge/algorithms/dice_coefficient.h>
#include <datamunge/algorithms/dice_coefficient.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C overlap.
/// @param o The C overlap.
/// @return The C++ overlap.
DiceOverlap convert(const datamunge_algorithms_DiceOverlap& o) {
  return {o.left_bigrams,o.right_bigrams,o.shared,o.total,o.union_count,o.coefficient,o.jaccard};
}
} // namespace
DiceOverlap dice_overlap_counts(std::size_t left,std::size_t right,std::size_t shared,bool empty_equal) {
  datamunge_algorithms_DiceOverlap o{};
  base::check(datamunge_algorithms_dice_overlap_counts(left,right,shared,empty_equal,&o));
  return convert(o);
}
double dice_coefficient(const std::string& a,const std::string& b) {
  double out=0;
  base::check(datamunge_algorithms_dice_coefficient(base::text(a),base::text(b),&out));
  return out;
}
DiceTrace dice_coefficient_trace(const std::string& a,const std::string& b,std::size_t max_bigrams) {
  datamunge_algorithms_DiceTrace t{};
  base::check(datamunge_algorithms_dice_coefficient_trace(base::text(a),base::text(b),max_bigrams,&t));
  struct Owner {datamunge_algorithms_DiceTrace* p;~Owner(){datamunge_algorithms_DiceTrace_free(p);}} owner{&t};
  DiceTrace r;r.left=a;r.right=b;r.overlap=convert(t.overlap);
  r.counts.reserve(t.count_size);
  for(std::size_t i=0;i<t.count_size;++i) {const auto& c=t.counts[i];r.counts.push_back({c.key,c.left_count,c.right_count,c.shared_count});}
  r.events.reserve(t.event_count);
  for(std::size_t i=0;i<t.event_count;++i) {
    const auto& e=t.events[i];r.events.push_back({e.right_offset,e.key,e.remaining_before,e.remaining_after,e.matched});
  }
  r.work={t.work.left_updates,t.work.right_lookups,t.work.matches,t.work.misses};
  return r;
}
} // namespace datamunge::algorithms
