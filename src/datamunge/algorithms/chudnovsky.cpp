/// @file chudnovsky.cpp
/// @brief C++ API over the C Chudnovsky series (datamunge/algorithms/chudnovsky.h).
#include <datamunge/algorithms/chudnovsky.h>
#include <datamunge/algorithms/chudnovsky.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
double chudnovsky_term_ratio(int index) {
  double out=0;base::check(datamunge_algorithms_chudnovsky_term_ratio(index,&out));return out;
}
double chudnovsky_digits_per_term() {return datamunge_algorithms_chudnovsky_digits_per_term();}
double chudnovsky_log10_truncation_bound(int terms) {
  double out=0;base::check(datamunge_algorithms_chudnovsky_log10_truncation_bound(terms,&out));return out;
}
double chudnovsky_pi(int terms) {
  double out=0;base::check(datamunge_algorithms_chudnovsky_pi(terms,&out));return out;
}
ChudnovskyTrace chudnovsky_pi_trace(int terms) {
  struct Owner {
    datamunge_algorithms_ChudnovskyTrace t{};
    ~Owner() {datamunge_algorithms_ChudnovskyTrace_free(&t);}
  } owner;
  base::check(datamunge_algorithms_chudnovsky_pi_trace(terms,&owner.t));
  const auto& t=owner.t;
  ChudnovskyTrace out;
  out.value=t.value;out.terms_requested=t.terms_requested;out.terms_evaluated=t.terms_evaluated;
  out.first_unchanged_index=t.first_unchanged_index;out.ratio_evaluations=t.ratio_evaluations;
  out.sum_additions=t.sum_additions;out.stop=static_cast<ChudnovskyStop>(t.stop);
  out.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& s=t.steps[i];
    out.steps.push_back({s.index,s.ratio_to_previous,s.term,s.sum_before,s.sum_after,s.estimate,s.sum_changed});
  }
  return out;
}
} // namespace datamunge::algorithms
