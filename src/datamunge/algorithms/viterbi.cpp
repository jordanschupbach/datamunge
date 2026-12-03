/// @file viterbi.cpp
/// @brief C++ API over the C Viterbi decoder (datamunge/algorithms/viterbi.h).
#include <datamunge/algorithms/viterbi.h>
#include <datamunge/algorithms/viterbi.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Run the C decoder on a borrowed row view and convert its owned tables.
ViterbiWork viterbi_work(const HiddenMarkovModel& hmm, const std::vector<std::size_t>& obs) {
  std::vector<const double*> transition, emission;
  std::vector<std::size_t>   transition_widths, emission_widths;
  transition.reserve(hmm.transition.size());
  transition_widths.reserve(hmm.transition.size());
  emission.reserve(hmm.emission.size());
  emission_widths.reserve(hmm.emission.size());
  for (const auto& r : hmm.transition) {
    transition.push_back(r.data());
    transition_widths.push_back(r.size());
  }
  for (const auto& r : hmm.emission) {
    emission.push_back(r.data());
    emission_widths.push_back(r.size());
  }
  const datamunge_algorithms_HiddenMarkovModel m{hmm.initial.data(),       hmm.initial.size(), transition.data(),
                                                 transition_widths.data(), transition.size(),  emission.data(),
                                                 emission_widths.data(),   emission.size()};
  datamunge_algorithms_ViterbiWork c{};
  base::check(datamunge_algorithms_viterbi_work(&m, obs.data(), obs.size(), &c));
  struct Owner {
    datamunge_algorithms_ViterbiWork* p;
    ~Owner() { datamunge_algorithms_ViterbiWork_free(p); }
  } owner{&c};
  ViterbiWork w;
  w.result.states.assign(c.states, c.states + c.state_count);
  w.result.log_probability = c.log_probability;
  w.result.possible        = c.possible;
  w.delta.reserve(c.rows);
  w.predecessor.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i) {
    w.delta.emplace_back(c.delta + i * c.cols, c.delta + (i + 1) * c.cols);
    w.predecessor.emplace_back(c.predecessor + i * c.cols, c.predecessor + (i + 1) * c.cols);
  }
  w.transition_terms = c.transition_terms;
  return w;
}
/// @brief Return the same actual producer result through the historical decoding interface.
ViterbiResult viterbi(const HiddenMarkovModel& hmm, const std::vector<std::size_t>& obs) {
  return viterbi_work(hmm, obs).result;
}
} // namespace datamunge::algorithms
