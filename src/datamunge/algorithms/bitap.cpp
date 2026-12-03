/// @file bitap.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/bitap.h).
#include <datamunge/algorithms/bitap.h>
#include <datamunge/algorithms/bitap.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
long bitap_search(const std::string& text,const std::string& pattern) {
  long out=-1;
  base::check(datamunge_algorithms_bitap_search(text.data(),text.size(),pattern.data(),pattern.size(),&out));
  return out;
}

long bitap_fuzzy_search(const std::string& text,const std::string& pattern,int max_errors) {
  long out=-1;
  base::check(datamunge_algorithms_bitap_fuzzy_search(text.data(),text.size(),pattern.data(),pattern.size(),
                                                      max_errors,&out));
  return out;
}

std::vector<BitapMatch> bitap_matches(const std::string& text,const std::string& pattern,int max_substitutions) {
  datamunge_algorithms_BitapMatch* matches=nullptr;
  std::size_t count=0;
  base::check(datamunge_algorithms_bitap_matches(text.data(),text.size(),pattern.data(),pattern.size(),
                                                 max_substitutions,&matches,&count));
  base::CBuffer<datamunge_algorithms_BitapMatch> owned(matches);
  std::vector<BitapMatch> result;
  result.reserve(count);
  for (std::size_t k=0;k<count;++k) result.push_back({matches[k].begin,matches[k].end,matches[k].substitutions});
  return result;
}

BitapTrace bitap_trace(const std::string& text,const std::string& pattern,int max_substitutions) {
  struct Owner {
    datamunge_algorithms_BitapTrace c{};
    ~Owner() { datamunge_algorithms_BitapTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_bitap_trace(text.data(),text.size(),pattern.data(),pattern.size(),
                                               max_substitutions,&owner.c));
  const auto& c=owner.c;
  BitapTrace result;
  result.matches.reserve(c.match_count);
  for (std::size_t k=0;k<c.match_count;++k)
    result.matches.push_back({c.matches[k].begin,c.matches[k].end,c.matches[k].substitutions});
  const std::size_t width=static_cast<std::size_t>(c.effective_budget)+1;
  result.steps.reserve(c.step_count);
  for (std::size_t k=0;k<c.step_count;++k)
    result.steps.push_back({c.steps[k].position,c.steps[k].byte,
                            std::vector<std::uint64_t>(c.states+k*width,c.states+(k+1)*width)});
  result.bytes_scanned=c.bytes_scanned;
  result.word_updates=c.word_updates;
  result.effective_budget=c.effective_budget;
  return result;
}
} // namespace datamunge::algorithms
