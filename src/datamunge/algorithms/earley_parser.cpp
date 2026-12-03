/// @file earley_parser.cpp
/// @brief C++ API over the C Earley recognizer (datamunge/algorithms/earley_parser.h); item text
///        formatting stays C++ (std::format debug quoting).
#include <datamunge/algorithms/earley_parser.h>
#include <datamunge/algorithms/earley_parser.hpp>
#include <datamunge/base/bridge.hpp>
#include <format>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C work counts.
EarleyWork work_of(const datamunge_algorithms_EarleyWork& w) {
 return {w.items_processed,w.prediction_batches,w.predicted_productions,w.scan_checks,w.scan_matches,w.completed_spans,
  w.completion_joins,w.nullable_joins,w.insert_attempts,w.duplicate_items,w.unique_items};
}
/// @brief Converts a C location.
EarleyLocation location_of(const datamunge_algorithms_EarleyLocation& l) {return {l.column,l.index};}
/// @brief Borrowed C views of the tokens.
std::vector<datamunge_text> token_views(const std::vector<std::string>& tokens) {
 std::vector<datamunge_text> v;v.reserve(tokens.size());for(const auto& t:tokens)v.push_back(base::text(t));return v;
}
} // namespace
std::size_t earley_trace_base_entries(const ContextFreeGrammar& grammar,std::size_t n) {
 const cfg_detail::Views v(grammar.productions);std::size_t out=0;
 base::check(datamunge_algorithms_earley_trace_base_entries(v.productions.data(),v.productions.size(),n,&out));return out;
}
EarleyResult earley_recognize_work(const ContextFreeGrammar& grammar,const std::vector<std::string>& tokens) {
 const cfg_detail::Views v(grammar.productions);const auto t=token_views(tokens);
 datamunge_algorithms_EarleyResult r{};
 base::check(datamunge_algorithms_earley_recognize_work(v.productions.data(),v.productions.size(),base::text(grammar.start),t.data(),t.size(),&r));
 struct Guard{datamunge_algorithms_EarleyResult* p;~Guard(){datamunge_algorithms_EarleyResult_free(p);}}guard{&r};
 EarleyResult result;result.accepted=r.accepted;result.chart_sizes.assign(r.chart_sizes,r.chart_sizes+r.column_count);result.work=work_of(r.work);
 return result;
}
EarleyTrace earley_trace(const ContextFreeGrammar& grammar,const std::vector<std::string>& tokens,std::size_t max_entries) {
 const cfg_detail::Views v(grammar.productions);const auto tv=token_views(tokens);
 datamunge_algorithms_EarleyTrace c{};
 base::check(datamunge_algorithms_earley_trace(v.productions.data(),v.productions.size(),base::text(grammar.start),tv.data(),tv.size(),max_entries,&c));
 struct Guard{datamunge_algorithms_EarleyTrace* p;~Guard(){datamunge_algorithms_EarleyTrace_free(p);}}guard{&c};
 EarleyTrace t;t.grammar=grammar;t.tokens=tokens;t.chart.resize(c.column_count);t.reasons.resize(c.column_count);
 for(std::size_t k=0;k<c.column_count;++k){
  auto& items=t.chart[k];auto& reasons=t.reasons[k];
  items.reserve(c.offsets[k+1]-c.offsets[k]);reasons.reserve(c.offsets[k+1]-c.offsets[k]);
  for(std::size_t i=c.offsets[k];i<c.offsets[k+1];++i){
   items.push_back({c.items[i].prod,c.items[i].dot,c.items[i].origin});
   const auto& r=c.reasons[i];reasons.push_back({static_cast<EarleyAction>(r.action),location_of(r.first),location_of(r.second)});
  }
 }
 t.accepted=c.accepted;t.work=work_of(c.work);t.captured_entries=c.captured_entries;return t;
}
std::string earley_item_text(const EarleyTrace& t,EarleyLocation where) {
 if(where.column>=t.chart.size()||where.column>t.tokens.size()||where.index>=t.chart[where.column].size())throw std::invalid_argument("Earley item location outside chart");
 const auto item=t.chart[where.column][where.index];
 if(item.prod<0||static_cast<std::size_t>(item.prod)>=t.grammar.productions.size()||item.dot<0||item.origin<0||static_cast<std::size_t>(item.origin)>where.column)throw std::invalid_argument("Earley item coordinates invalid");
 const auto& rule=t.grammar.productions[item.prod];if(static_cast<std::size_t>(item.dot)>rule.rhs.size())throw std::invalid_argument("Earley dot outside production");
 auto text=std::format("p{} {:?} ->",item.prod,rule.lhs);
 for(std::size_t i=0;i<=rule.rhs.size();++i){if(i==static_cast<std::size_t>(item.dot))text+=" .";if(i<rule.rhs.size())text+=std::format(" {:?}",rule.rhs[i]);}
 text+=std::format(" ({})",item.origin);return text;
}
} // namespace datamunge::algorithms
