/// @file cyk_parser.cpp
/// @brief C++ API over the C CYK parser (datamunge/algorithms/cyk_parser.h).
#include <datamunge/algorithms/cyk_parser.h>
#include <datamunge/algorithms/cyk_parser.hpp>
#include <datamunge/base/bridge.hpp>
#include <memory>

namespace datamunge::algorithms {
namespace {
/// @brief C view of a C++ grammar with owned flattened productions.
struct GrammarView {
  std::vector<datamunge_algorithms_CykTerminalRule> unary; ///< Flattened terminal productions.
  std::unique_ptr<int[][3]> binary; ///< Copied binary productions.
  datamunge_algorithms_CNFGrammar c{}; ///< The view.
  /// @brief Flattens @p g.
  /// @param g The grammar.
  explicit GrammarView(const CNFGrammar& g) : binary(std::make_unique<int[][3]>(g.binary.size()?g.binary.size():1)) {
    for(const auto& row:g.unary) for(int id:row.second) unary.push_back({row.first,id});
    for(std::size_t i=0;i<g.binary.size();++i) for(int j=0;j<3;++j) binary[i][j]=g.binary[i][j];
    c={g.start,unary.data(),unary.size(),binary.get(),g.binary.size()};
  }
};
/// @brief Converts a C shape.
/// @param s The C shape.
/// @return The C++ shape.
CykShape convert(const datamunge_algorithms_CykShape& s) {
  CykShape r;
  r.input_size=s.input_size;r.nonterminal_count=s.nonterminal_count;r.binary_rule_count=s.binary_rule_count;
  r.cells=s.cells;r.splits=s.splits;r.state_slots=s.state_slots;r.max_rule_tests=s.max_rule_tests;
  return r;
}
} // namespace

namespace cyk_detail {
bool recognize(const CNFGrammar& g,const std::string& s) {
  GrammarView v(g);bool out=false;
  base::check(datamunge_algorithms_cyk_recognize(&v.c,s.data(),s.size(),&out));
  return out;
}
} // namespace cyk_detail

CykShape cyk_shape(std::size_t n,std::size_t m,std::size_t r) {
  datamunge_algorithms_CykShape s{};
  base::check(datamunge_algorithms_cyk_shape(n,m,r,&s));
  return convert(s);
}
CykAnalysis cyk_analyze(const CNFGrammar& g,const std::string& s,std::size_t max_states,std::size_t max_tests) {
  GrammarView v(g);datamunge_algorithms_CykAnalysis a{};
  base::check(datamunge_algorithms_cyk_analyze(&v.c,s.data(),s.size(),max_states,max_tests,&a));
  struct Owner {datamunge_algorithms_CykAnalysis* p;~Owner(){datamunge_algorithms_CykAnalysis_free(p);}} owner{&a};
  CykAnalysis r;
  r.input.assign(a.input?a.input:"",a.input_size);r.start_symbol=a.start_symbol;r.accepted=a.accepted;
  r.nonterminals.assign(a.nonterminals,a.nonterminals+a.nonterminal_count);r.shape=convert(a.shape);
  r.work={a.work.terminal_lookups,a.work.terminal_rule_tests,a.work.split_points,a.work.skipped_empty_splits,
          a.work.binary_rule_tests,a.work.matching_rules,a.work.new_states};
  r.cells.resize(a.cell_count);
  for(std::size_t c=0;c<a.cell_count;++c) {
    const auto& cell=a.cells[c];auto& out=r.cells[c];out.begin=cell.begin;out.length=cell.length;
    out.entries.reserve(cell.entry_count);
    for(std::size_t i=0;i<cell.entry_count;++i) {
      const auto& e=cell.entries[i];
      CykEntry x;x.nonterminal=e.nonterminal;x.left_length=e.left_length;x.left=e.left;x.right=e.right;
      x.binary_rule=e.binary_rule;x.terminal=e.terminal;
      out.entries.push_back(x);
    }
  }
  return r;
}
const CykCell& cyk_cell(const CykAnalysis& a,std::size_t begin,std::size_t len) {
  std::size_t index=0;
  base::check(datamunge_algorithms_cyk_cell_index(a.input.size(),a.cells.size(),begin,len,&index));
  const auto& cell=a.cells[index];
  base::check(datamunge_algorithms_cyk_check_cell(cell.begin,cell.length,begin,len));
  return cell;
}
std::vector<CykParseNode> cyk_first_parse(const CykAnalysis& a,std::size_t max_nodes) {
  std::size_t total=0;for(const auto& cell:a.cells) total+=cell.entries.size();
  std::vector<datamunge_algorithms_CykEntry> entries;entries.reserve(total);
  std::vector<datamunge_algorithms_CykCell> cells;cells.reserve(a.cells.size());
  for(const auto& cell:a.cells) for(const auto& e:cell.entries)
    entries.push_back({e.nonterminal,e.left_length,e.left,e.right,e.binary_rule,e.terminal});
  std::size_t next=0;
  for(const auto& cell:a.cells) {cells.push_back({cell.begin,cell.length,entries.data()+next,cell.entries.size()});next+=cell.entries.size();}
  datamunge_algorithms_CykAnalysis view{};
  view.input=a.input.data();view.input_size=a.input.size();view.start_symbol=a.start_symbol;view.accepted=a.accepted;
  view.nonterminals=a.nonterminals.data();view.nonterminal_count=a.nonterminals.size();
  view.shape={a.shape.input_size,a.shape.nonterminal_count,a.shape.binary_rule_count,a.shape.cells,a.shape.splits,
              a.shape.state_slots,a.shape.max_rule_tests};
  view.cells=cells.data();view.cell_count=cells.size();
  datamunge_algorithms_CykParseNode* nodes=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_cyk_first_parse(&view,max_nodes,&nodes,&count));
  base::CBuffer<datamunge_algorithms_CykParseNode> owned(nodes);
  std::vector<CykParseNode> r;r.reserve(count);
  for(std::size_t i=0;i<count;++i) {
    CykParseNode x;x.nonterminal=nodes[i].nonterminal;x.begin=nodes[i].begin;x.length=nodes[i].length;
    x.left_child=nodes[i].left_child;x.right_child=nodes[i].right_child;x.terminal=nodes[i].terminal;
    r.push_back(x);
  }
  return r;
}
} // namespace datamunge::algorithms
