/// @file huffman_coding.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/huffman_coding.h).
#include <datamunge/algorithms/huffman_coding.h>
#include <datamunge/algorithms/huffman_coding.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/base/alloc.h>
namespace datamunge::algorithms {
namespace {
using CRun   = datamunge_algorithms_HuffmanCountsRun;
using CMerge = datamunge_algorithms_HuffmanMerge;
datamunge_algorithms_HuffmanOptions c_options(HuffmanOptions o) {
  return {o.max_input_entries, o.max_merge_records};
}
std::string text(const datamunge_algorithms_HuffmanWeight& w) {
  char buf[80];
  const std::size_t n = datamunge_algorithms_huffman_weight_text(&w, buf);
  return std::string(buf, n);
}
HuffmanCountsRun take(const CRun& c) {
  HuffmanCountsRun r;
  r.lengths.assign(c.lengths, c.lengths + c.length_count);
  r.nodes.reserve(c.node_count);
  for (std::size_t i = 0; i < c.node_count; ++i)
    r.nodes.push_back({c.nodes[i].symbol, c.nodes[i].leaf != 0, c.nodes[i].left, c.nodes[i].right});
  r.root                 = c.root;
  r.active_symbols       = c.active_symbols;
  r.total_weight         = text(c.total_weight);
  r.weighted_bits        = text(c.weighted_bits);
  r.merge_cost           = text(c.merge_cost);
  r.work.histogram_bytes = c.work.histogram_bytes;
  r.work.counts_visited  = c.work.counts_visited;
  r.work.heap_pushes     = c.work.heap_pushes;
  r.work.heap_pops       = c.work.heap_pops;
  r.work.tree_visits     = c.work.tree_visits;
  return r;
}
std::vector<HuffmanMerge> take(const CMerge* merges, std::size_t count) {
  std::vector<HuffmanMerge> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& m = merges[i];
    out.push_back({m.left, m.right, m.parent, text(m.left_weight), text(m.right_weight), text(m.parent_weight)});
  }
  return out;
}
HuffmanBuildRun take(const datamunge_algorithms_HuffmanBuildRun& c) {
  HuffmanBuildRun r;
  r.construction = take(c.construction);
  const auto& k  = c.code;
  r.code.tree.reserve(k.tree_size);
  for (std::size_t i = 0; i < k.tree_size; ++i)
    r.code.tree.push_back({k.tree[i].symbol, k.tree[i].leaf != 0, k.tree[i].left, k.tree[i].right});
  r.code.root = k.root;
  for (std::size_t i = 0; i < k.code_count; ++i) {
    const unsigned char s = k.order[i];
    r.code.codes[static_cast<char>(s)].assign(k.codes[s], k.code_sizes[s]);
  }
  return r;
}
/// @brief Borrowed C view of a C++ code; valid while @p code lives.
struct View {
  std::vector<datamunge_algorithms_HuffmanCodeNode> nodes;
  datamunge_algorithms_HuffmanCode                  c{};
  explicit View(const HuffmanCode& code) {
    nodes.reserve(code.tree.size());
    for (const auto& n : code.tree)
      nodes.push_back({n.symbol, n.leaf ? 1 : 0, n.left, n.right});
    c.tree      = nodes.data();
    c.tree_size = nodes.size();
    c.root      = code.root;
    for (const auto& [symbol, word] : code.codes) {
      const auto s    = static_cast<unsigned char>(symbol);
      c.codes[s]      = word.data();
      c.code_sizes[s] = word.size();
    }
    c.code_count = code.codes.size();
  }
};
struct CText {
  char*       data{nullptr};
  std::size_t size{0};
  ~CText() { datamunge_free(data); }
};
} // namespace
HuffmanCode huffman_build(const std::string& text) {
  return huffman_build_run(text, {0, 0}).code;
}
HuffmanBuildRun huffman_build_run(const std::string& text, HuffmanOptions options) {
  datamunge_algorithms_HuffmanBuildRun c{};
  base::check(datamunge_algorithms_huffman_build_run(text.data(), text.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HuffmanBuildRun, datamunge_algorithms_HuffmanBuildRun_free> owned(&c);
  return take(c);
}
HuffmanBuildTrace huffman_build_trace(const std::string& text, HuffmanOptions options) {
  datamunge_algorithms_HuffmanBuildTrace c{};
  base::check(datamunge_algorithms_huffman_build_trace(text.data(), text.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HuffmanBuildTrace, datamunge_algorithms_HuffmanBuildTrace_free> owned(&c);
  HuffmanBuildTrace t;
  t.run    = take(c.run);
  t.merges = take(c.merges, c.merge_count);
  t.frequencies.assign(c.frequencies, c.frequencies + 256);
  return t;
}
HuffmanCountsRun huffman_counts_run(
    const std::vector<std::uint64_t>& counts,
    HuffmanOptions                    options) {
  CRun c{};
  base::check(datamunge_algorithms_huffman_counts_run(counts.data(), counts.size(), c_options(options), &c));
  base::Handle<CRun, datamunge_algorithms_HuffmanCountsRun_free> owned(&c);
  return take(c);
}
HuffmanCountsTrace huffman_counts_trace(
    const std::vector<std::uint64_t>& counts,
    HuffmanOptions                    options) {
  datamunge_algorithms_HuffmanCountsTrace c{};
  base::check(datamunge_algorithms_huffman_counts_trace(counts.data(), counts.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HuffmanCountsTrace, datamunge_algorithms_HuffmanCountsTrace_free> owned(&c);
  HuffmanCountsTrace t;
  t.run    = take(c.run);
  t.merges = take(c.merges, c.merge_count);
  t.counts = counts;
  return t;
}
std::vector<int> huffman_code_lengths(const std::vector<std::uint64_t>& counts) {
  return huffman_counts_run(counts, {0, 0}).lengths;
}
void validate_huffman_code(const HuffmanCode& code) {
  const View v(code);
  base::check(datamunge_algorithms_huffman_validate(&v.c));
}
std::string huffman_encode(const HuffmanCode& hc, const std::string& text) {
  const View v(hc);
  CText      out;
  base::check(datamunge_algorithms_huffman_encode(&v.c, text.data(), text.size(), &out.data, &out.size));
  return std::string(out.data, out.size);
}
std::string huffman_decode(const HuffmanCode& hc, const std::string& bits) {
  const View v(hc);
  CText      out;
  base::check(datamunge_algorithms_huffman_decode(&v.c, bits.data(), bits.size(), &out.data, &out.size));
  return std::string(out.data, out.size);
}
double huffman_average_bits(const HuffmanCode& hc, const std::string& text) {
  const View v(hc);
  double     out = 0;
  base::check(datamunge_algorithms_huffman_average_bits(&v.c, text.data(), text.size(), &out));
  return out;
}
} // namespace datamunge::algorithms
