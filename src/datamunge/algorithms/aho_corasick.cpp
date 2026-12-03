/// @file aho_corasick.cpp
/// @brief Aho-Corasick automaton (wrapper over the C API in aho_corasick.h).

#include <datamunge/algorithms/aho_corasick.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

/// @brief Moves a library-allocated match array into a vector.
std::vector<AhoCorasickMatch> take(datamunge_algorithms_AhoCorasickMatch* m, std::size_t n) {
    std::vector<AhoCorasickMatch> out;
    try {
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.push_back({m[i].position, m[i].pattern_index});
    } catch (...) {
        datamunge_free(m);
        throw;
    }
    datamunge_free(m);
    return out;
}

/// @brief Byte views of the patterns.
std::vector<datamunge_text> views(const std::vector<std::string>& patterns) {
    std::vector<datamunge_text> v;
    v.reserve(patterns.size());
    for (const auto& p : patterns)
        v.push_back({p.data(), p.size()});
    return v;
}

} // namespace

AhoCorasick::AhoCorasick(std::vector<std::string> patterns) : patterns_(std::move(patterns)) {
    const auto v = views(patterns_);
    datamunge_algorithms_AhoCorasick* ac = nullptr;
    base::check(datamunge_algorithms_AhoCorasick_create(v.data(), v.size(), &ac));
    c_.reset(ac, datamunge_algorithms_AhoCorasick_destroy);
}

std::size_t AhoCorasick::state_count() const noexcept { return datamunge_algorithms_AhoCorasick_state_count(c_.get()); }

std::vector<AhoCorasickMatch> AhoCorasick::search(std::string_view text) const {
    datamunge_algorithms_AhoCorasickMatch* m = nullptr;
    std::size_t n = 0;
    base::check(datamunge_algorithms_AhoCorasick_search(c_.get(), text.data(), text.size(), &m, &n));
    return take(m, n);
}

std::vector<std::size_t> AhoCorasick::count(std::string_view text) const {
    std::vector<std::size_t> counts(patterns_.size(), 0);
    datamunge_algorithms_AhoCorasick_count(c_.get(), text.data(), text.size(), counts.data());
    return counts;
}

std::map<std::size_t, std::size_t> AhoCorasick::longest_at(std::string_view text) const {
    datamunge_algorithms_AhoCorasickMatch* m = nullptr;
    std::size_t n = 0;
    base::check(datamunge_algorithms_AhoCorasick_longest_at(c_.get(), text.data(), text.size(), &m, &n));
    std::map<std::size_t, std::size_t> best;
    for (const auto& match : take(m, n))
        best.emplace_hint(best.end(), match.position, match.pattern_index);
    return best;
}

AhoCorasickScanStats AhoCorasick::scan_stats(std::string_view text) const {
    datamunge_algorithms_AhoCorasickScanStats s{};
    datamunge_algorithms_AhoCorasick_scan_stats(c_.get(), text.data(), text.size(), &s);
    return {s.characters, s.goto_steps, s.failure_steps, s.matches};
}

dstruct::DataFrame AhoCorasick::automaton() const {
    const auto prefix = [&](std::size_t s) {
        datamunge_algorithms_AhoCorasickState st{};
        datamunge_algorithms_AhoCorasick_state(c_.get(), s, &st);
        std::string out(st.depth, '\0');
        datamunge_algorithms_AhoCorasick_prefix(c_.get(), s, out.data());
        return out;
    };
    std::vector<double> state, depth, fail, dict;
    std::vector<std::string> prefixes, fail_prefixes, outputs, edges;
    const std::size_t states = state_count();
    const std::size_t* order = datamunge_algorithms_AhoCorasick_bfs_order(c_.get());
    for (std::size_t k = 0; k < states; ++k) {
        const std::size_t s = order[k];
        datamunge_algorithms_AhoCorasickState node{};
        datamunge_algorithms_AhoCorasick_state(c_.get(), s, &node);
        state.push_back(static_cast<double>(s));
        prefixes.push_back(prefix(s));
        depth.push_back(static_cast<double>(node.depth));
        fail.push_back(static_cast<double>(node.fail));
        fail_prefixes.push_back(prefix(node.fail));
        dict.push_back(static_cast<double>(node.dict));
        std::string out, edge;
        for (std::size_t i = 0; i < node.output_count; ++i)
            out += (out.empty() ? "" : ",") + std::to_string(node.outputs[i]);
        edge.assign(node.edge_labels ? node.edge_labels : "", node.edge_count);
        outputs.push_back(out);
        edges.push_back(edge);
    }
    dstruct::DataFrame frame;
    frame.add_column("state", state);
    frame.add_column("prefix", prefixes);
    frame.add_column("depth", depth);
    frame.add_column("fail", fail);
    frame.add_column("fail_prefix", fail_prefixes);
    frame.add_column("dict", dict);
    frame.add_column("outputs", outputs);
    frame.add_column("edges", edges);
    return frame;
}

std::vector<AhoCorasickMatch> aho_corasick_search(const std::string& text, const std::vector<std::string>& patterns) {
    return AhoCorasick(patterns).search(text);
}

} // namespace datamunge::algorithms
