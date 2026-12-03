#pragma once

/// \file context_free_grammar.hpp
/// \brief A minimal context-free grammar representation shared by the CFG parsers.
///
/// A production is a left-hand nonterminal and a right-hand sequence of symbols (an empty
/// sequence is the epsilon / empty production). Symbols are plain strings; a symbol is a
/// *nonterminal* exactly when it appears as some production's left-hand side, and a
/// *terminal* otherwise. Used by the Earley, LL(1), and SLR parsers.

#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/bridge.hpp>

#include <set>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// \brief One grammar rule: \c lhs -> \c rhs (empty \c rhs means the epsilon production).
struct Production {
    std::string lhs;
    std::vector<std::string> rhs;
};

/// \brief Private conversions between C++ productions and the C API.
namespace cfg_detail {
/// \brief Borrowed C views of C++ productions.
struct Views {
    std::vector<datamunge_algorithms_Production> productions; ///< One view per production.
    std::vector<std::vector<datamunge_text>> rhs;             ///< Right-hand symbol views.
    /// \brief Views every production of \p ps.
    /// \param ps Borrowed productions.
    explicit Views(const std::vector<Production>& ps) {
        rhs.reserve(ps.size());productions.reserve(ps.size());
        for (const auto& p : ps) {
            auto& r = rhs.emplace_back();r.reserve(p.rhs.size());
            for (const auto& sym : p.rhs) r.push_back(base::text(sym));
            productions.push_back({base::text(p.lhs), r.data(), r.size()});
        }
    }
};

/// \brief Copies C symbol views into a set and releases the array.
/// \param data Library-allocated views.
/// \param count Number of views.
/// \return Owned symbols.
inline std::set<std::string> collect(datamunge_text* data, std::size_t count) {
    base::CBuffer<datamunge_text> owned(data);
    std::set<std::string> out;
    for (std::size_t i = 0; i < count; ++i) out.emplace_hint(out.end(), data[i].data ? data[i].data : "", data[i].size);
    return out;
}
} // namespace cfg_detail

/// \brief A context-free grammar: a list of productions plus a start symbol.
struct ContextFreeGrammar {
    std::vector<Production> productions;
    std::string start;

    /// \brief The set of nonterminal symbols (those appearing on some left-hand side).
    std::set<std::string> nonterminals() const {
        const cfg_detail::Views v(productions);datamunge_text* out = nullptr;std::size_t n = 0;
        base::check(datamunge_algorithms_cfg_nonterminals(v.productions.data(), v.productions.size(), &out, &n));
        return cfg_detail::collect(out, n);
    }

    /// \brief True if \p sym is a nonterminal (appears as a production's lhs).
    bool is_nonterminal(const std::string& sym) const {
        // Only left-hand sides are read, so right-hand views are left empty.
        std::vector<datamunge_algorithms_Production> v;v.reserve(productions.size());
        for (const auto& p : productions) v.push_back({base::text(p.lhs), nullptr, 0});
        return datamunge_algorithms_cfg_is_nonterminal(v.data(), v.size(), base::text(sym));
    }

    /// \brief The set of terminal symbols (rhs symbols that are not nonterminals).
    std::set<std::string> terminals() const {
        const cfg_detail::Views v(productions);datamunge_text* out = nullptr;std::size_t n = 0;
        base::check(datamunge_algorithms_cfg_terminals(v.productions.data(), v.productions.size(), &out, &n));
        return cfg_detail::collect(out, n);
    }
};

}  // namespace datamunge::algorithms
