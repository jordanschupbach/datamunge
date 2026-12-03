/// @file string_search_extra.cpp
/// @brief C++ wrappers over the C search API (datamunge/algorithms/string_search_extra.h);
///        DataFrame assembly stays here.
#include <datamunge/algorithms/string_search_extra.h>
#include <datamunge/algorithms/string_search_extra.hpp>
#include <datamunge/base/bridge.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algorithms {
namespace {
/// @brief Frees a C scan on scope exit.
struct ScanGuard {
    datamunge_algorithms_StringSearchScan s{}; ///< The C scan.
    ~ScanGuard() { datamunge_algorithms_StringSearchScan_free(&s); }
};
/// @brief Converts a C scan into the C++ struct.
StringSearchScan convert(const datamunge_algorithms_StringSearchScan& s) {
    StringSearchScan out;
    out.positions.assign(s.positions, s.positions + s.count);
    out.comparisons = s.comparisons;
    out.alignments  = s.alignments;
    return out;
}
/// @brief Column-major numeric block @p k of @p rows rows.
std::vector<double> block(const std::vector<double>& buf, std::size_t k, std::size_t rows) {
    return std::vector<double>(buf.begin() + static_cast<std::ptrdiff_t>(k * rows),
                               buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * rows));
}
} // namespace

std::array<std::size_t,256> horspool_shifts(const std::string& pattern) {
    std::array<std::size_t,256> shift;
    datamunge_algorithms_horspool_shifts(base::text(pattern), shift.data());
    return shift;
}

ZhuTakaoka::ZhuTakaoka(std::string pattern) : pattern_(std::move(pattern)) {
    base::check(datamunge_algorithms_zhu_takaoka_tables(base::text(pattern_), nullptr, nullptr)); // length check
    if (pattern_.size() < 2) return;
    digram_.assign(DATAMUNGE_ALGORITHMS_ZT_DIGRAM_SIZE, 0);
    suffix_.assign(pattern_.size(), 0);
    base::check(datamunge_algorithms_zhu_takaoka_tables(base::text(pattern_), digram_.data(), suffix_.data()));
}

StringSearchScan ZhuTakaoka::scan_impl(const std::string& text, dstruct::DataFrame* trace) const {
    const datamunge_algorithms_ZhuTakaoka zt{base::text(pattern_), digram_.empty() ? nullptr : digram_.data(),
                                             suffix_.empty() ? nullptr : suffix_.data()};
    ScanGuard                             g;
    datamunge_algorithms_ZhuTakaokaStep*  raw   = nullptr;
    std::size_t                           count = 0;
    base::check(datamunge_algorithms_ZhuTakaoka_scan(&zt, base::text(text), &g.s, trace ? &raw : nullptr, &count));
    const base::CBuffer<datamunge_algorithms_ZhuTakaokaStep> steps(raw);
    auto out = convert(g.s);
    if (trace) {
        std::vector<double> offsets, matched, comparisons, matches, digrams, suffixes, advances;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& r = raw[i];
            offsets.push_back(static_cast<double>(r.offset)); matched.push_back(static_cast<double>(r.matched_suffix));
            comparisons.push_back(static_cast<double>(r.comparisons));
            matches.push_back(r.match ? 1 : 0); digrams.push_back(static_cast<double>(r.digram_shift));
            suffixes.push_back(static_cast<double>(r.suffix_shift)); advances.push_back(static_cast<double>(r.advance));
        }
        trace->add_column("offset", offsets); trace->add_column("matched_suffix", matched);
        trace->add_column("comparisons", comparisons); trace->add_column("match", matches);
        trace->add_column("digram_shift", digrams); trace->add_column("suffix_shift", suffixes);
        trace->add_column("advance", advances);
    }
    return out;
}
std::vector<std::size_t> ZhuTakaoka::search(const std::string& text) const { return scan(text).positions; }
StringSearchScan ZhuTakaoka::scan(const std::string& text) const { return scan_impl(text, nullptr); }
dstruct::DataFrame ZhuTakaoka::trace(const std::string& text) const {
    dstruct::DataFrame out;
    (void)scan_impl(text, &out);
    return out;
}
dstruct::DataFrame ZhuTakaoka::digram_table(const std::string& alphabet) const {
    const datamunge_algorithms_ZhuTakaoka zt{base::text(pattern_), digram_.empty() ? nullptr : digram_.data(),
                                             suffix_.empty() ? nullptr : suffix_.data()};
    const std::size_t   rows = alphabet.size() * alphabet.size();
    std::vector<double> buf(3 * rows);
    base::check(datamunge_algorithms_ZhuTakaoka_digram_table(&zt, base::text(alphabet), buf.data()));
    dstruct::DataFrame out;
    out.add_column("first_byte", block(buf, 0, rows)); out.add_column("last_byte", block(buf, 1, rows));
    out.add_column("shift", block(buf, 2, rows));
    return out;
}
std::vector<std::size_t> boyer_moore_horspool_search(const std::string& text, const std::string& pattern) {
    if (pattern.empty() || pattern.size() > text.size()) return {};
    const auto shifts = horspool_shifts(pattern);
    ScanGuard  g;
    base::check(datamunge_algorithms_horspool_scan(base::text(text), base::text(pattern), shifts.data(), &g.s,
                                                   nullptr, nullptr));
    return convert(g.s).positions;
}
HorspoolTrace boyer_moore_horspool_trace(const std::string& text,const std::string& pattern) {
    HorspoolTrace out;out.text_size=text.size();out.pattern_size=pattern.size();out.shifts=horspool_shifts(pattern);
    ScanGuard                               g;
    datamunge_algorithms_HorspoolAlignment* raw   = nullptr;
    std::size_t                             count = 0;
    base::check(datamunge_algorithms_horspool_scan(base::text(text), base::text(pattern), out.shifts.data(), &g.s,
                                                   &raw, &count));
    const base::CBuffer<datamunge_algorithms_HorspoolAlignment> alignments(raw);
    out.scan = convert(g.s);
    out.alignments.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& a = raw[i];
        out.alignments.push_back({a.position, a.matched_suffix_length, a.mismatch_index, a.comparisons,
                                  a.ending_byte, a.shift, a.matched != 0});
    }
    return out;
}
std::vector<std::size_t> zhu_takaoka_search(const std::string& text, const std::string& pattern) {
    if (pattern.empty() || pattern.size() > text.size()) return {};
    return ZhuTakaoka(pattern).search(text);
}

dstruct::DataFrame string_search_comparison(const dstruct::DataFrame& frame, const std::string& column,
                                            const std::vector<std::string>& patterns) {
    const auto&                 texts = frame.get_column<std::string>(column);
    const std::size_t           nrows = frame.nrows(), np = patterns.size(), rows = 3 * np;
    std::vector<datamunge_text> ctexts(nrows), cpatterns(np);
    for (std::size_t r = 0; r < nrows; ++r) ctexts[r] = base::text(texts.values()[r]);
    for (std::size_t p = 0; p < np; ++p) cpatterns[p] = base::text(patterns[p]);
    std::vector<double> buf(DATAMUNGE_ALGORITHMS_SEARCH_COMPARISON_COLUMNS * rows);
    base::check(datamunge_algorithms_string_search_comparison(ctexts.data(), texts.validity().data(), nrows,
                                                              cpatterns.data(), np, buf.data()));
    std::vector<std::string> labels, methods;
    for (const auto& pattern : patterns)
        for (const char* method : {"naive", "Horspool", "Zhu-Takaoka"}) {
            labels.push_back(pattern); methods.push_back(method);
        }
    dstruct::DataFrame out;
    out.add_column("pattern", labels); out.add_column("method", methods); out.add_column("records", block(buf, 0, rows));
    out.add_column("bytes", block(buf, 1, rows)); out.add_column("matches", block(buf, 2, rows));
    out.add_column("alignments", block(buf, 3, rows)); out.add_column("comparisons", block(buf, 4, rows));
    out.add_column("agrees_with_naive", block(buf, 5, rows));
    return out;
}
} // namespace datamunge::algorithms
