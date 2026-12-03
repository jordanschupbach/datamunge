/// @file factorial_design.cpp
/// @brief Two-level factorial designs (wrappers over the C API in factorial_design.h).

#include <datamunge/stats/factorial_design.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/factorial_design.h>

namespace datamunge::stats {

namespace {

std::vector<std::string> strings(char* const* words, std::size_t n) {
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        out.emplace_back(words[i]);
    return out;
}

TwoLevelDesign from_c(datamunge_stats_TwoLevelDesign& c) {
    struct Release {
        datamunge_stats_TwoLevelDesign* p;
        ~Release() { datamunge_stats_TwoLevelDesign_clear(p); }
    } release{&c};
    TwoLevelDesign design;
    design.runs = linalg::DenseMatrix<double>(c.run_count, c.factor_count,
                                              std::vector<double>(c.runs, c.runs + c.run_count * c.factor_count));
    design.factors = strings(c.factors, c.factor_count);
    design.generators = strings(c.generators, c.generator_count);
    design.defining_relation = strings(c.defining_relation, c.defining_relation_count);
    design.word_length_pattern.assign(c.word_length_pattern, c.word_length_pattern + c.word_length_pattern_size);
    design.resolution = c.resolution;
    return design;
}

} // namespace

TwoLevelDesign full_factorial_design(std::size_t factors) {
    datamunge_stats_TwoLevelDesign c{};
    base::check(datamunge_stats_full_factorial_design(factors, &c));
    return from_c(c);
}

TwoLevelDesign fractional_factorial_design(std::size_t factors, const std::vector<std::string>& generators) {
    std::vector<datamunge_text> words;
    words.reserve(generators.size());
    for (const auto& g : generators)
        words.push_back(base::text(g));
    datamunge_stats_TwoLevelDesign c{};
    base::check(datamunge_stats_fractional_factorial_design(factors, words.data(), words.size(), &c));
    return from_c(c);
}

std::vector<std::vector<std::string>> alias_sets(const TwoLevelDesign& design, std::size_t max_order) {
    std::vector<datamunge_text> words;
    words.reserve(design.defining_relation.size());
    for (const auto& w : design.defining_relation)
        words.push_back(base::text(w));
    datamunge_stats_AliasSets c{};
    base::check(datamunge_stats_alias_sets(design.factors.size(), words.data(), words.size(), max_order, &c));
    struct Release {
        datamunge_stats_AliasSets* p;
        ~Release() { datamunge_stats_AliasSets_clear(p); }
    } release{&c};
    std::vector<std::vector<std::string>> out;
    out.reserve(c.group_count);
    for (std::size_t g = 0; g < c.group_count; ++g)
        out.push_back(strings(c.words + c.offsets[g], c.offsets[g + 1] - c.offsets[g]));
    return out;
}

} // namespace datamunge::stats
