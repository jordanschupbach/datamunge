/// @file lsh_study.cpp
/// @brief C++ wrapper over the C seeded collision/search workload (lsh_study.h).
#include <datamunge/algorithms/lsh_study.h>
#include <datamunge/algorithms/lsh_study.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
LSHDemoStudy lsh_original_study() {
  datamunge_algorithms_LSHDemoStudy c{};
  base::check(datamunge_algorithms_lsh_original_study(&c));
  base::Handle<datamunge_algorithms_LSHDemoStudy, datamunge_algorithms_LSHDemoStudy_free> owned(&c);
  constexpr std::size_t dim = DATAMUNGE_ALGORITHMS_LSH_STUDY_DIM;
  LSHDemoStudy out;
  for (const auto& a : c.angles)
    out.angles.push_back({a.degrees, a.agreements, a.trials, a.empirical, a.theory});
  out.data.reserve(DATAMUNGE_ALGORITHMS_LSH_STUDY_ROWS);
  for (std::size_t r = 0; r < DATAMUNGE_ALGORITHMS_LSH_STUDY_ROWS; ++r)
    out.data.emplace_back(c.data + r * dim, c.data + (r + 1) * dim);
  out.queries.reserve(DATAMUNGE_ALGORITHMS_LSH_STUDY_QUERIES);
  for (std::size_t t = 0; t < DATAMUNGE_ALGORITHMS_LSH_STUDY_QUERIES; ++t) {
    const auto& q = c.queries[t];
    out.queries.push_back(
        {std::vector<double>(q.query, q.query + dim), q.source, q.exact, q.approximate, q.examined,
         q.exact_similarity, q.approximate_similarity});
  }
  return out;
}
} // namespace datamunge::algorithms
