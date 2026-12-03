/// @file nearest_neighbor_tsp.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/nearest_neighbor_tsp.h).
#include <datamunge/algorithms/nearest_neighbor_tsp.h>
#include <datamunge/algorithms/nearest_neighbor_tsp.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for nearest_neighbor_tsp.cpp.
namespace {
/// @brief Borrowed row pointers and widths of a (possibly ragged) matrix.
struct Rows {
  std::vector<const double*> rows;   ///< Row data pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p d.
  /// @param d Borrowed matrix.
  explicit Rows(const std::vector<std::vector<double>>& d) {
    rows.reserve(d.size());
    widths.reserve(d.size());
    for (const auto& row : d) {
      rows.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};
/// @brief Converts (and keeps) a C tour.
/// @param c Borrowed C result.
/// @return Owned C++ result.
TourResult convert(const datamunge_algorithms_TourResult& c) {
  TourResult r;
  if (c.tour_size) r.tour.assign(c.tour, c.tour + c.tour_size);
  r.cost = c.cost;
  return r;
}
/// @brief Converts a C analysis.
/// @param c Borrowed C analysis.
/// @return Owned C++ analysis.
NearestTSPAnalysis convert(const datamunge_algorithms_NearestTSPAnalysis& c) {
  NearestTSPAnalysis a;
  a.result               = convert(c.result);
  a.candidate_checks     = c.candidate_checks;
  a.distance_comparisons = c.distance_comparisons;
  a.edges_summed         = c.edges_summed;
  return a;
}
/// @brief Owns a C tour result.
struct TourOwner {
  datamunge_algorithms_TourResult c{}; ///< The C result.
  /// @brief Releases the result.
  ~TourOwner() { datamunge_algorithms_TourResult_free(&c); }
};
} // namespace
TourResult nearest_neighbor_tsp(const std::vector<std::vector<double>>& d, std::size_t start) {
  const Rows rows(d);
  TourOwner  owner;
  base::check(datamunge_algorithms_nearest_neighbor_tsp(rows.rows.data(), rows.widths.data(), d.size(), start,
                                                        &owner.c));
  return convert(owner.c);
}
NearestTSPAnalysis nearest_neighbor_tsp_analyze(
    const std::vector<std::vector<double>>& d,
    std::size_t                             start) {
  const Rows rows(d);
  struct Owner {
    datamunge_algorithms_NearestTSPAnalysis c{};
    ~Owner() { datamunge_algorithms_TourResult_free(&c.result); }
  } owner;
  base::check(datamunge_algorithms_nearest_neighbor_tsp_analyze(rows.rows.data(), rows.widths.data(), d.size(),
                                                                start, &owner.c));
  return convert(owner.c);
}
NearestTSPTrace nearest_neighbor_tsp_trace(
    const std::vector<std::vector<double>>& d,
    std::size_t                             start,
    std::size_t                             cap) {
  const Rows rows(d);
  struct Owner {
    datamunge_algorithms_NearestTSPTrace c{};
    ~Owner() { datamunge_algorithms_NearestTSPTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_nearest_neighbor_tsp_trace(rows.rows.data(), rows.widths.data(), d.size(), start,
                                                              cap, &owner.c));
  const auto&     c = owner.c;
  NearestTSPTrace t;
  t.input.reserve(c.input_size);
  for (std::size_t i = 0; i < c.input_size; ++i)
    t.input.emplace_back(c.input + i * c.input_size, c.input + (i + 1) * c.input_size);
  t.start    = c.start;
  t.analysis = convert(c.analysis);
  t.trials.reserve(c.trial_count);
  for (std::size_t i = 0; i < c.trial_count; ++i) {
    const auto& x = c.trials[i];
    t.trials.push_back({x.from, x.candidate, x.distance, x.first, x.improved});
  }
  t.choices.reserve(c.choice_count);
  for (std::size_t i = 0; i < c.choice_count; ++i) {
    const auto& x = c.choices[i];
    t.choices.push_back({x.from, x.to, x.distance, x.first_trial, x.trial_count});
  }
  t.edges.reserve(c.edge_count);
  for (std::size_t i = 0; i < c.edge_count; ++i) {
    const auto& x = c.edges[i];
    t.edges.push_back({x.from, x.to, x.distance, x.cumulative});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
TourResult
enumerate_tsp(const std::vector<std::vector<double>>& d, std::size_t start, std::size_t cap) {
  const Rows rows(d);
  TourOwner  owner;
  base::check(
      datamunge_algorithms_enumerate_tsp(rows.rows.data(), rows.widths.data(), d.size(), start, cap, &owner.c));
  return convert(owner.c);
}
std::vector<std::vector<double>> nearest_neighbor_tsp_adversary(double m) {
  double v[9];
  base::check(datamunge_algorithms_nearest_neighbor_tsp_adversary(m, v));
  return {{v[0], v[1], v[2]}, {v[3], v[4], v[5]}, {v[6], v[7], v[8]}};
}
std::vector<std::pair<double, double>> nearest_neighbor_tsp_demo_points() {
  double xy[12];
  datamunge_algorithms_nearest_neighbor_tsp_demo_points(xy);
  std::vector<std::pair<double, double>> out;
  out.reserve(6);
  for (int i = 0; i < 6; ++i) out.emplace_back(xy[2 * i], xy[2 * i + 1]);
  return out;
}
} // namespace datamunge::algorithms
