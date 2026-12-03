/// @file optics.cpp
/// @brief C++ wrappers over the C OPTICS ordering, extraction and profile producers (optics.h).
#include <cmath>
#include <datamunge/algorithms/optics.h>
#include <datamunge/algorithms/optics.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Flatten rows, reproducing the original validation order for ragged rows.
std::vector<double> flatten(const std::vector<std::vector<double>>& data, double eps, std::size_t min_pts) {
  const auto d = data.empty() ? 0 : data[0].size();
  for (std::size_t k = 0; k < data.size(); ++k)
    if (data[k].size() != d) {
      if (!std::isfinite(eps) || eps < 0 || !min_pts)
        throw std::invalid_argument("OPTICS: finite nonnegative radius and positive min_pts required");
      for (std::size_t i = 0; i < k; ++i)
        for (double value : data[i])
          if (!std::isfinite(value))
            throw std::invalid_argument("OPTICS: complete finite coordinates required");
      throw std::invalid_argument("OPTICS: complete rectangular coordinates required");
    }
  std::vector<double> flat;
  flat.reserve(data.size() * d);
  for (const auto& row : data)
    flat.insert(flat.end(), row.begin(), row.end());
  return flat;
}
/// @brief Run the C producer and convert the owned result (and trace when requested).
OpticsRun run(
    const std::vector<std::vector<double>>& data,
    double                                  eps,
    std::size_t                             min_pts,
    OpticsTrace*                            history,
    std::size_t                             cap) {
  const auto                     flat = flatten(data, eps, min_pts);
  datamunge_algorithms_OpticsRun c{};
  base::check(datamunge_algorithms_optics_run(
      flat.data(), data.size(), data.empty() ? 0 : data[0].size(), eps, min_pts, history ? 1 : 0, cap, &c));
  struct Free {
    datamunge_algorithms_OpticsRun* r;
    ~Free() { datamunge_algorithms_OpticsRun_free(r); }
  } guard{&c};
  OpticsRun out;
  out.eps     = c.eps;
  out.min_pts = c.min_pts;
  out.result.ordering.assign(c.ordering, c.ordering + c.n);
  out.result.reachability.assign(c.reachability, c.reachability + data.size());
  out.result.core_distance.assign(c.core_distance, c.core_distance + data.size());
  const auto& w = c.work;
  out.work      = {w.neighborhood_queries, w.distance_calls,  w.coordinate_differences,
                   w.widened_distances,    w.update_candidates, w.seed_insertions,
                   w.decreases,            w.seed_scan_entries, w.seed_extractions};
  if (history) {
    history->data = data;
    history->neighborhoods.reserve(c.neighborhoods_size);
    for (std::size_t i = 0; i < c.neighborhoods_size; ++i) {
      const auto&        h = c.neighborhoods[i];
      OpticsNeighborhood e;
      e.point = h.point;
      e.neighbors.reserve(h.neighbors_size);
      for (std::size_t k = h.neighbors_offset; k < h.neighbors_offset + h.neighbors_size; ++k)
        e.neighbors.emplace_back(c.neighbor_ids[k], c.neighbor_distances[k]);
      e.core_distance = h.core_distance;
      history->neighborhoods.push_back(std::move(e));
    }
    history->updates.reserve(c.updates_size);
    for (std::size_t i = 0; i < c.updates_size; ++i) {
      const auto& u = c.updates[i];
      history->updates.push_back(
          {u.from, u.to, u.distance, u.core, u.before, u.proposed, u.after, u.processed, u.inserted, u.decreased});
    }
    history->selections.reserve(c.selections_size);
    for (std::size_t i = 0; i < c.selections_size; ++i) {
      const auto&     s = c.selections[i];
      OpticsSelection e;
      e.seeds.assign(c.seed_ids + s.seeds_offset, c.seed_ids + s.seeds_offset + s.seeds_size);
      e.reachabilities.assign(
          c.seed_reachabilities + s.seeds_offset, c.seed_reachabilities + s.seeds_offset + s.seeds_size);
      e.winning_position = s.winning_position;
      e.point            = s.point;
      history->selections.push_back(std::move(e));
    }
    history->visits.reserve(c.visits_size);
    for (std::size_t i = 0; i < c.visits_size; ++i) {
      const auto& v = c.visits[i];
      history->visits.push_back({v.point, v.core_distance, v.reachability, v.region_start});
    }
    history->captured_entries = c.captured_entries;
  }
  return out;
}
} // namespace
OpticsResult optics(const std::vector<std::vector<double>>& data, double eps, std::size_t min_pts) {
  return run(data, eps, min_pts, nullptr, 0).result;
}
OpticsRun
optics_run(const std::vector<std::vector<double>>& data, double eps, std::size_t min_pts) {
  return run(data, eps, min_pts, nullptr, 0);
}
OpticsTrace optics_trace(
    const std::vector<std::vector<double>>& data,
    double                                  eps,
    std::size_t                             min_pts,
    std::size_t                             max_entries) {
  OpticsTrace t;
  t.run = run(data, eps, min_pts, &t, max_entries);
  return t;
}
std::vector<int> optics_extract_dbscan(const OpticsResult& r, double eps_cluster) {
  std::vector<int> labels(r.ordering.size(), -1);
  base::check(datamunge_algorithms_optics_extract_dbscan(
      r.ordering.data(), r.ordering.size(), r.reachability.data(), r.reachability.size(), r.core_distance.data(),
      r.core_distance.size(), eps_cluster, labels.data()));
  return labels;
}
std::vector<int> optics_extract_dbscan(const OpticsRun& r, double eps_cluster) {
  base::check(datamunge_algorithms_optics_check_cut(r.eps, r.min_pts, eps_cluster));
  return optics_extract_dbscan(r.result, eps_cluster);
}
OpticsClusterSummary optics_cluster_summary(const std::vector<int>& labels) {
  std::size_t* sizes = nullptr;
  std::size_t  clusters = 0, noise = 0;
  base::check(datamunge_algorithms_optics_cluster_summary(labels.data(), labels.size(), &sizes, &clusters, &noise));
  struct Free {
    std::size_t* p;
    ~Free() { datamunge_free(p); }
  } guard{sizes};
  OpticsClusterSummary summary;
  summary.labels = labels;
  summary.sizes.assign(sizes, sizes + clusters);
  summary.noise = noise;
  return summary;
}
OpticsReachabilityProfile optics_reachability_profile(
    const OpticsResult& r,
    double              undefined_height) {
  const auto                n = r.ordering.size();
  OpticsReachabilityProfile p;
  p.position.resize(n);
  p.displayed.resize(n);
  p.undefined.resize(n);
  base::check(datamunge_algorithms_optics_reachability_profile(
      r.ordering.data(), n, r.reachability.data(), r.reachability.size(), r.core_distance.data(),
      r.core_distance.size(), undefined_height, p.position.data(), p.displayed.data(), p.undefined.data(),
      &p.undefined_height));
  return p;
}
std::vector<std::vector<double>> optics_demo_data() {
  double values[264];
  base::check(datamunge_algorithms_optics_demo_data(values));
  std::vector<std::vector<double>> data;
  data.reserve(132);
  for (std::size_t i = 0; i < 132; ++i)
    data.push_back({values[2 * i], values[2 * i + 1]});
  return data;
}
namespace detail {
double optics_euclidean(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size())
    throw std::invalid_argument("OPTICS distance: matching dimensions required");
  double out = 0;
  base::check(datamunge_algorithms_optics_euclidean(a.data(), b.data(), a.size(), &out));
  return out;
}
} // namespace detail
} // namespace datamunge::algorithms
