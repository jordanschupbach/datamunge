/// @file geometric_hashing.cpp
/// @brief Geometric hashing (wrapper over datamunge/geometry/geometric_hashing.h).
#include <datamunge/geometry/geometric_hashing.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/geometric_hashing.h>

namespace datamunge::geometry {
namespace {
/// @brief Copy a C++ cloud into C records.
std::vector<datamunge_geometry_Point2D> cloud(const std::vector<Point2D>& v) {
  std::vector<datamunge_geometry_Point2D> c;
  c.reserve(v.size());
  for (const auto& p : v) c.push_back({p.x, p.y});
  return c;
}
/// @brief Convert C counters.
GeoHashWork work(const datamunge_geometry_GeoHashWork& w) {
  GeoHashWork o;
  o.frame_attempts        = w.frame_attempts;
  o.degenerate_frames     = w.degenerate_frames;
  o.insertions            = w.insertions;
  o.bin_lookups           = w.bin_lookups;
  o.bin_hits              = w.bin_hits;
  o.vote_updates          = w.vote_updates;
  o.candidate_comparisons = w.candidate_comparisons;
  o.best_updates          = w.best_updates;
  o.recoveries            = w.recoveries;
  o.model_points_checked  = w.model_points_checked;
  o.distance_checks       = w.distance_checks;
  return o;
}
/// @brief Convert and release C events.
std::vector<GeoHashEvent> take_events(datamunge_geometry_GeoHashEvents& c) {
  struct Guard {
    datamunge_geometry_GeoHashEvents* p;
    ~Guard() { datamunge_geometry_GeoHashEvents_free(p); }
  } guard{&c};
  std::vector<GeoHashEvent> out;
  out.reserve(c.count);
  for (std::size_t i = 0; i < c.count; ++i) {
    const auto&  s = c.events[i];
    GeoHashEvent e;
    e.kind             = static_cast<GeoHashEventKind>(s.kind);
    e.first            = s.first;
    e.second           = s.second;
    e.point            = s.point;
    e.model_i          = s.model_i;
    e.model_j          = s.model_j;
    e.key              = s.key;
    e.count            = s.count;
    e.accepted         = s.accepted;
    e.u                = s.u;
    e.v                = s.v;
    e.x                = s.x;
    e.y                = s.y;
    e.squared_distance = s.squared_distance;
    e.cs               = s.cs;
    e.sn               = s.sn;
    e.scale            = s.scale;
    e.angle            = s.angle;
    e.translation      = {s.translation.x, s.translation.y};
    out.push_back(e);
  }
  return out;
}
/// @brief Build through C, optionally capturing events.
GeoHashBuildRun build(const std::vector<Point2D>& model, double quant, std::size_t cap,
                      std::vector<GeoHashEvent>* events) {
  const auto                       m = cloud(model);
  datamunge_geometry_GeoHashTable  t{};
  datamunge_geometry_GeoHashWork   w{};
  datamunge_geometry_GeoHashEvents ev{};
  base::check(datamunge_geometry_build_geometric_hash(m.data(), m.size(), quant, cap, &t, &w, events ? &ev : nullptr));
  struct Guard {
    datamunge_geometry_GeoHashTable* p;
    ~Guard() { datamunge_geometry_GeoHashTable_free(p); }
  } guard{&t};
  GeoHashBuildRun out;
  if (events) *events = take_events(ev);
  out.table.quant = t.quant;
  out.table.bins.reserve(t.bin_count);
  for (std::size_t b = 0; b < t.bin_count; ++b) {
    auto& bucket = out.table.bins[t.keys[b]];
    for (std::size_t k = t.offsets[b]; k < t.offsets[b + 1]; ++k)
      bucket.emplace_back(t.entries[k].first, t.entries[k].second);
  }
  out.work = work(w);
  return out;
}
/// @brief Recognize through C, optionally capturing events.
GeoHashRun recognition(const GeoHashTable& table, const std::vector<Point2D>& model,
                       const std::vector<Point2D>& scene, double tol, int min_votes, std::size_t cap,
                       std::vector<GeoHashEvent>* events) {
  std::vector<std::uint64_t>                   keys;
  std::vector<std::size_t>                     offsets{0};
  std::vector<datamunge_geometry_GeoHashBasis> entries;
  keys.reserve(table.bins.size());
  offsets.reserve(table.bins.size() + 1);
  for (const auto& [key, bucket] : table.bins) {
    keys.push_back(key);
    for (const auto& [i, j] : bucket) entries.push_back({i, j});
    offsets.push_back(entries.size());
  }
  const datamunge_geometry_GeoHashTable t{table.quant, keys.data(), offsets.data(), entries.data(), keys.size()};
  const auto                            m = cloud(model), s = cloud(scene);
  datamunge_geometry_GeoMatch           match{};
  datamunge_geometry_GeoHashWork        w{};
  datamunge_geometry_GeoHashEvents      ev{};
  base::check(datamunge_geometry_recognize(&t, m.data(), m.size(), s.data(), s.size(), tol, min_votes, cap, &match,
                                           &w, events ? &ev : nullptr));
  GeoHashRun out;
  if (events) *events = take_events(ev);
  out.match.found       = match.found;
  out.match.votes       = match.votes;
  out.match.model_i     = match.model_i;
  out.match.model_j     = match.model_j;
  out.match.scene_a     = match.scene_a;
  out.match.scene_b     = match.scene_b;
  out.match.scale       = match.scale;
  out.match.angle       = match.angle;
  out.match.translation = {match.translation.x, match.translation.y};
  out.match.inliers     = match.inliers;
  out.work              = work(w);
  return out;
}
} // namespace
GeoHashTable build_geometric_hash(const std::vector<Point2D>& model, double quant) {
  return build(model, quant, 0, nullptr).table;
}
GeoHashBuildRun build_geometric_hash_run(const std::vector<Point2D>& model, double quant) {
  return build(model, quant, 0, nullptr);
}
GeoHashBuildTrace build_geometric_hash_trace(
    const std::vector<Point2D>& model,
    double                      quant,
    std::size_t                 max_records) {
  GeoHashBuildTrace out;
  out.run = build(model, quant, max_records, &out.events);
  return out;
}
GeoMatch recognize(
    const GeoHashTable&         table,
    const std::vector<Point2D>& model,
    const std::vector<Point2D>& scene,
    double                      tol,
    int                         min_votes) {
  return recognition(table, model, scene, tol, min_votes, 0, nullptr).match;
}
GeoHashRun recognize_run(
    const GeoHashTable&         table,
    const std::vector<Point2D>& model,
    const std::vector<Point2D>& scene,
    double                      tol,
    int                         min_votes) {
  return recognition(table, model, scene, tol, min_votes, 0, nullptr);
}
GeoHashTrace recognize_trace(
    const GeoHashTable&         table,
    const std::vector<Point2D>& model,
    const std::vector<Point2D>& scene,
    double                      tol,
    int                         min_votes,
    std::size_t                 max_records) {
  GeoHashTrace out;
  out.run = recognition(table, model, scene, tol, min_votes, max_records, &out.events);
  return out;
}
GeoHashFrame geometric_hash_frame(const Point2D& p, const Point2D& b0, const Point2D& b1) {
  datamunge_geometry_GeoHashFrame f{};
  base::check(datamunge_geometry_geometric_hash_frame({p.x, p.y}, {b0.x, b0.y}, {b1.x, b1.y}, &f));
  GeoHashFrame out;
  out.valid          = f.valid;
  out.u              = f.u;
  out.v              = f.v;
  out.length_squared = f.length_squared;
  return out;
}
GeoHashBin geometric_hash_bin(double u, double v, double quant) {
  datamunge_geometry_GeoHashBin b{};
  base::check(datamunge_geometry_geometric_hash_bin(u, v, quant, &b));
  GeoHashBin out;
  out.u   = b.u;
  out.v   = b.v;
  out.key = b.key;
  return out;
}
std::vector<Point2D> geometric_transform(
    const std::vector<Point2D>& points,
    double                      scale,
    double                      angle,
    Point2D                     translation) {
  const auto                  c = cloud(points);
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_geometric_transform(c.data(), c.size(), scale, angle,
                                                     {translation.x, translation.y}, &p));
  base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<Point2D>                      out;
  out.reserve(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
namespace detail {
bool gh_frame_coord(const Point2D& p, const Point2D& b0, const Point2D& b1, double& u, double& v) {
  const auto f = geometric_hash_frame(p, b0, b1);
  if (!f.valid)
    return false;
  u = f.u;
  v = f.v;
  return true;
}
std::uint64_t gh_bin_key(double u, double v, double quant) {
  return geometric_hash_bin(u, v, quant).key;
}
} // namespace detail
} // namespace datamunge::geometry
