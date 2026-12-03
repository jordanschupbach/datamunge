/// @file jump_and_walk.cpp
/// @brief Triangulation locator (wrapper over datamunge/geometry/jump_and_walk.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/jump_and_walk.h>
#include <datamunge/geometry/jump_and_walk.hpp>
namespace datamunge::geometry {
/// @brief Layout views and the neighbour trampoline.
namespace jw_detail {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
static_assert(sizeof(Triangle) == sizeof(datamunge_geometry_Triangle));
/// @brief C view of the borrowed points.
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}
/// @brief C view of the borrowed faces.
const datamunge_geometry_Triangle* ctris(const std::vector<Triangle>& t) {
  return reinterpret_cast<const datamunge_geometry_Triangle*>(t.data());
}
/// @brief Neighbour callback answering through TriangulationLocator::neighbor() (the public map).
datamunge_status neighbor(void* user, std::size_t u, std::size_t v, int from, int* out) {
  const auto* self = static_cast<const TriangulationLocator*>(user);
  return base::guard([&] { *out = self->neighbor(u, v, from); });
}
} // namespace jw_detail
TriangulationLocator::TriangulationLocator(
    const std::vector<Point2D>&  pts,
    const std::vector<Triangle>& ts,
    std::size_t                  max_records)
    : points(&pts), tris(&ts) {
  datamunge_geometry_LocatorTable table{};
  base::check(datamunge_geometry_locator_build(jw_detail::cpoints(pts), pts.size(), jw_detail::ctris(ts), ts.size(),
                                               max_records, &table));
  const base::Handle<datamunge_geometry_LocatorTable, datamunge_geometry_LocatorTable_free> owned(&table);
  across.reserve(3 * ts.size());
  for (std::size_t i = 0; i < table.edge_count; ++i)
    across.emplace(table.edges[i].key, std::array<int, 2>{table.edges[i].faces[0], table.edges[i].faces[1]});
  max_abs_ = table.max_abs;
}
int TriangulationLocator::neighbor(std::size_t u, std::size_t v, int from) const {
  if (from < 0 || std::size_t(from) >= tris->size())
    throw std::invalid_argument("locator from face");
  std::uint64_t code = 0;
  base::check(datamunge_geometry_locator_edge_key(u, v, &code));
  const auto it = across.find(code);
  if (it == across.end())
    return -1;
  int out = -1;
  base::check(datamunge_geometry_locator_other_face(it->second.data(), tris->size(), from, &out));
  return out;
}
LocateTrace TriangulationLocator::execute(
    const Point2D& q,
    std::uint64_t  seed,
    LocateOptions  options,
    bool           record) const {
  datamunge_geometry_LocateTrace c{};
  base::check(datamunge_geometry_locator_execute(
      jw_detail::cpoints(*points), jw_detail::ctris(*tris), tris->size(), max_abs_, {q.x, q.y}, seed,
      {options.max_steps, options.max_events}, record ? 1 : 0, jw_detail::neighbor,
      const_cast<TriangulationLocator*>(this), &c));
  const base::Handle<datamunge_geometry_LocateTrace, datamunge_geometry_LocateTrace_free> owned(&c);
  LocateTrace out;
  auto&       a = out.analysis;
  a.query          = {c.analysis.query.x, c.analysis.query.y};
  a.seed           = c.analysis.seed;
  a.start_triangle = c.analysis.start_triangle;
  a.triangle       = c.analysis.triangle;
  a.stop           = static_cast<LocateStop>(c.analysis.stop);
  a.work           = {c.analysis.work.samples,          c.analysis.work.steps,     c.analysis.work.edge_tests,
                      c.analysis.work.neighbor_lookups, c.analysis.work.crossings, c.analysis.work.random_draws};
  if (record) {
    out.points    = *points;
    out.triangles = *tris;
  }
  out.samples.reserve(c.sample_count);
  for (std::size_t i = 0; i < c.sample_count; ++i)
    out.samples.push_back({c.samples[i].triangle, c.samples[i].score, c.samples[i].best_triangle, c.samples[i].best_score});
  out.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) out.steps.push_back({c.steps[i].triangle, c.steps[i].first_edge});
  out.tests.reserve(c.test_count);
  for (std::size_t i = 0; i < c.test_count; ++i) {
    const auto& t = c.tests[i];
    out.tests.push_back({t.step, t.triangle, t.edge, t.u, t.v, t.sign, t.neighbor});
  }
  return out;
}
LocateAnalysis TriangulationLocator::analyze(const Point2D& q, std::uint64_t seed, LocateOptions o)
    const {
  return execute(q, seed, o, false).analysis;
}
LocateTrace TriangulationLocator::trace(const Point2D& q, std::uint64_t seed, LocateOptions o)
    const {
  return execute(q, seed, o, true);
}
int TriangulationLocator::locate(const Point2D& q, std::uint64_t seed) const {
  const auto a = analyze(q, seed);
  if (a.stop == LocateStop::StepLimit)
    throw std::runtime_error("locator walk step limit");
  return a.triangle;
}
int locate_triangle(
    const std::vector<Point2D>&  points,
    const std::vector<Triangle>& tris,
    const Point2D&               q,
    std::uint64_t                seed) {
  return TriangulationLocator(points, tris).locate(q, seed);
}
} // namespace datamunge::geometry
