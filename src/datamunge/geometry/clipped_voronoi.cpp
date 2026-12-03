/// @file clipped_voronoi.cpp
/// @brief C++ API over the C clipped Voronoi cells (datamunge/geometry/clipped_voronoi.h).
#include <datamunge/geometry/clipped_voronoi.h>
#include <datamunge/geometry/clipped_voronoi.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <type_traits>

namespace datamunge::geometry {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);

namespace {
/// @brief C points of a C++ point list (layout-identical).
const datamunge_geometry_Point2D* c(const std::vector<Point2D>& v) noexcept {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(v.data());
}
/// @brief C++ points of a C pool range.
std::vector<Point2D> points(const datamunge_geometry_Point2D* p, std::size_t first, std::size_t count) {
  const auto* begin = reinterpret_cast<const Point2D*>(p) + first;
  return count ? std::vector<Point2D>(begin, begin + count) : std::vector<Point2D>{};
}
} // namespace

ClippedVoronoi clipped_voronoi(const std::vector<Point2D>& sites, VoronoiBox box, std::size_t max_records) {
  datamunge_geometry_ClippedVoronoi v{};
  base::check(datamunge_geometry_clipped_voronoi(c(sites), sites.size(), {box.xmin, box.xmax, box.ymin, box.ymax},
                                                 max_records, &v));
  struct Owner {
    datamunge_geometry_ClippedVoronoi* p;
    ~Owner() { datamunge_geometry_ClippedVoronoi_free(p); }
  } owner{&v};
  ClippedVoronoi r;
  r.sites = sites;
  r.box = box;
  r.cells.reserve(v.ncells);
  for (std::size_t i = 0; i < v.ncells; ++i)
    r.cells.push_back(points(v.cell_points, v.cell_offsets[i], v.cell_offsets[i + 1] - v.cell_offsets[i]));
  r.steps.reserve(v.nsteps);
  for (std::size_t k = 0; k < v.nsteps; ++k) {
    const auto& s = v.steps[k];
    r.steps.push_back({s.site, s.competitor, points(v.step_points, s.first, s.count)});
  }
  r.halfplanes = v.halfplanes;
  r.edge_tests = v.edge_tests;
  return r;
}

graphics::RPlot clipped_voronoi_plot(const ClippedVoronoi& r) {
  std::vector<Point2D> pool;
  std::vector<std::size_t> offsets{0};
  offsets.reserve(r.cells.size() + 1);
  for (const auto& cell : r.cells) {
    pool.insert(pool.end(), cell.begin(), cell.end());
    offsets.push_back(pool.size());
  }
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_geometry_clipped_voronoi_plot(b.c(), c(r.sites), r.sites.size(),
                                                        {r.box.xmin, r.box.xmax, r.box.ymin, r.box.ymax}, c(pool),
                                                        offsets.data(), r.cells.size()));
  }
  return p;
}

std::vector<Point2D> voronoi_example_sites() {
  datamunge_geometry_Point2D out[24];
  base::check(datamunge_geometry_voronoi_example_sites(out));
  const auto* first = reinterpret_cast<const Point2D*>(out);
  return std::vector<Point2D>(first, first + 24);
}
} // namespace datamunge::geometry
