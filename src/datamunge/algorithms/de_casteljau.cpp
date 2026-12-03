/// @file de_casteljau.cpp
/// @brief C++ API over the C de Casteljau kernels (datamunge/algorithms/de_casteljau.h).
#include <datamunge/algorithms/de_casteljau.h>
#include <datamunge/algorithms/de_casteljau.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief C copy of C++ points.
/// @param v The points.
/// @return The C points.
std::vector<datamunge_algorithms_PlanarPoint> view(const std::vector<PlanarPoint>& v) {
  std::vector<datamunge_algorithms_PlanarPoint> c;c.reserve(v.size());
  for(const auto& p:v) c.push_back({p.x,p.y});
  return c;
}
/// @brief Converts C points.
/// @param p The points.
/// @param n Their number.
/// @return The C++ points.
std::vector<PlanarPoint> convert(const datamunge_algorithms_PlanarPoint* p,std::size_t n) {
  std::vector<PlanarPoint> out;out.reserve(n);
  for(std::size_t i=0;i<n;++i) out.push_back({p[i].x,p[i].y});
  return out;
}
/// @brief Converts a C shape.
/// @param s The C shape.
/// @return The C++ shape.
DeCasteljauShape convert(const datamunge_algorithms_DeCasteljauShape& s) {
  return {s.control_points,s.stored_points,s.point_blends,s.coordinate_blends};
}
} // namespace
DeCasteljauShape de_casteljau_shape(std::size_t control_points) {
  datamunge_algorithms_DeCasteljauShape s{};
  base::check(datamunge_algorithms_de_casteljau_shape(control_points,&s));
  return convert(s);
}
PlanarPoint de_casteljau(const std::vector<PlanarPoint>& control,double t) {
  const auto c=view(control);datamunge_algorithms_PlanarPoint p{};
  base::check(datamunge_algorithms_de_casteljau(c.data(),c.size(),t,&p));
  return {p.x,p.y};
}
DeCasteljauTrace de_casteljau_trace(const std::vector<PlanarPoint>& control,double t,std::size_t max_points) {
  const auto c=view(control);datamunge_algorithms_DeCasteljauTrace r{};
  base::check(datamunge_algorithms_de_casteljau_trace(c.data(),c.size(),t,max_points,&r));
  struct Owner {datamunge_algorithms_DeCasteljauTrace* p;~Owner(){datamunge_algorithms_DeCasteljauTrace_free(p);}} owner{&r};
  DeCasteljauTrace out;out.parameter=r.parameter;out.point={r.point.x,r.point.y};out.shape=convert(r.shape);
  out.levels.reserve(r.level_count);
  for(std::size_t k=0;k<r.level_count;++k)
    out.levels.push_back(convert(r.points+r.level_offsets[k],r.level_offsets[k+1]-r.level_offsets[k]));
  out.point_blends=r.point_blends;
  return out;
}
BezierSubdivision de_casteljau_subdivide(const std::vector<PlanarPoint>& control,double t,std::size_t max_points) {
  const auto c=view(control);datamunge_algorithms_BezierSubdivision r{};
  base::check(datamunge_algorithms_de_casteljau_subdivide(c.data(),c.size(),t,max_points,&r));
  struct Owner {datamunge_algorithms_BezierSubdivision* p;~Owner(){datamunge_algorithms_BezierSubdivision_free(p);}} owner{&r};
  BezierSubdivision out;out.parameter=r.parameter;out.left=convert(r.left,r.count);out.right=convert(r.right,r.count);
  out.point_blends=r.point_blends;
  return out;
}
std::vector<PlanarPoint> de_casteljau_sample(const std::vector<PlanarPoint>& control,std::size_t segments,double first,double last,std::size_t max_points,std::size_t max_blends) {
  const auto c=view(control);datamunge_algorithms_PlanarPoint* p=nullptr;std::size_t n=0;
  base::check(datamunge_algorithms_de_casteljau_sample(c.data(),c.size(),segments,first,last,max_points,max_blends,&p,&n));
  base::CBuffer<datamunge_algorithms_PlanarPoint> owned(p);
  return convert(p,n);
}
} // namespace datamunge::algorithms
