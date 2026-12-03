/// @file dda_line.cpp
/// @brief C++ API over the C DDA kernels (datamunge/algorithms/dda_line.h).
#include <datamunge/algorithms/dda_line.h>
#include <datamunge/algorithms/dda_line.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts library-allocated C points and releases them.
/// @param p The points.
/// @param n Their number.
/// @return The C++ points.
std::vector<DDAPoint> take(datamunge_algorithms_DdaPoint* p,std::size_t n) {
  base::CBuffer<datamunge_algorithms_DdaPoint> owned(p);
  std::vector<DDAPoint> out;out.reserve(n);
  for(std::size_t i=0;i<n;++i) out.emplace_back(p[i].x,p[i].y);
  return out;
}
} // namespace
std::uint64_t dda_point_count(int x0,int y0,int x1,int y1) noexcept {return datamunge_algorithms_dda_point_count(x0,y0,x1,y1);}
DDAPoint dda_exact_sample(int x0,int y0,int x1,int y1,std::uint64_t index) {
  datamunge_algorithms_DdaPoint p{};
  base::check(datamunge_algorithms_dda_exact_sample(x0,y0,x1,y1,index,&p));
  return {p.x,p.y};
}
std::vector<DDAPoint> dda_line(int x0,int y0,int x1,int y1) {
  datamunge_algorithms_DdaPoint* p=nullptr;std::size_t n=0;
  base::check(datamunge_algorithms_dda_line(x0,y0,x1,y1,&p,&n));
  return take(p,n);
}
DdaTrace dda_line_trace(int x0,int y0,int x1,int y1,std::size_t max_points) {
  datamunge_algorithms_DdaTrace c{};
  base::check(datamunge_algorithms_dda_line_trace(x0,y0,x1,y1,max_points,&c));
  struct Owner {datamunge_algorithms_DdaTrace* p;~Owner(){datamunge_algorithms_DdaTrace_free(p);}} owner{&c};
  DdaTrace t;
  t.points.reserve(c.point_count);
  for(std::size_t i=0;i<c.point_count;++i) t.points.emplace_back(c.points[i].x,c.points[i].y);
  t.samples.reserve(c.sample_count);
  for(std::size_t i=0;i<c.sample_count;++i) {
    const auto& s=c.samples[i];
    t.samples.push_back({s.index,s.x,s.y,{s.point.x,s.point.y},{s.exact_point.x,s.exact_point.y},s.x_drift,s.y_drift,s.x_error,s.y_error});
  }
  t.dx=c.dx;t.dy=c.dy;t.steps=c.steps;t.x_increment=c.x_increment;t.y_increment=c.y_increment;
  t.coordinate_additions=c.coordinate_additions;t.roundings=c.roundings;t.differing_samples=c.differing_samples;
  t.max_coordinate_error=c.max_coordinate_error;t.max_accumulator_drift=c.max_accumulator_drift;
  return t;
}
std::vector<DDAPoint> dda_line_exact(int x0,int y0,int x1,int y1,std::size_t max_points) {
  datamunge_algorithms_DdaPoint* p=nullptr;std::size_t n=0;
  base::check(datamunge_algorithms_dda_line_exact(x0,y0,x1,y1,max_points,&p,&n));
  return take(p,n);
}
} // namespace datamunge::algorithms
