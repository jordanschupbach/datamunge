/// @file cohen_sutherland.cpp
/// @brief C++ API over the C Cohen-Sutherland clipper (datamunge/algorithms/cohen_sutherland.h).
#include <datamunge/algorithms/cohen_sutherland.h>
#include <datamunge/algorithms/cohen_sutherland.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies a C segment.
/// @param s C segment.
/// @return C++ segment.
ClippedSegment convert(const datamunge_algorithms_ClippedSegment& s) {return {s.visible,s.x0,s.y0,s.x1,s.y1};}
} // namespace

std::uint8_t cohen_sutherland_outcode(double x,double y,double xmin,double ymin,double xmax,double ymax) {
  std::uint8_t out=0;base::check(datamunge_algorithms_cohen_sutherland_outcode(x,y,xmin,ymin,xmax,ymax,&out));return out;
}

ClippedSegment cohen_sutherland_clip(double x0,double y0,double x1,double y1,double xmin,double ymin,double xmax,double ymax) {
  datamunge_algorithms_ClippedSegment out{};
  base::check(datamunge_algorithms_cohen_sutherland_clip(x0,y0,x1,y1,xmin,ymin,xmax,ymax,&out));
  return convert(out);
}

CohenSutherlandTrace cohen_sutherland_clip_trace(double x0,double y0,double x1,double y1,double xmin,double ymin,double xmax,double ymax) {
  datamunge_algorithms_CohenSutherlandTrace t{};
  base::check(datamunge_algorithms_cohen_sutherland_clip_trace(x0,y0,x1,y1,xmin,ymin,xmax,ymax,&t));
  CohenSutherlandTrace out;
  out.result=convert(t.result);
  out.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& s=t.steps[i];
    out.steps.push_back({s.x0,s.y0,s.x1,s.y1,s.code0,s.code1,static_cast<ClipAction>(s.action),s.replaced_endpoint,
                         s.intersection_x,s.intersection_y,s.new_code});
  }
  out.intersections=t.intersections;out.outcode_evaluations=t.outcode_evaluations;
  out.or_tests=t.or_tests;out.and_tests=t.and_tests;
  return out;
}
} // namespace datamunge::algorithms
