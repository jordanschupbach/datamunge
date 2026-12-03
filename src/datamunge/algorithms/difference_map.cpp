/// @file difference_map.cpp
/// @brief C++ API over the C difference-map kernels (datamunge/algorithms/difference_map.h).
#include <datamunge/algorithms/difference_map.h>
#include <datamunge/algorithms/difference_map.hpp>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
namespace datamunge::algorithms {
namespace {
/// @brief C projection calling a DifferenceProjection.
/// @param user The DifferenceProjection.
/// @param x Input.
/// @param n Dimension.
/// @param out Output buffer of n values.
/// @param out_size Receives the projection's length.
/// @return Callback status.
datamunge_status trampoline(void* user,const double* x,std::size_t n,double* out,std::size_t* out_size) {
  return base::guard([&] {
    const auto r=(*static_cast<const DifferenceProjection*>(user))(std::vector<double>(x,x+n));
    *out_size=r.size();
    if(r.size()==n) std::copy(r.begin(),r.end(),out);
  });
}
/// @brief Copies n doubles.
/// @param p The values.
/// @param n Their number.
/// @return The vector.
std::vector<double> copy(const double* p,std::size_t n) {return n?std::vector<double>(p,p+n):std::vector<double>{};}
/// @brief Converts a C result (not released).
/// @param r The C result.
/// @return The C++ result.
DifferenceMapResult convert(const datamunge_algorithms_DifferenceMapResult& r) {
  DifferenceMapResult out;out.solution=copy(r.solution,r.solution_size);out.iterations=r.iterations;out.residual=r.residual;
  out.converged=r.converged;return out;
}
} // namespace
std::size_t difference_map_history_cost(std::size_t dimension) {
  std::size_t out=0;base::check(datamunge_algorithms_difference_map_history_cost(dimension,&out));return out;
}
namespace difference_map_detail {
DifferenceMapResult run(const DifferenceProjection& a,const DifferenceProjection& b,std::vector<double> x,double beta,int max_iter,double tol,DifferenceMapTrace* trace,std::size_t max_history_entries) {
  const auto fa=a?&trampoline:nullptr;const auto fb=b?&trampoline:nullptr;
  void* ua=const_cast<DifferenceProjection*>(&a);void* ub=const_cast<DifferenceProjection*>(&b);
  if(!trace) {
    datamunge_algorithms_DifferenceMapResult r{};
    base::check(datamunge_algorithms_difference_map(fa,ua,fb,ub,x.data(),x.size(),beta,max_iter,tol,&r));
    struct Owner {datamunge_algorithms_DifferenceMapResult* p;~Owner(){datamunge_algorithms_DifferenceMapResult_free(p);}} owner{&r};
    return convert(r);
  }
  datamunge_algorithms_DifferenceMapTrace t{};
  base::check(datamunge_algorithms_difference_map_trace(fa,ua,fb,ub,x.data(),x.size(),beta,max_iter,tol,max_history_entries,&t));
  struct Owner {datamunge_algorithms_DifferenceMapTrace* p;~Owner(){datamunge_algorithms_DifferenceMapTrace_free(p);}} owner{&t};
  const std::size_t n=t.dimension;
  trace->result=convert(t.result);trace->initial=copy(t.initial,n);trace->final_iterate=copy(t.final_iterate,n);
  trace->steps.reserve(t.step_count);
  for(std::size_t k=0;k<t.step_count;++k) {
    const auto& s=t.steps[k];const double* v=s.vectors;DifferenceMapStep d;
    d.iteration=s.iteration;d.x_before=copy(v,n);d.projection_a=copy(v+n,n);d.projection_b=copy(v+2*n,n);d.f_a=copy(v+3*n,n);
    d.f_b=copy(v+4*n,n);d.estimate_a=copy(v+5*n,n);d.estimate_b=copy(v+6*n,n);d.x_after=copy(v+7*n,n);
    d.step_norm=s.step_norm;d.gap_norm=s.gap_norm;
    trace->steps.push_back(std::move(d));
  }
  trace->work={t.work.projection_a_calls,t.work.projection_b_calls,t.work.coordinate_updates,t.work.history_entries};
  trace->stop=static_cast<DifferenceMapStop>(t.stop);trace->beta=t.beta;trace->tolerance=t.tolerance;
  trace->max_iterations=t.max_iterations;
  return trace->result;
}
} // namespace difference_map_detail
DifferenceMapTrace difference_map_trace(DifferenceProjection a,DifferenceProjection b,std::vector<double> x0,double beta,int max_iter,double tol,std::size_t max_history_entries) {
  DifferenceMapTrace trace;difference_map_detail::run(a,b,std::move(x0),beta,max_iter,tol,&trace,max_history_entries);return trace;
}
std::vector<double> project_affine_hyperplane(const std::vector<double>& point,const std::vector<double>& normal,double offset) {
  std::vector<double> out(point.size());
  base::check(datamunge_algorithms_project_affine_hyperplane(point.data(),point.size(),normal.data(),normal.size(),offset,out.data()));
  return out;
}
std::vector<double> project_finite_set(const std::vector<double>& point,const std::vector<std::vector<double>>& points) {
  std::vector<std::size_t> offsets;offsets.reserve(points.size()+1);offsets.push_back(0);std::vector<double> values;
  for(const auto& p:points) {values.insert(values.end(),p.begin(),p.end());offsets.push_back(values.size());}
  std::size_t best=0;
  base::check(datamunge_algorithms_project_finite_set(point.data(),point.size(),values.data(),offsets.data(),points.size(),&best));
  return points[best];
}
} // namespace datamunge::algorithms
