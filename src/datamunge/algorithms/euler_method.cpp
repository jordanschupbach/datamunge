/// @file euler_method.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/euler_method.h).
#include <datamunge/algorithms/euler_method.h>
#include <datamunge/algorithms/euler_method.hpp>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
#include <stdexcept>
#include <utility>
namespace datamunge::algorithms {
/// @brief Helpers for euler_method.cpp.
namespace {
/// @brief Calls the borrowed OdeSystem from C, checking the derivative dimension.
/// @param t Time.
/// @param y State of @p dim values.
/// @param dim State dimension.
/// @param dydt Receives the derivative.
/// @param user The OdeSystem.
/// @return The callback status.
datamunge_status rhs(double t,const double* y,std::size_t dim,double* dydt,void* user) {
  return base::guard([&] {
    const auto derivative=(*static_cast<const OdeSystem*>(user))(t,std::vector<double>(y,y+dim));
    if(derivative.size()!=dim)throw std::invalid_argument("Euler derivative dimension mismatch");
    std::copy(derivative.begin(),derivative.end(),dydt);
  });
}
/// @brief The C callback for @p f (null for an empty function).
/// @param f Borrowed callback.
/// @return Trampoline or null.
datamunge_algorithms_OdeSystem cfn(const OdeSystem& f) {return f?rhs:nullptr;}
/// @brief The callback as C user data.
/// @param f Borrowed callback.
/// @return Opaque pointer.
void* cuser(const OdeSystem& f) {return const_cast<void*>(static_cast<const void*>(&f));}
/// @brief Rows of a row-major C buffer.
/// @param p Borrowed values.
/// @param rows Row count.
/// @param cols Row width.
/// @return Owned rows.
std::vector<std::vector<double>> rows(const double* p,std::size_t rows,std::size_t cols) {
  std::vector<std::vector<double>> out;out.reserve(rows);
  for(std::size_t i=0;i<rows;++i)out.emplace_back(p+i*cols,p+(i+1)*cols);
  return out;
}
/// @brief Converts a C outcome.
/// @param c Borrowed C outcome.
/// @return Owned C++ outcome.
EulerOutcome convert(const datamunge_algorithms_EulerOutcome& c) {
  EulerOutcome out;
  out.solution.t.assign(c.solution.t,c.solution.t+c.solution.count);
  out.solution.y=rows(c.solution.y,c.solution.count,c.solution.dim);
  out.step_size=c.step_size;out.work={c.work.rhs_calls,c.work.steps,c.work.scalar_updates};
  return out;
}
} // namespace
std::size_t euler_trace_size(std::size_t dimension,int steps) {
  std::size_t out=0;base::check(datamunge_algorithms_euler_trace_size(dimension,steps,&out));return out;
}
EulerOutcome euler_method_work(const OdeSystem& f,const std::vector<double>& y0,double t0,double t1,int steps) {
  struct Owner {
    datamunge_algorithms_EulerOutcome c{};
    ~Owner() {datamunge_algorithms_EulerOutcome_free(&c);}
  } owner;
  base::check(datamunge_algorithms_euler_method_work(cfn(f),cuser(f),y0.data(),y0.size(),t0,t1,steps,&owner.c));
  return convert(owner.c);
}
OdeSolution euler_method(const OdeSystem& f,std::vector<double> y0,double t0,double t1,int steps) {return euler_method_work(f,y0,t0,t1,steps).solution;}
EulerTrace euler_method_trace(const OdeSystem& f,const std::vector<double>& y0,double t0,double t1,int steps,std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_EulerTrace c{};
    ~Owner() {datamunge_algorithms_EulerTrace_free(&c);}
  } owner;
  base::check(datamunge_algorithms_euler_method_trace(cfn(f),cuser(f),y0.data(),y0.size(),t0,t1,steps,max_entries,&owner.c));
  EulerTrace out;
  out.outcome=convert(owner.c.outcome);
  out.derivatives=rows(owner.c.derivatives,owner.c.derivative_count,owner.c.outcome.solution.dim);
  out.captured_entries=owner.c.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
