/// @file crank_nicolson.cpp
/// @brief C++ API over the C Crank-Nicolson heat solver (datamunge/algorithms/crank_nicolson.h).
#include <datamunge/algorithms/crank_nicolson.h>
#include <datamunge/algorithms/crank_nicolson.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
/// @brief Calls the C++ initial profile for the C kernel.
/// @param user The std::function.
/// @param x Coordinate.
/// @param out Receives u0(x).
/// @return DATAMUNGE_OK, or a runtime error carrying a thrown exception.
datamunge_status profile_trampoline(void* user,double x,double* out) {
  return base::guard([&] {*out=(*static_cast<const std::function<double(double)>*>(user))(x);});
}
/// @brief The callback to pass, or null for an empty function.
/// @param u0 The C++ callback.
/// @return The trampoline or null.
datamunge_algorithms_heat_profile_fn callback(const std::function<double(double)>& u0) {
  return u0?profile_trampoline:nullptr;
}
/// @brief Converts a C grid.
/// @param g The C grid.
/// @return The C++ grid.
HeatGrid convert(const datamunge_algorithms_HeatGrid& g) {
  return {g.length,g.diffusivity,g.interior_points,g.dx,g.dt,g.r,g.steps,g.final_time};
}
/// @brief Owns a C trace during conversion.
struct TraceOwner {
  datamunge_algorithms_CrankNicolsonHeatTrace t{};
  ~TraceOwner() {datamunge_algorithms_CrankNicolsonHeatTrace_free(&t);}
};
/// @brief Owns a C sine-mode result during conversion.
struct ModeOwner {
  datamunge_algorithms_HeatSineMode m{};
  ~ModeOwner() {datamunge_algorithms_HeatSineMode_free(&m);}
};
} // namespace

std::vector<double> crank_nicolson_heat(const std::function<double(double)>& u0,double L,double D,int nx,double dt,int nsteps) {
  double* values=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_crank_nicolson_heat(callback(u0),const_cast<std::function<double(double)>*>(&u0),
      L,D,nx,dt,nsteps,&values,&count));
  base::CBuffer<double> owned(values);
  return std::vector<double>(values,values+count);
}
CrankNicolsonHeatTrace crank_nicolson_heat_trace(const std::function<double(double)>& u0,double L,double D,int nx,double dt,int nsteps,std::size_t max_values) {
  TraceOwner owner;
  base::check(datamunge_algorithms_crank_nicolson_heat_trace(callback(u0),
      const_cast<std::function<double(double)>*>(&u0),L,D,nx,dt,nsteps,max_values,&owner.t));
  const auto& t=owner.t;
  const auto n=static_cast<std::size_t>(t.grid.interior_points);
  CrankNicolsonHeatTrace result;
  result.grid=convert(t.grid);
  result.coordinates.assign(t.coordinates,t.coordinates+n+2);
  if(t.pivots) result.pivots.assign(t.pivots,t.pivots+n);
  if(t.multipliers) result.multipliers.assign(t.multipliers,t.multipliers+n);
  result.states.reserve(t.state_count);
  for(std::size_t k=0;k<t.state_count;++k) {
    const auto& s=t.states[k];
    HeatStep step;
    step.index=s.index;step.time=s.time;
    step.profile.assign(s.profile,s.profile+n+2);
    if(s.rhs) step.rhs.assign(s.rhs,s.rhs+n);
    step.rms=s.rms;step.max_abs=s.max_abs;step.scaled_residual=s.scaled_residual;
    result.states.push_back(std::move(step));
  }
  result.factorizations=t.factorizations;result.solves=t.solves;result.rhs_entries=t.rhs_entries;
  return result;
}
HeatSineMode heat_sine_mode(double L,double D,int nx,int mode,double dt,int nsteps) {
  ModeOwner owner;
  base::check(datamunge_algorithms_heat_sine_mode(L,D,nx,mode,dt,nsteps,&owner.m));
  const auto& m=owner.m;
  HeatSineMode result;
  result.grid=convert(m.grid);result.mode=m.mode;result.eigenvalue=m.eigenvalue;result.amplification=m.amplification;
  result.coordinates.assign(m.coordinates,m.coordinates+m.size);
  result.initial.assign(m.initial,m.initial+m.size);
  result.continuous.assign(m.continuous,m.continuous+m.size);
  result.semidiscrete.assign(m.semidiscrete,m.semidiscrete+m.size);
  result.discrete.assign(m.discrete,m.discrete+m.size);
  return result;
}
double heat_profile_error(const std::vector<double>& actual,const std::vector<double>& reference) {
  double out=0;
  base::check(datamunge_algorithms_heat_profile_error(actual.data(),actual.size(),reference.data(),reference.size(),&out));
  return out;
}
} // namespace datamunge::algorithms
