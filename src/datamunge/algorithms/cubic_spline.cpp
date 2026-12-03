/// @file cubic_spline.cpp
/// @brief C++ API over the C natural cubic spline (datamunge/algorithms/cubic_spline.h).
#include <datamunge/algorithms/cubic_spline.h>
#include <datamunge/algorithms/cubic_spline.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>

namespace datamunge::algorithms {
namespace {
/// @brief Views a C++ model as a C model (no copy).
/// @param s The model.
/// @return The view; the C code only reads it.
datamunge_algorithms_CubicSpline view(const CubicSpline& s) {
  auto p=[](const std::vector<double>& v) {return const_cast<double*>(v.data());};
  return {p(s.xs),s.xs.size(),p(s.a),s.a.size(),p(s.b),s.b.size(),p(s.c),s.c.size(),p(s.d),s.d.size()};
}
/// @brief Copies a C array.
/// @param p Data.
/// @param n Count.
/// @return Owned vector.
std::vector<double> copy(const double* p,std::size_t n) {return n?std::vector<double>(p,p+n):std::vector<double>{};}
/// @brief Copies a library-owned C model.
/// @param s The C model.
/// @return The C++ model.
CubicSpline convert(const datamunge_algorithms_CubicSpline& s) {
  CubicSpline r;
  r.xs=copy(s.xs,s.xs_size);r.a=copy(s.a,s.a_size);r.b=copy(s.b,s.b_size);r.c=copy(s.c,s.c_size);r.d=copy(s.d,s.d_size);
  return r;
}
/// @brief Calls a C++ scalar function for the C census.
/// @param user The std::function.
/// @param x Query.
/// @param out Receives f(x).
/// @return DATAMUNGE_OK, or a runtime error carrying a thrown exception.
datamunge_status function_trampoline(void* user,double x,double* out) {
  return base::guard([&] {*out=(*static_cast<const std::function<double(double)>*>(user))(x);});
}
} // namespace

CubicSpline natural_cubic_spline(const std::vector<double>& xs,const std::vector<double>& ys) {
  datamunge_algorithms_CubicSpline s{};
  base::check(datamunge_algorithms_natural_cubic_spline(xs.data(),xs.size(),ys.data(),ys.size(),&s));
  struct Owner {datamunge_algorithms_CubicSpline* p;~Owner(){datamunge_algorithms_CubicSpline_free(p);}} owner{&s};
  return convert(s);
}
NaturalCubicSplineTrace natural_cubic_spline_trace(const std::vector<double>& xs,const std::vector<double>& ys,std::size_t max_knots) {
  datamunge_algorithms_NaturalCubicSplineTrace t{};
  base::check(datamunge_algorithms_natural_cubic_spline_trace(xs.data(),xs.size(),ys.data(),ys.size(),max_knots,&t));
  struct Owner {datamunge_algorithms_NaturalCubicSplineTrace* p;~Owner(){datamunge_algorithms_NaturalCubicSplineTrace_free(p);}} owner{&t};
  NaturalCubicSplineTrace r;
  r.spline=convert(t.spline);
  r.widths=copy(t.widths,t.interval_count);r.secants=copy(t.secants,t.interval_count);
  r.moments=copy(t.moments,t.spline.xs_size);
  const auto k=t.system_size;
  r.lower=copy(t.lower,k);r.diagonal=copy(t.diagonal,k);r.upper=copy(t.upper,k);r.rhs=copy(t.rhs,k);
  r.multipliers=copy(t.multipliers,k);r.pivots=copy(t.pivots,k);r.reduced_rhs=copy(t.reduced_rhs,k);
  r.eliminations=t.eliminations;r.back_substitutions=t.back_substitutions;r.coefficient_intervals=t.coefficient_intervals;
  return r;
}
double cubic_spline_eval(const CubicSpline& spline,double x) {
  const auto v=view(spline);double out=0;
  base::check(datamunge_algorithms_cubic_spline_eval(&v,x,&out));
  return out;
}
PreparedCubicSpline::PreparedCubicSpline(CubicSpline spline):model_(std::move(spline)) {
  const auto v=view(model_);
  base::check(datamunge_algorithms_cubic_spline_validate(&v));
}
double PreparedCubicSpline::evaluate(double x,unsigned derivative) const {
  const auto v=view(model_);double out=0;
  base::check(datamunge_algorithms_cubic_spline_evaluate(&v,x,derivative,&out));
  return out;
}
std::vector<double> PreparedCubicSpline::evaluate(const std::vector<double>& queries,unsigned derivative) const {
  const auto v=view(model_);std::vector<double> result(queries.size());
  base::check(datamunge_algorithms_cubic_spline_evaluate_many(&v,queries.data(),queries.size(),derivative,result.data()));
  return result;
}
InterpolationErrorScan interpolation_error_scan(const std::function<double(double)>& model,const std::function<double(double)>& reference,const std::vector<double>& queries,std::size_t max_queries) {
  datamunge_algorithms_InterpolationErrorScan s{};
  base::check(datamunge_algorithms_interpolation_error_scan(model?function_trampoline:nullptr,
      const_cast<std::function<double(double)>*>(&model),reference?function_trampoline:nullptr,
      const_cast<std::function<double(double)>*>(&reference),queries.data(),queries.size(),max_queries,&s));
  struct Owner {datamunge_algorithms_InterpolationErrorScan* p;~Owner(){datamunge_algorithms_InterpolationErrorScan_free(p);}} owner{&s};
  InterpolationErrorScan r;
  r.queries=copy(s.queries,s.size);r.predictions=copy(s.predictions,s.size);r.references=copy(s.references,s.size);
  r.absolute_errors=copy(s.absolute_errors,s.size);r.has_samples=s.has_samples;r.max_abs_error=s.max_abs_error;
  r.rms_error=s.rms_error;r.worst_index=s.worst_index;
  return r;
}
} // namespace datamunge::algorithms
