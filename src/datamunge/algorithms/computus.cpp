/// @file computus.cpp
/// @brief C++ API over the C Gregorian computus (datamunge/algorithms/computus.h).
#include <datamunge/algorithms/computus.h>
#include <datamunge/algorithms/computus.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies a C date.
/// @param d C date.
/// @return C++ date.
EasterDate convert(const datamunge_algorithms_EasterDate& d) {return {d.month,d.day};}
} // namespace

EasterDate computus_gregorian(int year) {
  datamunge_algorithms_EasterDate out{};base::check(datamunge_algorithms_computus_gregorian(year,&out));return convert(out);
}

ComputusGregorianTrace computus_gregorian_trace(int year) {
  datamunge_algorithms_ComputusGregorianTrace t{};base::check(datamunge_algorithms_computus_gregorian_trace(year,&t));
  ComputusGregorianTrace out;
  out.year=t.year;out.a=t.a;out.b=t.b;out.c=t.c;out.d=t.d;out.e=t.e;out.f=t.f;out.g=t.g;out.h=t.h;out.i=t.i;out.k=t.k;
  out.l=t.l;out.m=t.m;out.encoding=t.encoding;out.uncorrected_march_day=t.uncorrected_march_day;
  out.march_day=t.march_day;out.date=convert(t.date);
  return out;
}

EasterRangeSummary computus_gregorian_summary(int first_year,int last_year,std::size_t max_years) {
  datamunge_algorithms_EasterRangeSummary s{};
  base::check(datamunge_algorithms_computus_gregorian_summary(first_year,last_year,max_years,&s));
  EasterRangeSummary out;
  out.first_year=s.first_year;out.last_year=s.last_year;out.year_count=s.year_count;
  for(std::size_t i=0;i<out.date_counts.size();++i)out.date_counts[i]=s.date_counts[i];
  out.corrected_years=s.corrected_years;out.earliest_year=s.earliest_year;out.latest_year=s.latest_year;
  out.earliest=convert(s.earliest);out.latest=convert(s.latest);out.spread_days=s.spread_days;
  return out;
}
} // namespace datamunge::algorithms
