/// @file doomsday.cpp
/// @brief C++ wrappers over the C Doomsday API (datamunge/algorithms/doomsday.h).
#include <datamunge/algorithms/doomsday.h>
#include <datamunge/algorithms/doomsday.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts C year terms to the C++ struct.
DoomsdayYear to_cpp(const datamunge_algorithms_DoomsdayYear& c) {
  DoomsdayYear t;
  t.year = c.year;
  t.century = c.century;
  t.century_mod4 = c.century_mod4;
  t.century_anchor = c.century_anchor;
  t.year_in_century = c.year_in_century;
  t.leap_quarters = c.leap_quarters;
  t.dozens = c.dozens;
  t.dozen_remainder = c.dozen_remainder;
  t.dozen_quarters = c.dozen_quarters;
  t.doomsday = c.doomsday;
  t.leap = c.leap;
  return t;
}
} // namespace
bool doomsday_is_leap(int year) { return datamunge_algorithms_doomsday_is_leap(year); }
DoomsdayYear doomsday_year_trace(int year) { return to_cpp(datamunge_algorithms_doomsday_year_trace(year)); }
int doomsday_of_year(int year) { return datamunge_algorithms_doomsday_of_year(year); }
DoomsdayTrace doomsday_date_trace(int year, int month, int day) {
  datamunge_algorithms_DoomsdayTrace c{};
  base::check(datamunge_algorithms_doomsday_date_trace(year, month, day, &c));
  DoomsdayTrace t;
  t.year = to_cpp(c.year);
  t.month = c.month;
  t.day = c.day;
  t.reference_day = c.reference_day;
  t.offset = c.offset;
  t.weekday = c.weekday;
  return t;
}
int doomsday_weekday(int year, int month, int day) {
  int out = 0;
  base::check(datamunge_algorithms_doomsday_weekday(year, month, day, &out));
  return out;
}
std::string doomsday_day_name(int w) { return datamunge_algorithms_doomsday_day_name(w); }
std::array<DoomsdayAnchor, 12> doomsday_month_anchors(int year) {
  datamunge_algorithms_DoomsdayAnchor c[12];
  datamunge_algorithms_doomsday_month_anchors(year, c);
  std::array<DoomsdayAnchor, 12> result{};
  for (int i = 0; i < 12; ++i) result[i] = {c[i].month, c[i].day, c[i].day_of_year, c[i].weekday};
  return result;
}
} // namespace datamunge::algorithms
