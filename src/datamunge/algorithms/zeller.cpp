/// @file zeller.cpp
/// @brief C++ wrappers over the C calendar API (datamunge/algorithms/zeller.h); DataFrame
///        assembly stays here.
#include <array>
#include <cstdint>
#include <datamunge/algorithms/zeller.h>
#include <datamunge/algorithms/zeller.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <vector>

namespace datamunge::algorithms {
int gregorian_month_days(int year, int month) {
  int out = 0;
  base::check(datamunge_algorithms_gregorian_month_days(year, month, &out));
  return out;
}
int zeller_gregorian(int year, int month, int day) {
  int out = 0;
  base::check(datamunge_algorithms_zeller_gregorian(year, month, day, &out));
  return out;
}
std::string zeller_day_name(int h) { return datamunge_algorithms_zeller_day_name(h); }
dstruct::DataFrame zeller_terms(int year, int month, int day) {
  std::array<std::int64_t, DATAMUNGE_ALGORITHMS_ZELLER_TERM_COUNT> terms{};
  base::check(datamunge_algorithms_zeller_terms(year, month, day, terms.data()));
  std::vector<double>      values(terms.begin(), terms.end());
  std::vector<std::string> names;
  for (std::size_t i = 0; i < terms.size(); ++i)
    names.emplace_back(datamunge_algorithms_zeller_term_name(i));
  dstruct::DataFrame out;
  out.add_column("term", names);
  out.add_column("value", values);
  return out;
}
dstruct::DataFrame gregorian_month_features(
    const dstruct::DataFrame& frame,
    const std::string&        year_column,
    const std::string&        month_column) {
  for (const char* name :
       {"calendar_days", "weekdays", "weekend_days", "start_weekday_code", "start_weekday"})
    if (frame.has_column(name))
      throw std::invalid_argument("gregorian_month_features: output column already exists");
  const auto&       years  = frame.get_column(year_column);
  const auto&       months = frame.get_column(month_column);
  const std::size_t n      = frame.nrows();
  std::vector<double> lengths(n), weekdays(n), weekends(n), starts(n);
  base::check(datamunge_algorithms_gregorian_month_features(
      years.values().data(), years.validity().data(), months.values().data(),
      months.validity().data(), n, lengths.data(), weekdays.data(), weekends.data(),
      starts.data()));
  std::vector<std::string> names;
  names.reserve(n);
  for (const double h : starts)
    names.emplace_back(datamunge_algorithms_zeller_day_name(static_cast<int>(h)));
  auto out = frame;
  out.add_column("calendar_days", lengths);
  out.add_column("weekdays", weekdays);
  out.add_column("weekend_days", weekends);
  out.add_column("start_weekday_code", starts);
  out.add_column("start_weekday", names);
  return out;
}
dstruct::DataFrame zeller_cycle_counts(int day, int start_year) {
  std::array<double, 7> counts{}, proportions{};
  base::check(
      datamunge_algorithms_zeller_cycle_counts(day, start_year, counts.data(), proportions.data()));
  std::vector<double>      codes, n(counts.begin(), counts.end()),
      p(proportions.begin(), proportions.end());
  std::vector<std::string> names;
  for (int h = 0; h < 7; ++h) {
    codes.push_back(h);
    names.emplace_back(datamunge_algorithms_zeller_day_name(h));
  }
  dstruct::DataFrame out;
  out.add_column("weekday_code", codes);
  out.add_column("weekday", names);
  out.add_column("count", n);
  out.add_column("proportion", p);
  return out;
}
} // namespace datamunge::algorithms
