/// @file penguins.cpp
/// @brief DataFrame adapter for the native Palmer Archipelago penguin columns.
#include <datamunge/datasets/datasets.hpp>
#include <datamunge/datasets/penguins.h>

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::datasets {

/// @brief Converts the native measurement representation to nullable DataFrame cells.
namespace {

/// @brief Copy native measurements and map missing values to DataFrame nulls.
/// @param values Borrowed measurement column.
/// @param count Number of measurements.
/// @return Owning measurements with nulls where the native data holds NaN.
std::vector<std::optional<double>> measurements(const double* values, std::size_t count) {
  std::vector<std::optional<double>> column(count);
  for (std::size_t i = 0; i < count; ++i)
    if (!std::isnan(values[i])) column[i] = values[i];
  return column;
}

} // namespace

dstruct::DataFrame penguins() {
  const auto data = datamunge_datasets_penguins_data();
  std::vector<std::optional<std::string>> sex(data.rows);
  for (std::size_t i = 0; i < data.rows; ++i)
    if (data.sex[i]) sex[i] = data.sex[i];

  dstruct::DataFrame frame;
  frame.add_column("species", std::vector<std::string>(data.species, data.species + data.rows));
  frame.add_column("island", std::vector<std::string>(data.island, data.island + data.rows));
  frame.add_column("bill_length_mm", measurements(data.bill_length, data.rows));
  frame.add_column("bill_depth_mm", measurements(data.bill_depth, data.rows));
  frame.add_column("flipper_length_mm", measurements(data.flipper_length, data.rows));
  frame.add_column("body_mass_g", measurements(data.body_mass, data.rows));
  frame.add_column("sex", std::move(sex));
  frame.add_column("year", std::vector<double>(data.year, data.year + data.rows));
  return frame;
}

} // namespace datamunge::datasets
