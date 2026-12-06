/// @file iris.cpp
/// @brief DataFrame adapter for the built-in native Iris columns.
#include <datamunge/datasets/iris.h>

#include <datamunge/datasets/datasets.hpp>

namespace datamunge::datasets {

dstruct::DataFrame iris() {
  const auto               data = datamunge_datasets_iris_data();
  std::vector<std::string> species;
  species.reserve(data.rows);
  for (std::size_t row = 0; row < data.rows; ++row) {
    const auto name = datamunge_datasets_iris_species_name(datamunge_datasets_iris_species(row));
    species.emplace_back(name.data, name.size);
  }

  dstruct::DataFrame frame;
  frame.add_column(
      "Sepal.Length", std::vector<double>(data.sepal_length, data.sepal_length + data.rows));
  frame.add_column(
      "Sepal.Width", std::vector<double>(data.sepal_width, data.sepal_width + data.rows));
  frame.add_column(
      "Petal.Length", std::vector<double>(data.petal_length, data.petal_length + data.rows));
  frame.add_column(
      "Petal.Width", std::vector<double>(data.petal_width, data.petal_width + data.rows));
  frame.add_column("Species", std::move(species));
  return frame;
}

} // namespace datamunge::datasets
