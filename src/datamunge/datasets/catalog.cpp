/// @file catalog.cpp
/// @brief The built-in and downloaded dataset accessors, load(), catalog() and to_dataframe().

#include <datamunge/datasets/datasets.hpp>
#include <datamunge/base/bridge.hpp>

#include "catalog.h"
#include "embedded_csv.hpp"
#include "uci_sources.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace datamunge::datasets {

dstruct::DataFrame wine() { return parse_csv(detail::wine_csv()); }
dstruct::DataFrame titanic() { return parse_csv(detail::titanic_csv()); }
dstruct::DataFrame eight_schools() { return parse_csv(detail::eight_schools_csv()); }
dstruct::DataFrame orthodont() { return parse_csv(detail::orthodont_csv()); }
dstruct::DataFrame faithful() { return parse_csv(detail::faithful_csv()); }
dstruct::DataFrame misra1a() { return parse_csv(detail::misra1a_csv()); }
dstruct::DataFrame mtcars() { return parse_csv(detail::mtcars_csv()); }
dstruct::DataFrame airquality() { return parse_csv(detail::airquality_csv()); }
dstruct::DataFrame air_passengers() { return parse_csv(detail::air_passengers_csv()); }
dstruct::DataFrame breast_cancer() { return parse_csv(detail::breast_cancer_csv()); }
dstruct::DataFrame diabetes() { return parse_csv(detail::diabetes_csv()); }
dstruct::DataFrame digits() { return parse_csv(detail::digits_csv()); }
dstruct::DataFrame volcano() { return parse_csv(detail::volcano_csv()); }

dstruct::DataFrame diamonds() { return read_csv(fetch("diamonds")); }
dstruct::DataFrame california_housing() { return read_csv(fetch("california_housing")); }

dstruct::DataFrame sudoku() {
  const std::filesystem::path dir = fetch("sudoku");
  std::vector<std::string> collection, puzzles;
  std::vector<double> ids, givens;
  std::size_t count;
  const auto* sources = datamunge_datasets_sudoku_collections(&count);
  for (const auto& source : std::span(sources, count)) {
    const auto path = dir / (std::string(source.name) + ".txt");
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read sudoku collection " + path.string());
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<datamunge_datasets_SudokuPuzzle> grids(source.count);
    base::check(datamunge_datasets_sudoku_parse(base::text(bytes), source, grids.data()));
    for (std::size_t row = 0; row < grids.size(); ++row) {
      collection.emplace_back(source.name);
      ids.push_back(static_cast<double>(row + 1));
      puzzles.emplace_back(grids[row].grid);
      givens.push_back(static_cast<double>(grids[row].givens));
    }
  }
  dstruct::DataFrame frame;
  frame.add_column("collection", collection);
  frame.add_column("id", ids);
  frame.add_column("puzzle", puzzles);
  frame.add_column("givens", givens);
  return frame;
}

dstruct::DataFrame load(const std::string& name) {
  if (const auto* source = detail::find_uci(name)) {
    CsvOptions options;
    options.na_values = {""};
    if (*source->missing) options.na_values.emplace_back(source->missing);
    auto frame = read_csv(fetch(name), options);
    if (frame.nrows() != source->rows || frame.ncols() != source->columns)
      throw std::runtime_error("UCI table shape differs from the catalogue: " + detail::uci_name(*source));
    return frame;
  }
  const auto* entry = datamunge_datasets_catalog_find(datamunge_text_n(name.data(), name.size()));
  if (!entry)
    throw std::invalid_argument("unknown dataset \"" + name + "\"; see datasets::catalog() for the list");
  if (entry->csv) {
    CsvOptions options;
    std::string_view columns = entry->string_columns;
    while (!columns.empty()) {
      const auto separator = columns.find('|');
      options.string_columns.emplace_back(columns.substr(0, separator));
      if (separator == std::string_view::npos) break;
      columns.remove_prefix(separator + 1);
    }
    return parse_csv(detail::copy_csv(entry->csv()), options);
  }
  if (std::string_view(entry->storage) == "graph")
    throw std::invalid_argument("karate_club is a graph dataset; read it with datasets::karate_club()");
  const std::string_view key = entry->name;
  if (key == "iris") return iris();
  if (key == "penguins") return penguins();
  if (key == "tooth_growth") return tooth_growth();
  if (key == "diamonds") return diamonds();
  if (key == "california_housing") return california_housing();
  if (key == "sudoku") return sudoku();
  const std::string id(key);
  throw std::invalid_argument("\"" + id + "\" is an image dataset; read it in batches with ImageLoader(\"" +
                              id + "\")");
}

dstruct::DataFrame to_dataframe(const ImageBatch& batch) {
  const int n = batch.size();
  const int f = batch.features();
  dstruct::DataFrame frame;
  std::vector<double> column(static_cast<std::size_t>(n));
  for (int j = 0; j < f; ++j) {
    base::check(datamunge_datasets_image_batch_column(
        base::cview(batch.pixels), static_cast<std::size_t>(f), static_cast<std::size_t>(j), base::view(column)));
    frame.add_column("pixel_" + std::to_string(j), column);
  }
  frame.add_column("label", std::vector<double>(batch.labels.begin(), batch.labels.end()));
  frame.add_column("index", std::vector<double>(batch.indices.begin(), batch.indices.end()));
  return frame;
}

dstruct::DataFrame catalog() {
  std::vector<std::string> names, storage, descriptions;
  std::vector<double> rows, columns, sizes;
  std::size_t count;
  const auto* entries = datamunge_datasets_catalog_entries(&count);
  for (const auto& e : std::span(entries, count)) {
    names.emplace_back(e.name);
    rows.push_back(e.rows);
    columns.push_back(e.columns);
    storage.emplace_back(e.storage);
    sizes.push_back(e.size_mb);
    descriptions.emplace_back(e.description);
  }
  for (const auto& source : detail::uci_sources()) {
    names.push_back(detail::uci_name(source));
    rows.push_back(static_cast<double>(source.rows));
    columns.push_back(static_cast<double>(source.columns));
    storage.emplace_back("download");
    sizes.push_back(static_cast<double>(source.bytes) / 1000000.0);
    descriptions.emplace_back(source.title);
  }
  dstruct::DataFrame frame;
  frame.add_column("name", names);
  frame.add_column("rows", rows);
  frame.add_column("columns", columns);
  frame.add_column("storage", storage);
  frame.add_column("size_mb", sizes);
  frame.add_column("description", descriptions);
  return frame.arrange({"name"});
}

} // namespace datamunge::datasets
