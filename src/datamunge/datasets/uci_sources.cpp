/// @file uci_sources.cpp
/// @brief UCI table lookup and source attribution.

#include "uci_sources.hpp"

#include <datamunge/datasets/datasets.hpp>

#include <vector>

namespace datamunge::datasets::detail {

std::span<const UciSource> uci_sources() {
  std::size_t count;
  const auto* sources = datamunge_datasets_uci_sources(&count);
  return {sources, count};
}

const UciSource* find_uci(std::string_view name) {
  return datamunge_datasets_find_uci(datamunge_text_n(name.data(), name.size()));
}

std::string uci_name(const UciSource& source) { return source.name; }

std::string uci_url(const UciSource& source) { return source.url; }

} // namespace datamunge::datasets::detail

namespace datamunge::datasets {

dstruct::DataFrame uci_catalog() {
  std::vector<std::string> names, aliases, titles, licenses, dois, creators, urls, hashes, missing;
  std::vector<double> rows, columns, bytes;
  for (const auto& source : detail::uci_sources()) {
    names.push_back(detail::uci_name(source));
    aliases.emplace_back(source.alias);
    titles.emplace_back(source.title);
    rows.push_back(static_cast<double>(source.rows));
    columns.push_back(static_cast<double>(source.columns));
    bytes.push_back(static_cast<double>(source.bytes));
    licenses.emplace_back(source.license);
    dois.emplace_back(source.doi);
    creators.emplace_back(source.creators);
    urls.push_back(detail::uci_url(source));
    hashes.emplace_back(source.sha256);
    missing.emplace_back(source.missing);
  }
  dstruct::DataFrame frame;
  frame.add_column("name", names);
  frame.add_column("alias", aliases);
  frame.add_column("title", titles);
  frame.add_column("rows", rows);
  frame.add_column("columns", columns);
  frame.add_column("bytes", bytes);
  frame.add_column("license", licenses);
  frame.add_column("doi", dois);
  frame.add_column("creators", creators);
  frame.add_column("url", urls);
  frame.add_column("sha256", hashes);
  frame.add_column("missing", missing);
  return frame;
}

} // namespace datamunge::datasets
