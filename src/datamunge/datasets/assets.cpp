/// @file assets.cpp
/// @brief C++ adapters for native hashing, extraction and verified transfers.
///
/// Needs no third-party libraries: digests use the in-house SHA-256/MD5 and archives the
/// in-house streaming ZIP/tar reader, so these APIs work in every build. Only
/// prepare_example_data() depends on DATAMUNGE_ENABLE_DATA_ASSETS.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/assets.hpp>
#include <stdexcept>

#include "assets_impl.h"
#include "staging.hpp"

namespace datamunge::datasets {
std::string file_digest(const std::string& path, const std::string& algorithm) {
  char digest[65];
  base::check(datamunge_datasets_file_digest(path.c_str(), base::text(algorithm), digest));
  return digest;
}
void fetch_file(
    const std::string& url,
    const std::string& destination,
    const std::string& digest,
    std::uint64_t      bytes,
    const std::string& dataset) {
  base::check(datamunge_datasets_fetch_asset_with_errors(
      url.c_str(), destination.c_str(), base::text(digest), bytes, base::text(dataset),
      nullptr, nullptr, detail::filesystem_error));
}
void extract_archive(
    const std::string&              source,
    const std::string&              directory,
    const std::vector<std::string>& members,
    std::uint64_t                   max_bytes) {
  std::vector<datamunge_text> requested;
  requested.reserve(members.size());
  for (const auto& name : members) requested.push_back(base::text(name));
  base::check(datamunge_datasets_extract_archive_with_errors(
      source.c_str(), directory.c_str(), requested.data(), requested.size(), max_bytes, detail::filesystem_error));
}
#ifndef DATAMUNGE_ENABLE_DATA_ASSETS
std::string prepare_example_data(const std::string&, const std::string&) {
  throw std::runtime_error("native data adapters require DATAMUNGE_ENABLE_DATA_ASSETS=ON");
}
#endif
} // namespace datamunge::datasets
