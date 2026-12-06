/// @file download.cpp
/// @brief C++ ownership and exception adapters for the native dataset downloader.
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/download.hpp>

#include "download_impl.h"
#include "staging.hpp"

namespace datamunge::datasets {
std::string data_home() {
  char* path = nullptr;
  base::check(datamunge_datasets_data_home(&path));
  return base::take_string(path);
}

std::vector<std::string> downloadable() {
  const char** names = nullptr;
  std::size_t count = 0;
  base::check(datamunge_datasets_downloadable(&names, &count));
  const std::unique_ptr<const char*, decltype(&datamunge_free)> owned(names, datamunge_free);
  return std::vector<std::string>(names, names + count);
}

std::string fetch(const std::string& name, const std::string& directory) {
  char* path = nullptr;
  base::check(datamunge_datasets_fetch_with_errors(name.c_str(), directory.c_str(), &path, detail::filesystem_error));
  return base::take_string(path);
}

void download_file(const std::string& url, const std::string& destination, const std::string& md5) {
  base::check(datamunge_datasets_download_file_with_errors(
      url.c_str(), destination.c_str(), base::text(md5), detail::filesystem_error));
}
} // namespace datamunge::datasets
