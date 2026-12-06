#pragma once
/// @file staging.hpp
/// @brief C++ ownership adapter for the native staging directory.

#include <datamunge/base/bridge.hpp>
#include <filesystem>
#include <system_error>

#include "staging.h"

namespace datamunge::datasets::detail {
/// @brief Native filesystem paths presented to the C++ adapter.
namespace fs = std::filesystem;

/// @brief Restore the filesystem exception described by a native operation.
/// @param operation Failed operation.
/// @param first Required path.
/// @param second Optional second path for rename.
/// @param code Native system error.
/// @return Status from the guarded exception bridge.
inline datamunge_status filesystem_error(const char* operation, const char* first, const char* second, int code) {
  return base::guard([&] {
    const std::error_code error(code, std::system_category());
    if (second) throw fs::filesystem_error(operation, first, second, error);
    throw fs::filesystem_error(operation, first, error);
  });
}

/// @brief Own a uniquely created staging directory and release its remaining contents.
struct Temporary {
  fs::path path; ///< Directory owned by this instance.

  /// @brief Create a unique directory below an existing parent.
  /// @param parent Existing staging parent.
  /// @param kind Filename prefix convention.
  explicit Temporary(const fs::path& parent,
                     datamunge_datasets_StagingKind kind = DATAMUNGE_DATASETS_STAGE_NATIVE) {
    int error = 0;
    datamunge_datasets_Staging* native = nullptr;
    const auto status = datamunge_datasets_Staging_create(parent.c_str(), kind, &error, &native);
    if (status == DATAMUNGE_IO_ERROR && error)
      throw fs::filesystem_error("cannot create directory", parent, std::error_code(error, std::system_category()));
    base::check(status);
    owned_.reset(native);
    path = datamunge_datasets_Staging_path(owned_.get());
  }

  /// @brief Staging ownership cannot be copied.
  Temporary(const Temporary&) = delete;
  /// @brief Staging ownership cannot be copied.
  Temporary& operator=(const Temporary&) = delete;

private:
  base::Handle<datamunge_datasets_Staging, datamunge_datasets_Staging_free> owned_; ///< Native cleanup handle.
};

} // namespace datamunge::datasets::detail
