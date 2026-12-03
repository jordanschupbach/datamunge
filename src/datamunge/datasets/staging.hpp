#pragma once
/// @file staging.hpp
/// @brief Private self-cleaning staging directory for atomic dataset file publication.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace datamunge::datasets::detail {
namespace fs = std::filesystem;

/// @brief Own a uniquely created staging directory; remove it even on exceptions.
struct Temporary {
  fs::path path; ///< Directory owned by this instance.

  /// @brief Create a unique directory below parent.
  /// @param parent Existing staging parent.
  explicit Temporary(const fs::path& parent) {
    /// @brief Process-local uniqueness counter for staging names.
    static std::atomic<std::uint64_t> serial{0};
    for (int i = 0; i < 100; ++i) {
      path = parent / (".native-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       "-" + std::to_string(serial++));
      if (fs::create_directory(path))
        return;
    }
    throw std::runtime_error("cannot create native staging directory");
  }
  /// @brief Staging ownership cannot be copied.
  /// @param other Unused source, since copying is prohibited.
  Temporary(const Temporary& other) = delete;
  /// @brief Clean up unpublished staging files.
  ~Temporary() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

} // namespace datamunge::datasets::detail
