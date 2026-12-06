#pragma once
/// @file rebot_sources.hpp
/// @brief C++ access to the pinned DevArm asset manifest.

#include "rebot_sources.h"

namespace datamunge::datasets::detail {
/// @brief Borrow the immutable manifest from the C library.
/// @return Pinned source metadata valid for the lifetime of the library.
inline const datamunge_datasets_RebotManifest& rebot_manifest() noexcept {
  return *datamunge_datasets_rebot_manifest();
}
} // namespace datamunge::datasets::detail
