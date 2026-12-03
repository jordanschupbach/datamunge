#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>

#include <datamunge/dstruct/matrix.hpp>

namespace datamunge::dstruct {

/// @brief Count-min sketch over the C datamunge_dstruct_CountMinSketch (fed with Hash{}(value)).
template <typename T, typename Hash = std::hash<T>>
class CountMinSketch {
 public:
  /// @throws std::invalid_argument "CountMinSketch requires positive dimensions".
  CountMinSketch(std::size_t width, std::size_t depth) {
    datamunge_dstruct_CountMinSketch* s = nullptr;
    base::check(datamunge_dstruct_CountMinSketch_create(width, depth, &s));
    handle_.reset(s);
  }
  void add(const T& value, std::size_t count = 1) { datamunge_dstruct_CountMinSketch_add(handle_.get(), static_cast<std::size_t>(hash_(value)), count); }
  std::size_t estimate(const T& value) const { return datamunge_dstruct_CountMinSketch_estimate(handle_.get(), static_cast<std::size_t>(hash_(value))); }
  /// @brief Number of counters per hash row, fixed at construction.
  /// @return The width (always positive).
  [[nodiscard]] std::size_t width() const noexcept { return datamunge_dstruct_CountMinSketch_width(handle_.get()); }
  /// @brief Number of hash rows, fixed at construction.
  /// @return The depth (always positive).
  [[nodiscard]] std::size_t depth() const noexcept { return datamunge_dstruct_CountMinSketch_depth(handle_.get()); }
 private:
  detail::CopyHandle<datamunge_dstruct_CountMinSketch, &datamunge_dstruct_CountMinSketch_free, &datamunge_dstruct_CountMinSketch_copy> handle_; Hash hash_{};
};

}  // namespace datamunge::dstruct
