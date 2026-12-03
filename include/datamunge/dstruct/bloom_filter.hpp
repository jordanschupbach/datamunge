#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {

/// @brief Bloom filter over the C datamunge_dstruct_BloomFilter (fed with Hash{}(value)).
template <typename T, typename Hash = std::hash<T>>
class BloomFilter {
 public:
  /// @throws std::invalid_argument "BloomFilter requires positive dimensions".
  BloomFilter(std::size_t bits, std::size_t hash_count) {
    datamunge_dstruct_BloomFilter* f = nullptr;
    base::check(datamunge_dstruct_BloomFilter_create(bits, hash_count, &f));
    handle_.reset(f);
  }
  void insert(const T& value) { datamunge_dstruct_BloomFilter_insert(handle_.get(), static_cast<std::size_t>(hash_(value))); }
  bool may_contain(const T& value) const { return datamunge_dstruct_BloomFilter_may_contain(handle_.get(), static_cast<std::size_t>(hash_(value))) != 0; }
  std::size_t bit_count() const noexcept { return datamunge_dstruct_BloomFilter_bit_count(handle_.get()); }
  /// @brief Number of hash functions applied per inserted value, fixed at construction.
  /// @return The hash count (always positive).
  [[nodiscard]] std::size_t hash_count() const noexcept { return datamunge_dstruct_BloomFilter_hash_count(handle_.get()); }
 private:
  base::Handle<datamunge_dstruct_BloomFilter, &datamunge_dstruct_BloomFilter_free> handle_; Hash hash_{};
};

}  // namespace datamunge::dstruct
