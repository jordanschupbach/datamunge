#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {

/// @brief Sorted array of unique elements over the C sorted-array kernels.
template <typename T, typename Compare = std::less<T>>
class SortedArray {
 public:
  /// @brief Inserts unless an equivalent element is present.
  /// @return Whether the value was inserted.
  bool insert(T value) {
    detail::Slot<T> slot;
    ::new (static_cast<void*>(slot.bytes)) T(std::move(value));
    int inserted = 0;
    const auto status = datamunge_dstruct_sorted_insert(values_.c_handle(), &detail::less<T, Compare>, nullptr, slot.bytes, &inserted);
    if (!inserted) slot.get()->~T();
    base::check(status);
    return inserted != 0;
  }
  bool contains(const T& value) const { int found = 0; base::check(datamunge_dstruct_sorted_contains(values_.c_handle(), &detail::less<T, Compare>, nullptr, &value, &found)); return found != 0; }
  /// @throws std::out_of_range "DynamicArray index out of range".
  const T& at(std::size_t index) const { return values_.at(index); }
  std::size_t size() const noexcept { return values_.size(); }
 private: DynamicArray<T> values_;
};

template <typename T>
class LookupTable {
 public:
  explicit LookupTable(std::size_t size) : values_(size), present_(size) {}
  void set(std::size_t index, T value) { check(index); values_[index] = std::move(value); present_.set(index); }
  bool contains(std::size_t index) const { check(index); return present_.at(index); }
  const T& at(std::size_t index) const { if (!contains(index)) throw std::out_of_range("LookupTable entry is absent"); return values_[index]; }
  std::size_t size() const noexcept { return values_.size(); }
 private: void check(std::size_t index) const { if (index >= values_.size()) throw std::out_of_range("LookupTable index out of range"); } DynamicArray<T> values_; BitArray present_;
};

/// @brief Packed unsigned fields of up to 64 bits (C datamunge_dstruct_BitArray_set_field / _get_field).
class BitField {
 public:
  explicit BitField(std::size_t width) : bits_(width) {}
  /// @throws std::out_of_range "BitField range out of range".
  void set(std::size_t offset, std::size_t width, std::uint64_t value) { base::check(datamunge_dstruct_BitArray_set_field(bits_.c_handle(), offset, width, value)); }
  /// @throws std::out_of_range "BitField range out of range".
  std::uint64_t get(std::size_t offset, std::size_t width) const { std::uint64_t value = 0; base::check(datamunge_dstruct_BitArray_get_field(bits_.c_handle(), offset, width, &value)); return value; }
  /// @brief Total number of bits, fixed at construction.
  /// @return The field width in bits.
  [[nodiscard]] std::size_t width() const noexcept { return bits_.size(); }
 private: BitArray bits_;
};

class Bitboard {
 public:
  bool test(std::size_t square) const { check(square); return (bits_ >> square) & 1U; }
  void set(std::size_t square) { check(square); bits_ |= std::uint64_t{1} << square; }
  void clear(std::size_t square) { check(square); bits_ &= ~(std::uint64_t{1} << square); }
  std::uint64_t value() const noexcept { return bits_; }
 private: static void check(std::size_t square) { if (square >= 64) throw std::out_of_range("Bitboard square out of range"); } std::uint64_t bits_{0};
};

}  // namespace datamunge::dstruct
