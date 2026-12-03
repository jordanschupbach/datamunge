#pragma once

#include <cstddef>
#include <utility>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {
template <typename T>
class VariableLengthArray {
 public:
  explicit VariableLengthArray(std::size_t length = 0) : values_(length) {}
  std::size_t size() const noexcept { return values_.size(); }
  void resize(std::size_t length) { values_.resize(length); }
  T& at(std::size_t index) { return values_.at(index); }
  const T& at(std::size_t index) const { return values_.at(index); }
 private: DynamicArray<T> values_;
};
}  // namespace datamunge::dstruct
