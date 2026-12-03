#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {

/// @brief d-ary max-heap over the C heap kernels (datamunge_dstruct_heap_push / _pop).
template <typename T, std::size_t Arity, typename Compare = std::less<T>>
class DaryHeap {
  static_assert(Arity >= 2, "DaryHeap requires arity of at least two");
 public:
  bool empty() const noexcept { return values_.empty(); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @throws std::out_of_range "DaryHeap is empty".
  const T& top() const { if (empty()) throw std::out_of_range("DaryHeap is empty"); return values_[0]; }
  void push(T value) {
    auto* a = values_.c_handle();
    detail::relocate_in<T>([a](void* v) { return datamunge_dstruct_heap_push(a, Arity, &detail::less<T, Compare>, nullptr, v); }, std::move(value));
  }
  std::optional<T> pop() {
    if (empty()) return std::nullopt;
    auto* a = values_.c_handle();
    datamunge_status status = DATAMUNGE_OK;
    auto result = detail::relocate_out<T>([&](void* out) { int popped = 0; status = datamunge_dstruct_heap_pop(a, Arity, &detail::less<T, Compare>, nullptr, out, &popped); return popped; });
    base::check(status);
    return result;
  }
 private:
  DynamicArray<T> values_;
};

template <typename T, typename Compare = std::less<T>>
using TernaryHeap = DaryHeap<T, 3, Compare>;

}  // namespace datamunge::dstruct
