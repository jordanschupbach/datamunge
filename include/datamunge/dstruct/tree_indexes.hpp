#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {

/// @brief Unbalanced binary search tree of unique elements (C datamunge_dstruct_BinarySearchTree).
template <typename T, typename Compare = std::less<T>>
class BinarySearchTree {
 public:
  BinarySearchTree() {
    datamunge_dstruct_BinarySearchTree* t = nullptr;
    base::check(datamunge_dstruct_BinarySearchTree_create(detail::element_type<T>(), &detail::less<T, Compare>, nullptr, &t));
    handle_.reset(t);
  }
  /// @return Whether the value was inserted (false if an equivalent one is present).
  bool insert(T value) {
    detail::Slot<T> slot;
    ::new (static_cast<void*>(slot.bytes)) T(std::move(value));
    int inserted = 0;
    const auto status = datamunge_dstruct_BinarySearchTree_insert(handle_.get(), slot.bytes, &inserted);
    if (!inserted) slot.get()->~T();
    base::check(status);
    return inserted != 0;
  }
  bool contains(const T& value) const { int found = 0; base::check(datamunge_dstruct_BinarySearchTree_contains(handle_.get(), &value, &found)); return found != 0; }
  bool erase(const T& value) { int erased = 0; base::check(datamunge_dstruct_BinarySearchTree_erase(handle_.get(), &value, &erased)); return erased != 0; }
  /// @brief Number of leaf positions, fixed at construction.
  /// @return The size; valid query ranges satisfy end <= size().
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_BinarySearchTree_size(handle_.get()) : 0; }
  bool empty() const noexcept { return size() == 0; }
  std::optional<T> minimum() const {
    const void* p = handle_ ? datamunge_dstruct_BinarySearchTree_minimum(handle_.get()) : nullptr;
    if (!p) return std::nullopt;
    return *static_cast<const T*>(p);
  }
 private:
  base::Handle<datamunge_dstruct_BinarySearchTree, &datamunge_dstruct_BinarySearchTree_free> handle_;
};

/// @brief Byte-wise trie of strings (C datamunge_dstruct_Trie).
class Trie {
 public:
  Trie() {
    datamunge_dstruct_Trie* t = nullptr;
    base::check(datamunge_dstruct_Trie_create(&t));
    handle_.reset(t);
  }
  void insert(const std::string& word) { base::check(datamunge_dstruct_Trie_insert(handle_.get(), word.data(), word.size())); }
  bool contains(const std::string& word) const { return datamunge_dstruct_Trie_contains(handle_.get(), word.data(), word.size()) != 0; }
  bool starts_with(const std::string& prefix) const { return datamunge_dstruct_Trie_starts_with(handle_.get(), prefix.data(), prefix.size()) != 0; }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_Trie_size(handle_.get()) : 0; }
 private:
  base::Handle<datamunge_dstruct_Trie, &datamunge_dstruct_Trie_free> handle_;
};

namespace detail {
/// @brief C Fenwick tree for T (specialized for double, float, int64_t and int32_t).
template <typename T> struct FenwickC { static constexpr bool available = false; };
/// @brief Specializes FenwickC<TYPE> for suffix S.
#define DATAMUNGE_DSTRUCT_FENWICK_C(TYPE, S)                                                      \
  template <> struct FenwickC<TYPE> {                                                             \
    static constexpr bool available = true;                                                       \
    using handle = datamunge_dstruct_FenwickTree_##S;                                             \
    static constexpr auto create = &datamunge_dstruct_FenwickTree_##S##_create;                    \
    static constexpr auto free = &datamunge_dstruct_FenwickTree_##S##_free;                        \
    static constexpr auto copy = &datamunge_dstruct_FenwickTree_##S##_copy;                        \
    static constexpr auto size = &datamunge_dstruct_FenwickTree_##S##_size;                        \
    static constexpr auto add = &datamunge_dstruct_FenwickTree_##S##_add;                          \
    static constexpr auto prefix_sum = &datamunge_dstruct_FenwickTree_##S##_prefix_sum;            \
    static constexpr auto range_sum = &datamunge_dstruct_FenwickTree_##S##_range_sum;              \
  }
DATAMUNGE_DSTRUCT_FENWICK_C(double, f64);
DATAMUNGE_DSTRUCT_FENWICK_C(float, f32);
DATAMUNGE_DSTRUCT_FENWICK_C(std::int64_t, i64);
DATAMUNGE_DSTRUCT_FENWICK_C(std::int32_t, i32);
#undef DATAMUNGE_DSTRUCT_FENWICK_C

/// @brief Generic C++ Fenwick tree for element types without a C kernel (C++-only capability).
template <typename T>
class FenwickGeneric {
 public:
  explicit FenwickGeneric(std::size_t size) : values_(size + 1) {}
  void add(std::size_t index, T delta) { if (index >= size()) throw std::out_of_range("FenwickTree index out of range"); for (++index; index < values_.size(); index += index & -index) values_[index] += delta; }
  T prefix_sum(std::size_t end) const { if (end > size()) throw std::out_of_range("FenwickTree end out of range"); T total{}; for (; end; end -= end & -end) total += values_[end]; return total; }
  T range_sum(std::size_t begin, std::size_t end) const { if (begin > end) throw std::invalid_argument("invalid range"); return prefix_sum(end) - prefix_sum(begin); }
  std::size_t size() const noexcept { return values_.size() - 1; }
 private: DynamicArray<T> values_;
};

/// @brief Fenwick tree over the C kernels for T in {double, float, int64_t, int32_t}.
template <typename T>
class FenwickNative {
  using C = FenwickC<T>;
 public:
  explicit FenwickNative(std::size_t size) { typename C::handle* t = nullptr; base::check(C::create(size, &t)); handle_.reset(t); }
  void add(std::size_t index, T delta) { base::check(C::add(handle_.get(), index, delta)); }
  T prefix_sum(std::size_t end) const { T sum{}; base::check(C::prefix_sum(handle_.get(), end, &sum)); return sum; }
  T range_sum(std::size_t begin, std::size_t end) const { T sum{}; base::check(C::range_sum(handle_.get(), begin, end, &sum)); return sum; }
  std::size_t size() const noexcept { return C::size(handle_.get()); }
 private:
  CopyHandle<typename C::handle, C::free, C::copy> handle_;
};
}  // namespace detail

/// @brief Fenwick (binary indexed) tree of prefix sums. double, float, int64_t and int32_t run
///        on the C kernels; other T use the generic C++ implementation.
template <typename T>
class FenwickTree {
  using Impl = std::conditional_t<detail::FenwickC<T>::available, detail::FenwickNative<T>, detail::FenwickGeneric<T>>;
 public:
  explicit FenwickTree(std::size_t size) : impl_(size) {}
  /// @throws std::out_of_range "FenwickTree index out of range".
  void add(std::size_t index, T delta) { impl_.add(index, delta); }
  /// @throws std::out_of_range "FenwickTree end out of range".
  T prefix_sum(std::size_t end) const { return impl_.prefix_sum(end); }
  /// @throws std::invalid_argument "invalid range".
  T range_sum(std::size_t begin, std::size_t end) const { return impl_.range_sum(begin, end); }
  std::size_t size() const noexcept { return impl_.size(); }
 private: Impl impl_;
};

/// @brief Segment tree over a monoid (identity, Combine) on the C datamunge_dstruct_SegmentTree.
template <typename T, typename Combine = std::plus<T>>
class SegmentTree {
 public:
  SegmentTree(std::size_t size, T identity = T{}) {
    datamunge_dstruct_SegmentTree* t = nullptr;
    base::check(datamunge_dstruct_SegmentTree_create(detail::element_type<T>(), size, &identity, &combine, nullptr, &t));
    handle_.reset(t);
  }
  /// @throws std::out_of_range "SegmentTree index out of range".
  void set(std::size_t index, T value) {
    auto* t = handle_.get();
    detail::relocate_in<T>([t, index](void* v) { return datamunge_dstruct_SegmentTree_set(t, index, v); }, std::move(value));
  }
  /// @throws std::out_of_range "SegmentTree range out of range".
  T query(std::size_t begin, std::size_t end) const {
    datamunge_status status = DATAMUNGE_OK;
    auto* t = handle_.get();
    auto result = detail::relocate_out<T>([&](void* out) { status = datamunge_dstruct_SegmentTree_query(t, begin, end, out); return status == DATAMUNGE_OK; });
    base::check(status);
    return std::move(*result);
  }
  [[nodiscard]] std::size_t size() const noexcept { return datamunge_dstruct_SegmentTree_size(handle_.get()); }
  /// @brief The identity element returned for empty ranges and unset positions.
  /// @return The identity passed to the constructor.
  [[nodiscard]] const T& identity() const noexcept { return *static_cast<const T*>(datamunge_dstruct_SegmentTree_identity(handle_.get())); }
 private:
  static datamunge_status combine(void* out, const void* a, const void* b, void*) {
    return base::guard([&] { ::new (out) T(Combine{}(*static_cast<const T*>(a), *static_cast<const T*>(b))); });
  }
  detail::CopyHandle<datamunge_dstruct_SegmentTree, &datamunge_dstruct_SegmentTree_free, &datamunge_dstruct_SegmentTree_copy> handle_;
};

}  // namespace datamunge::dstruct
