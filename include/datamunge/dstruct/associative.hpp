#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <datamunge/dstruct/foundational.hpp>

namespace datamunge::dstruct {

namespace detail {
/// @brief C entries of a hash table as (key, value) pairs, in bucket then chain order.
template <typename Key, typename Value, typename Next, typename Table>
std::vector<std::pair<Key, Value>> hash_entries(const Table* table, std::size_t size, Next next) {
  std::vector<std::pair<Key, Value>> entries;
  entries.reserve(size);
  if (!table) return entries;
  datamunge_dstruct_HashCursor cursor{0, nullptr};
  const void* key = nullptr;
  void* value = nullptr;
  while (next(table, &cursor, &key, &value)) entries.emplace_back(*static_cast<const Key*>(key), *static_cast<const Value*>(value));
  return entries;
}
}  // namespace detail

/// @brief Separate-chaining hash map with a fixed bucket count, over the C
///        datamunge_dstruct_AssociativeArray.
template <typename Key, typename Value, typename Hash = std::hash<Key>, typename Equal = std::equal_to<Key>>
class AssociativeArray {
 public:
  /// @throws std::invalid_argument "bucket_count must be positive".
  explicit AssociativeArray(std::size_t bucket_count = 17) {
    datamunge_dstruct_AssociativeArray* m = nullptr;
    base::check(datamunge_dstruct_AssociativeArray_create(detail::element_type<Key>(), detail::element_type<Value>(), bucket_count,
                                                          &detail::hash<Key, Hash>, &detail::equal<Key, Equal>, nullptr, &m));
    handle_.reset(m);
  }
  /// @brief Number of elements, fixed at construction.
  /// @return The element count; valid items are 0 .. size()-1.
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_AssociativeArray_size(handle_.get()) : 0; }
  bool empty() const noexcept { return size() == 0; }
  bool contains(const Key& key) const { return find(key) != nullptr; }
  Value* find(const Key& key) { return lookup(key); }
  const Value* find(const Key& key) const { return lookup(key); }
  /// @throws std::out_of_range "key not found".
  Value& at(const Key& key) { auto* value = find(key); if (!value) throw std::out_of_range("key not found"); return *value; }
  /// @throws std::out_of_range "key not found".
  const Value& at(const Key& key) const { const auto* value = find(key); if (!value) throw std::out_of_range("key not found"); return *value; }
  void insert_or_assign(Key key, Value value) {
    detail::Slot<Key> k;
    ::new (static_cast<void*>(k.bytes)) Key(std::move(key));
    detail::Slot<Value> v;
    try {
      ::new (static_cast<void*>(v.bytes)) Value(std::move(value));
    } catch (...) {
      k.get()->~Key();
      throw;
    }
    const auto status = datamunge_dstruct_AssociativeArray_insert_or_assign(handle_.get(), k.bytes, v.bytes);
    if (status != DATAMUNGE_OK) {
      k.get()->~Key();
      v.get()->~Value();
      base::check(status);
    }
  }
  bool erase(const Key& key) { int erased = 0; base::check(datamunge_dstruct_AssociativeArray_erase(handle_.get(), &key, &erased)); return erased != 0; }
  /// @brief Number of hash buckets chosen at construction.
  /// @return The bucket count (always positive).
  [[nodiscard]] std::size_t bucket_count() const noexcept { return handle_ ? datamunge_dstruct_AssociativeArray_bucket_count(handle_.get()) : 0; }
  /// @brief Copies every key/value entry without modifying the map.
  /// @return The entries in bucket order (unspecified with respect to insertion order).
  [[nodiscard]] std::vector<std::pair<Key, Value>> to_vector() const {
    return detail::hash_entries<Key, Value>(handle_.get(), size(), &datamunge_dstruct_AssociativeArray_next);
  }
 private:
  Value* lookup(const Key& key) const { void* value = nullptr; base::check(datamunge_dstruct_AssociativeArray_find(handle_.get(), &key, &value)); return static_cast<Value*>(value); }
  base::Handle<datamunge_dstruct_AssociativeArray, &datamunge_dstruct_AssociativeArray_free> handle_;
};

/// @brief Hash multimap (every insert adds an entry) over the C datamunge_dstruct_Multimap.
template <typename Key, typename Value, typename Hash = std::hash<Key>, typename Equal = std::equal_to<Key>>
class Multimap {
 public:
  /// @throws std::invalid_argument "bucket_count must be positive".
  explicit Multimap(std::size_t bucket_count = 17) {
    datamunge_dstruct_Multimap* m = nullptr;
    base::check(datamunge_dstruct_Multimap_create(detail::element_type<Key>(), detail::element_type<Value>(), bucket_count,
                                                  &detail::hash<Key, Hash>, &detail::equal<Key, Equal>, nullptr, &m));
    handle_.reset(m);
  }
  void insert(Key key, Value value) {
    detail::Slot<Key> k;
    ::new (static_cast<void*>(k.bytes)) Key(std::move(key));
    detail::Slot<Value> v;
    try {
      ::new (static_cast<void*>(v.bytes)) Value(std::move(value));
    } catch (...) {
      k.get()->~Key();
      throw;
    }
    const auto status = datamunge_dstruct_Multimap_insert(handle_.get(), k.bytes, v.bytes);
    if (status != DATAMUNGE_OK) {
      k.get()->~Key();
      v.get()->~Value();
      base::check(status);
    }
  }
  std::size_t count(const Key& key) const { std::size_t n = 0; base::check(datamunge_dstruct_Multimap_count(handle_.get(), &key, &n)); return n; }
  std::size_t erase(const Key& key) { std::size_t n = 0; base::check(datamunge_dstruct_Multimap_erase(handle_.get(), &key, &n)); return n; }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_Multimap_size(handle_.get()) : 0; }
  /// @brief Number of hash buckets chosen at construction.
  /// @return The bucket count (always positive).
  [[nodiscard]] std::size_t bucket_count() const noexcept { return handle_ ? datamunge_dstruct_Multimap_bucket_count(handle_.get()) : 0; }
  /// @brief Copies every key/value entry (duplicates included) without modifying the map.
  /// @return The entries in bucket order; entries sharing a key appear most recently inserted first.
  [[nodiscard]] std::vector<std::pair<Key, Value>> to_vector() const {
    return detail::hash_entries<Key, Value>(handle_.get(), size(), &datamunge_dstruct_Multimap_next);
  }
 private:
  base::Handle<datamunge_dstruct_Multimap, &datamunge_dstruct_Multimap_free> handle_;
};

template <typename T, typename Hash = std::hash<T>, typename Equal = std::equal_to<T>>
class Set {
 public:
  bool insert(T value) { if (values_.contains(value)) return false; values_.insert_or_assign(std::move(value), true); return true; }
  bool contains(const T& value) const { return values_.contains(value); }
  bool erase(const T& value) { return values_.erase(value); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the members without modifying the set.
  /// @return The members in hash-bucket order (unspecified with respect to insertion order).
  [[nodiscard]] std::vector<T> to_vector() const {
    std::vector<T> members;
    members.reserve(values_.size());
    for (auto& entry : values_.to_vector()) members.push_back(std::move(entry.first));
    return members;
  }
 private: AssociativeArray<T, bool, Hash, Equal> values_;
};

template <typename T, typename Hash = std::hash<T>, typename Equal = std::equal_to<T>>
class Multiset {
 public:
  void insert(T value) { values_.insert(std::move(value), true); }
  std::size_t count(const T& value) const { return values_.count(value); }
  std::size_t erase(const T& value) { return values_.erase(value); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the members, one entry per occurrence, without modifying the multiset.
  /// @return The members in hash-bucket order (unspecified with respect to insertion order).
  [[nodiscard]] std::vector<T> to_vector() const {
    std::vector<T> members;
    members.reserve(values_.size());
    for (auto& entry : values_.to_vector()) members.push_back(std::move(entry.first));
    return members;
  }
 private: Multimap<T, bool, Hash, Equal> values_;
};

/// @brief Binary max-heap (the C d-ary heap kernel with arity 2).
template <typename T, typename Compare = std::less<T>>
class BinaryHeap {
 public:
  BinaryHeap() = default;
  BinaryHeap(std::initializer_list<T> values) { for (const auto& value : values) push(value); }
  bool empty() const noexcept { return values_.empty(); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @throws std::out_of_range "BinaryHeap is empty".
  const T& top() const { if (empty()) throw std::out_of_range("BinaryHeap is empty"); return values_[0]; }
  void push(T value) {
    auto* a = values_.c_handle();
    detail::relocate_in<T>([a](void* v) { return datamunge_dstruct_heap_push(a, 2, &detail::less<T, Compare>, nullptr, v); }, std::move(value));
  }
  std::optional<T> pop() {
    if (empty()) return std::nullopt;
    auto* a = values_.c_handle();
    datamunge_status status = DATAMUNGE_OK;
    auto result = detail::relocate_out<T>([&](void* out) { int popped = 0; status = datamunge_dstruct_heap_pop(a, 2, &detail::less<T, Compare>, nullptr, out, &popped); return popped; });
    base::check(status);
    return result;
  }
 private:
  DynamicArray<T> values_;
};

/// @brief Union-find over items 0 .. size-1 (C datamunge_dstruct_DisjointSet).
class DisjointSet {
 public:
  explicit DisjointSet(std::size_t size) {
    datamunge_dstruct_DisjointSet* d = nullptr;
    base::check(datamunge_dstruct_DisjointSet_create(size, &d));
    handle_.reset(d);
  }
  /// @throws std::out_of_range "DisjointSet item out of range".
  std::size_t find(std::size_t item) { std::size_t root = 0; base::check(datamunge_dstruct_DisjointSet_find(handle_.get(), item, &root)); return root; }
  /// @throws std::out_of_range "DisjointSet item out of range".
  bool unite(std::size_t first, std::size_t second) { int merged = 0; base::check(datamunge_dstruct_DisjointSet_unite(handle_.get(), first, second, &merged)); return merged != 0; }
  bool connected(std::size_t first, std::size_t second) { return find(first) == find(second); }
  /// @brief Number of elements, fixed at construction.
  /// @return The element count; valid items are 0 .. size()-1.
  [[nodiscard]] std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_DisjointSet_size(handle_.get()) : 0; }
  /// @brief Number of disjoint sets, counted without path compression (so the structure is not modified).
  /// @return How many elements are their own representative; O(size()).
  [[nodiscard]] std::size_t set_count() const noexcept { return handle_ ? datamunge_dstruct_DisjointSet_set_count(handle_.get()) : 0; }
 private:
  detail::CopyHandle<datamunge_dstruct_DisjointSet, &datamunge_dstruct_DisjointSet_free, &datamunge_dstruct_DisjointSet_copy> handle_;
};

}  // namespace datamunge::dstruct
