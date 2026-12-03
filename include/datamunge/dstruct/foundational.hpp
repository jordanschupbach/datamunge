#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <datamunge/dstruct/element.hpp>

namespace datamunge::dstruct {

template <typename T, std::size_t N>
class Array {
 public:
  constexpr std::size_t size() const noexcept { return N; }
  constexpr bool empty() const noexcept { return N == 0; }
  T& at(std::size_t index) {
    if (index >= N) throw std::out_of_range("Array index out of range");
    return data_[index];
  }
  const T& at(std::size_t index) const {
    if (index >= N) throw std::out_of_range("Array index out of range");
    return data_[index];
  }
  T& operator[](std::size_t index) noexcept { return data_[index]; }
  const T& operator[](std::size_t index) const noexcept { return data_[index]; }
  T* begin() noexcept { return data_; }
  T* end() noexcept { return data_ + N; }
  const T* begin() const noexcept { return data_; }
  const T* end() const noexcept { return data_ + N; }

 private:
  T data_[N == 0 ? 1 : N]{};
};

/// @brief Contiguous growable array (capacity 0 -> 4 -> 2x) over the C datamunge_dstruct_DynamicArray.
/// @tparam T Element type (any movable type; copying the array needs a copyable T).
template <typename T>
class DynamicArray {
 public:
  DynamicArray() = default;
  /// @brief @p size value-initialised elements (capacity exactly @p size).
  explicit DynamicArray(std::size_t size) { if (size) base::check(datamunge_dstruct_DynamicArray_resize(array(), size)); }
  /// @brief @p size copies of @p value (capacity exactly @p size).
  DynamicArray(std::size_t size, const T& value) { reserve(size); for (std::size_t i = 0; i < size; ++i) push_back(value); }
  /// @brief The listed elements, in order.
  DynamicArray(std::initializer_list<T> values) { for (const auto& value : values) push_back(value); }
  /// @brief Element-wise copy.
  DynamicArray(const DynamicArray& other) {
    if (other.handle_) {
      datamunge_dstruct_DynamicArray* copy = nullptr;
      base::check(datamunge_dstruct_DynamicArray_copy(other.handle_.get(), &copy));
      handle_.reset(copy);
    }
  }
  DynamicArray(DynamicArray&&) noexcept = default;
  DynamicArray& operator=(DynamicArray other) noexcept { swap(other); return *this; }

  /// @brief Exchanges contents with @p other.
  void swap(DynamicArray& other) noexcept { std::swap(handle_, other.handle_); }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_DynamicArray_size(handle_.get()) : 0; }
  std::size_t capacity() const noexcept { return handle_ ? datamunge_dstruct_DynamicArray_capacity(handle_.get()) : 0; }
  bool empty() const noexcept { return size() == 0; }
  /// @throws std::out_of_range "DynamicArray index out of range".
  T& at(std::size_t index) { void* p = nullptr; base::check(datamunge_dstruct_DynamicArray_at(array(), index, &p)); return *static_cast<T*>(p); }
  /// @throws std::out_of_range "DynamicArray index out of range".
  const T& at(std::size_t index) const { void* p = nullptr; base::check(datamunge_dstruct_DynamicArray_at(array(), index, &p)); return *static_cast<const T*>(p); }
  T& operator[](std::size_t index) noexcept { return data()[index]; }
  const T& operator[](std::size_t index) const noexcept { return data()[index]; }
  T* begin() noexcept { return data(); }
  T* end() noexcept { return data() + size(); }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size(); }
  /// @brief Grows the capacity to exactly @p requested if larger.
  void reserve(std::size_t requested) { base::check(datamunge_dstruct_DynamicArray_reserve(array(), requested)); }
  /// @brief Resizes: new elements are value-initialised, surplus ones destroyed.
  void resize(std::size_t length) { base::check(datamunge_dstruct_DynamicArray_resize(array(), length)); }
  void push_back(const T& value) { emplace_back(value); }
  void push_back(T&& value) { emplace_back(std::move(value)); }
  template <typename... Args> T& emplace_back(Args&&... args) {
    auto* a = array();
    detail::relocate_in<T>([a](void* v) { return datamunge_dstruct_DynamicArray_push_back(a, v); }, std::forward<Args>(args)...);
    return data()[size() - 1];
  }
  std::optional<T> pop_back() {
    if (!handle_) return std::nullopt;
    auto* a = handle_.get();
    return detail::relocate_out<T>([a](void* out) { return datamunge_dstruct_DynamicArray_pop_back(a, out); });
  }
  void clear() noexcept { if (handle_) datamunge_dstruct_DynamicArray_clear(handle_.get()); }
  /// @brief The C array (created on first use).
  datamunge_dstruct_DynamicArray* c_handle() const { return array(); }

 private:
  T* data() const noexcept { return handle_ ? static_cast<T*>(datamunge_dstruct_DynamicArray_data(handle_.get())) : nullptr; }
  datamunge_dstruct_DynamicArray* array() const {
    if (!handle_) {
      datamunge_dstruct_DynamicArray* a = nullptr;
      base::check(datamunge_dstruct_DynamicArray_create(detail::element_type<T>(), &a));
      handle_.reset(a);
    }
    return handle_.get();
  }
  mutable base::Handle<datamunge_dstruct_DynamicArray, &datamunge_dstruct_DynamicArray_free> handle_;
};

template <typename T>
using ArrayList = DynamicArray<T>;

namespace detail {
/// @brief Shared C++ face of the C doubly linked list.
template <typename T>
class ListBase {
 public:
  bool empty() const noexcept { return size() == 0; }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_DoublyLinkedList_size(handle_.get()) : 0; }
  void push_front(T value) { auto* l = list(); relocate_in<T>([l](void* v) { return datamunge_dstruct_DoublyLinkedList_push_front(l, v); }, std::move(value)); }
  void push_back(T value) { auto* l = list(); relocate_in<T>([l](void* v) { return datamunge_dstruct_DoublyLinkedList_push_back(l, v); }, std::move(value)); }
  std::optional<T> pop_front() {
    if (!handle_) return std::nullopt;
    auto* l = handle_.get();
    return relocate_out<T>([l](void* out) { return datamunge_dstruct_DoublyLinkedList_pop_front(l, out); });
  }
  template <typename Function> void for_each(Function&& function) const {
    if (!handle_) return;
    for (void* v = datamunge_dstruct_DoublyLinkedList_front(handle_.get()); v; v = datamunge_dstruct_DoublyLinkedList_next(handle_.get(), v))
      function(*static_cast<const T*>(v));
  }
  /// @brief Copies the elements front to back without modifying the list.
  /// @return The elements in list order (empty when the list is empty).
  /// @return The elements, top of the stack first.
  /// @return The elements, next-to-pop first.
  /// @return The elements in deque order.
  [[nodiscard]] std::vector<T> to_vector() const {
    std::vector<T> values;
    values.reserve(size());
    for_each([&](const T& value) { values.push_back(value); });
    return values;
  }
  /// @brief The C list (created on first use).
  datamunge_dstruct_DoublyLinkedList* c_handle() { return list(); }

 protected:
  T* front_ptr() const noexcept { return handle_ ? static_cast<T*>(datamunge_dstruct_DoublyLinkedList_front(handle_.get())) : nullptr; }
  T* back_ptr() const noexcept { return handle_ ? static_cast<T*>(datamunge_dstruct_DoublyLinkedList_back(handle_.get())) : nullptr; }
  datamunge_dstruct_DoublyLinkedList* list() {
    if (!handle_) {
      datamunge_dstruct_DoublyLinkedList* l = nullptr;
      base::check(datamunge_dstruct_DoublyLinkedList_create(element_type<T>(), &l));
      handle_.reset(l);
    }
    return handle_.get();
  }
  base::Handle<datamunge_dstruct_DoublyLinkedList, &datamunge_dstruct_DoublyLinkedList_free> handle_;
};
}  // namespace detail

/// @brief Singly linked list interface (push at both ends, pop at the front) over the C list.
template <typename T>
class LinkedList : public detail::ListBase<T> {
 public:
  using detail::ListBase<T>::for_each;
  /// @throws std::out_of_range "LinkedList is empty".
  T& front() { if (T* p = this->front_ptr()) return *p; throw std::out_of_range("LinkedList is empty"); }
  /// @throws std::out_of_range "LinkedList is empty".
  const T& front() const { if (T* p = this->front_ptr()) return *p; throw std::out_of_range("LinkedList is empty"); }
};

/// @brief Doubly linked list over the C list.
template <typename T>
class DoublyLinkedList : public detail::ListBase<T> {
 public:
  std::optional<T> pop_back() {
    if (!this->handle_) return std::nullopt;
    auto* l = this->handle_.get();
    return detail::relocate_out<T>([l](void* out) { return datamunge_dstruct_DoublyLinkedList_pop_back(l, out); });
  }
  /// @throws std::out_of_range "DoublyLinkedList is empty".
  T& front() { if (T* p = this->front_ptr()) return *p; throw std::out_of_range("DoublyLinkedList is empty"); }
  /// @throws std::out_of_range "DoublyLinkedList is empty".
  T& back() { if (T* p = this->back_ptr()) return *p; throw std::out_of_range("DoublyLinkedList is empty"); }
  /// @brief Copies the elements front to back without modifying the list.
  /// @return The elements in list order (empty when the list is empty).
  [[nodiscard]] std::vector<T> to_vector() const { return detail::ListBase<T>::to_vector(); }
};

template <typename T> class Stack {
 public:
  void push(T value) { values_.push_front(std::move(value)); }
  std::optional<T> pop() { return values_.pop_front(); }
  T& top() { return values_.front(); }
  bool empty() const noexcept { return values_.empty(); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the elements from top to bottom without popping them.
  /// @return The elements, top of the stack first.
  [[nodiscard]] std::vector<T> to_vector() const {
    std::vector<T> values;
    values.reserve(values_.size());
    values_.for_each([&](const T& value) { values.push_back(value); });
    return values;
  }
 private: LinkedList<T> values_;
};

template <typename T> class Queue {
 public:
  void push(T value) { values_.push_back(std::move(value)); }
  std::optional<T> pop() { return values_.pop_front(); }
  T& front() { return values_.front(); }
  bool empty() const noexcept { return values_.empty(); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the elements from front to back without dequeuing them.
  /// @return The elements, next-to-pop first.
  [[nodiscard]] std::vector<T> to_vector() const { return values_.to_vector(); }
 private: DoublyLinkedList<T> values_;
};

template <typename T> class DoubleEndedQueue {
 public:
  void push_front(T value) { values_.push_front(std::move(value)); }
  void push_back(T value) { values_.push_back(std::move(value)); }
  std::optional<T> pop_front() { return values_.pop_front(); }
  std::optional<T> pop_back() { return values_.pop_back(); }
  T& front() { return values_.front(); }
  T& back() { return values_.back(); }
  bool empty() const noexcept { return values_.empty(); }
  std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the elements from front to back without removing them.
  /// @return The elements in deque order.
  [[nodiscard]] std::vector<T> to_vector() const { return values_.to_vector(); }
 private: DoublyLinkedList<T> values_;
};

/// @brief Fixed-capacity FIFO over the C datamunge_dstruct_CircularBuffer.
template <typename T>
class CircularBuffer {
 public:
  explicit CircularBuffer(std::size_t capacity) {
    datamunge_dstruct_CircularBuffer* c = nullptr;
    base::check(datamunge_dstruct_CircularBuffer_create(detail::element_type<T>(), capacity, &c));
    handle_.reset(c);
  }
  /// @brief Appends @p value unless full.
  /// @return False (value dropped) when full.
  bool push(T value) {
    detail::Slot<T> slot;
    ::new (static_cast<void*>(slot.bytes)) T(std::move(value));
    if (datamunge_dstruct_CircularBuffer_push(handle_.get(), slot.bytes)) return true;
    slot.get()->~T();
    return false;
  }
  std::optional<T> pop() {
    auto* c = handle_.get();
    return detail::relocate_out<T>([c](void* out) { return datamunge_dstruct_CircularBuffer_pop(c, out); });
  }
  bool empty() const noexcept { return size() == 0; }
  bool full() const noexcept { return size() == capacity(); }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_CircularBuffer_size(handle_.get()) : 0; }
  std::size_t capacity() const noexcept { return handle_ ? datamunge_dstruct_CircularBuffer_capacity(handle_.get()) : 0; }
 private:
  base::Handle<datamunge_dstruct_CircularBuffer, &datamunge_dstruct_CircularBuffer_free> handle_;
};

/// @brief Fixed-size packed bit array over the C datamunge_dstruct_BitArray.
class BitArray {
 public:
  explicit BitArray(std::size_t bits) {
    datamunge_dstruct_BitArray* b = nullptr;
    base::check(datamunge_dstruct_BitArray_create(bits, &b));
    handle_.reset(b);
  }
  std::size_t size() const noexcept { return handle_ ? datamunge_dstruct_BitArray_size(handle_.get()) : 0; }
  /// @throws std::out_of_range "BitArray index out of range".
  bool at(std::size_t index) const { int value = 0; base::check(datamunge_dstruct_BitArray_get(handle_.get(), index, &value)); return value != 0; }
  /// @throws std::out_of_range "BitArray index out of range".
  void set(std::size_t index, bool value = true) { base::check(datamunge_dstruct_BitArray_set(handle_.get(), index, value ? 1 : 0)); }
  /// @throws std::out_of_range "BitArray index out of range".
  void flip(std::size_t index) { base::check(datamunge_dstruct_BitArray_flip(handle_.get(), index)); }
  /// @brief The C bit array.
  datamunge_dstruct_BitArray* c_handle() const noexcept { return handle_.get(); }
 private:
  base::Handle<datamunge_dstruct_BitArray, &datamunge_dstruct_BitArray_free> handle_;
};

}  // namespace datamunge::dstruct
