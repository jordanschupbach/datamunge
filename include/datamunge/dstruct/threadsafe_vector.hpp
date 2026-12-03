#pragma once
/// @file threadsafe_vector.hpp
/// @brief Lock-guarded vector and a block-parallel apply, backed by the C
///        datamunge_dstruct_ThreadSafeVector and datamunge_dstruct_parallel_blocks.

#include <cstddef>
#include <exception>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <datamunge/base/bridge.hpp>
#include <datamunge/dstruct/element.hpp>
#include <datamunge/dstruct/threadsafe_vector.h>

namespace datamunge::dstruct {

/// @brief A vector whose every operation takes an internal reader-writer lock, so one instance
///        can be shared between threads. Reads return copies; no reference escapes the lock.
/// @tparam T Element type.
template <typename T>
class ThreadSafeVector {
 public:
  using value_type = T;                                    ///< Element type.
  using size_type  = typename std::vector<T>::size_type;   ///< Count type.

  /// @brief An empty vector.
  ThreadSafeVector() : handle_(create()) {}
  /// @brief A vector holding @p values.
  explicit ThreadSafeVector(std::vector<T> values) : ThreadSafeVector() { append(values); }
  /// @brief A vector holding the listed values.
  ThreadSafeVector(std::initializer_list<T> init) : ThreadSafeVector() {
    reserve(init.size());
    for (const auto& value : init) push_back(value);
  }
  /// @brief Copies @p other (under its shared lock).
  ThreadSafeVector(const ThreadSafeVector& other) {
    datamunge_dstruct_ThreadSafeVector* copy = nullptr;
    base::check(datamunge_dstruct_ThreadSafeVector_copy(other.handle_.get(), &copy));
    handle_.reset(copy);
  }
  /// @brief Takes @p other's elements; @p other stays a usable, empty vector.
  ThreadSafeVector(ThreadSafeVector&& other) noexcept : handle_(create()) {
    datamunge_dstruct_ThreadSafeVector_swap(handle_.get(), other.handle_.get());
  }
  /// @brief Replaces the contents with a copy of @p other's.
  ThreadSafeVector& operator=(const ThreadSafeVector& other) {
    if (this != &other) {
      ThreadSafeVector copy(other);
      datamunge_dstruct_ThreadSafeVector_swap(handle_.get(), copy.handle_.get());
    }
    return *this;
  }
  /// @brief Takes @p other's elements; @p other is left empty.
  ThreadSafeVector& operator=(ThreadSafeVector&& other) noexcept {
    if (this != &other) {
      datamunge_dstruct_ThreadSafeVector_swap(handle_.get(), other.handle_.get());
      datamunge_dstruct_ThreadSafeVector_clear(other.handle_.get());
    }
    return *this;
  }
  ~ThreadSafeVector() = default;

  /// @brief Whether the vector is empty.
  [[nodiscard]] bool empty() const { return size() == 0; }
  /// @brief Number of elements.
  [[nodiscard]] size_type size() const { return datamunge_dstruct_ThreadSafeVector_size(handle_.get()); }
  /// @brief Grows the capacity to at least @p capacity.
  void reserve(size_type capacity) { base::check(datamunge_dstruct_ThreadSafeVector_reserve(handle_.get(), capacity)); }
  /// @brief Destroys every element.
  void clear() { datamunge_dstruct_ThreadSafeVector_clear(handle_.get()); }
  /// @brief Appends a copy of @p value.
  void push_back(const T& value) { emplace_back(value); }
  /// @brief Appends @p value (moved).
  void push_back(T&& value) { emplace_back(std::move(value)); }
  /// @brief Appends an element constructed from @p args (constructed before locking).
  template <typename... Args>
  void emplace_back(Args&&... args) {
    auto* v = handle_.get();
    detail::relocate_in<T>([v](void* slot) { return datamunge_dstruct_ThreadSafeVector_push_back(v, slot); },
                           std::forward<Args>(args)...);
  }
  /// @brief Appends copies of @p values (all or nothing).
  void append(const std::vector<T>& values) {
    base::check(datamunge_dstruct_ThreadSafeVector_append(handle_.get(), values.data(), values.size()));
  }
  /// @brief Copy of element @p index.
  /// @throws std::out_of_range "ThreadSafeVector::at index out of range".
  [[nodiscard]] T at(size_type index) const {
    detail::Slot<T> slot;
    base::check(datamunge_dstruct_ThreadSafeVector_get(handle_.get(), index, slot.bytes));
    T result(std::move(*slot.get()));
    slot.get()->~T();
    return result;
  }
  /// @brief Replaces element @p index with a copy of @p value.
  /// @throws std::out_of_range "ThreadSafeVector::set index out of range".
  void set(size_type index, const T& value) { replace(index, value); }
  /// @brief Replaces element @p index with @p value (moved).
  /// @throws std::out_of_range "ThreadSafeVector::set index out of range".
  void set(size_type index, T&& value) { replace(index, std::move(value)); }
  /// @brief Removes and returns the last element, or nullopt when empty.
  [[nodiscard]] std::optional<T> pop_back() {
    auto* v = handle_.get();
    return detail::relocate_out<T>([v](void* out) { return datamunge_dstruct_ThreadSafeVector_pop_back(v, out) != 0; });
  }
  /// @brief A copy of all elements, taken under one shared lock.
  [[nodiscard]] std::vector<T> snapshot() const {
    datamunge_dstruct_DynamicArray* copy = nullptr;
    base::check(datamunge_dstruct_ThreadSafeVector_snapshot(handle_.get(), &copy));
    const base::Handle<datamunge_dstruct_DynamicArray, &datamunge_dstruct_DynamicArray_free> owner(copy);
    const std::size_t n = datamunge_dstruct_DynamicArray_size(copy);
    T* items = static_cast<T*>(datamunge_dstruct_DynamicArray_data(copy));
    std::vector<T> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(std::move(items[i]));
    return out;
  }
  /// @brief The C vector (borrowed).
  [[nodiscard]] datamunge_dstruct_ThreadSafeVector* c_handle() const noexcept { return handle_.get(); }

 private:
  using Handle = base::Handle<datamunge_dstruct_ThreadSafeVector, &datamunge_dstruct_ThreadSafeVector_free>;
  static Handle create() {
    datamunge_dstruct_ThreadSafeVector* v = nullptr;
    base::check(datamunge_dstruct_ThreadSafeVector_create(detail::element_type<T>(), &v));
    return Handle(v);
  }
  template <class V>
  void replace(size_type index, V&& value) {
    auto* v = handle_.get();
    detail::relocate_in<T>([v, index](void* slot) { return datamunge_dstruct_ThreadSafeVector_set(v, index, slot); },
                           std::forward<V>(value));
  }
  Handle handle_;
};

/// @brief Applies @p fun to a snapshot of @p values in parallel and returns the results in order.
///
/// The snapshot is split into blocks of @p blocksize (at least 1) handed to up to @p ncores
/// worker threads (at least 1). If @p fun throws, the remaining blocks are skipped and the
/// first exception is rethrown here.
/// @param values The input vector.
/// @param fun Called as fun(const T&) for every element; may run concurrently.
/// @param ncores Maximum worker threads.
/// @param blocksize Elements per block.
/// @return fun's results in input order.
template <typename T, typename Func>
auto apply(const ThreadSafeVector<T>& values, Func&& fun, std::size_t ncores, std::size_t blocksize)
    -> std::vector<std::decay_t<std::invoke_result_t<Func&, const T&>>> {
  using result_type = std::decay_t<std::invoke_result_t<Func&, const T&>>;
  const auto snapshot = values.snapshot();
  std::vector<result_type> result(snapshot.size());
  auto fn = std::forward<Func>(fun);
  struct Context {
    const std::vector<T>* input;
    std::vector<result_type>* output;
    decltype(fn)* body;
    std::mutex lock;          // guards error
    std::exception_ptr error; // first exception thrown by a worker
  } context{&snapshot, &result, &fn, {}, nullptr};
  const datamunge_status status = datamunge_dstruct_parallel_blocks(
      snapshot.size(), ncores, blocksize,
      [](std::size_t begin, std::size_t end, void* raw) -> datamunge_status {
        auto& c = *static_cast<Context*>(raw);
        const datamunge_status s = base::guard([&] {
          for (std::size_t i = begin; i < end; ++i) (*c.output)[i] = std::invoke(*c.body, (*c.input)[i]);
        });
        // guard() parks the exception in this worker's thread-local slot; hand it to the caller.
        if (auto e = std::exchange(base::detail::pending_exception, nullptr)) {
          const std::lock_guard<std::mutex> hold(c.lock);
          if (!c.error) c.error = std::move(e);
        }
        return s;
      },
      &context);
  if (context.error) std::rethrow_exception(context.error);
  base::check(status);
  return result;
}

} // namespace datamunge::dstruct
