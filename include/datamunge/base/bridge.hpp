/// @file bridge.hpp
/// @brief Helpers the C++ API uses to wrap the C API: status to exception, owned handles,
///        callbacks that carry C++ exceptions across C frames, and text/view conversions.
///
/// Every C++ wrapper follows the same pattern:
/// @code
///   double mean(std::span<const double> x) {
///     double out;
///     base::check(datamunge_stats_mean_f64(base::cview(x), &out));
///     return out;
///   }
/// @endcode
#pragma once

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

/// @brief C API bridging helpers shared by every C++ wrapper.
namespace datamunge::base {

namespace detail {
/// @brief Exception raised by a C++ callback, held until the C call that ran it returns.
inline thread_local std::exception_ptr pending_exception;
} // namespace detail

/// @brief Throws the C++ exception matching @p status with message @p message.
/// @param status A failure status.
/// @param message The message (from datamunge_last_error()).
[[noreturn]] inline void throw_status(datamunge_status status, const char* message) {
  const std::string what = message ? message : "";
  switch (status) {
    case DATAMUNGE_INVALID_ARGUMENT: throw std::invalid_argument(what);
    case DATAMUNGE_LENGTH_ERROR: throw std::length_error(what);
    case DATAMUNGE_OUT_OF_RANGE: throw std::out_of_range(what);
    case DATAMUNGE_OVERFLOW: throw std::overflow_error(what);
    case DATAMUNGE_LOGIC_ERROR: throw std::logic_error(what);
    case DATAMUNGE_DOMAIN_ERROR: throw std::domain_error(what);
    case DATAMUNGE_UNDERFLOW_ERROR: throw std::underflow_error(what);
    case DATAMUNGE_NO_MEMORY: throw std::bad_alloc();
    case DATAMUNGE_OK: throw std::logic_error("throw_status called with DATAMUNGE_OK");
    default: throw std::runtime_error(what);
  }
}

/// @brief Rethrows a pending callback exception, else throws for a failed @p status.
///
/// A C++ exception thrown inside a callback (see guard()) is rethrown as itself, so the C
/// layer in between is invisible to the caller.
/// @param status The C call's result.
inline void check(datamunge_status status) {
  if (detail::pending_exception) {
    auto e = std::exchange(detail::pending_exception, nullptr);
    std::rethrow_exception(e);
  }
  if (status != DATAMUNGE_OK) throw_status(status, datamunge_last_error());
}

/// @brief Runs callback body @p f for the C layer: exceptions never unwind through C frames.
///
/// Use inside a trampoline: `return base::guard([&] { ...; });`. A body returning
/// datamunge_status passes it through; a void body yields DATAMUNGE_OK. A thrown exception is
/// stored for check() to rethrow, and DATAMUNGE_RUNTIME_ERROR is returned so the C code stops.
/// @param f The callback body.
/// @return The status for the C code.
template <class F>
datamunge_status guard(F&& f) noexcept {
  try {
    if constexpr (std::is_same_v<std::invoke_result_t<F>, datamunge_status>) {
      return std::forward<F>(f)();
    } else {
      std::forward<F>(f)();
      return DATAMUNGE_OK;
    }
  } catch (...) {
    detail::pending_exception = std::current_exception();
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "a callback threw a C++ exception");
  }
}

/// @brief Owns a C object and frees it with @p Free (move-only).
/// @tparam T The C object type.
/// @tparam Free Its release function.
template <class T, void (*Free)(T*)>
class Handle {
public:
  /// @brief An empty handle.
  Handle() noexcept = default;
  /// @brief Takes ownership of @p p.
  /// @param p The object, or null.
  explicit Handle(T* p) noexcept : p_(p) {}
  Handle(const Handle&)            = delete;
  Handle& operator=(const Handle&) = delete;
  /// @brief Moves ownership from @p other.
  /// @param other The source, left empty.
  Handle(Handle&& other) noexcept : p_(std::exchange(other.p_, nullptr)) {}
  /// @brief Releases the current object and takes @p other's.
  /// @param other The source, left empty.
  /// @return This handle.
  Handle& operator=(Handle&& other) noexcept {
    if (this != &other) reset(std::exchange(other.p_, nullptr));
    return *this;
  }
  ~Handle() { reset(); }
  /// @brief The object (may be null).
  /// @return The raw pointer.
  T* get() const noexcept { return p_; }
  /// @brief Gives up ownership.
  /// @return The raw pointer, which the caller must free.
  T* release() noexcept { return std::exchange(p_, nullptr); }
  /// @brief Frees the current object and takes @p p.
  /// @param p The new object, or null.
  void reset(T* p = nullptr) noexcept {
    if (p_) Free(p_);
    p_ = p;
  }
  /// @brief Whether an object is held.
  explicit operator bool() const noexcept { return p_ != nullptr; }

private:
  T* p_ = nullptr;
};

/// @brief Deleter for memory returned by the C API.
struct CFree {
  /// @brief Releases @p p with datamunge_free().
  /// @param p The memory.
  void operator()(void* p) const noexcept { datamunge_free(p); }
};

/// @brief Memory returned by the C API, released with datamunge_free().
template <class T>
using CBuffer = std::unique_ptr<T, CFree>;

/// @brief Views @p s as C text (no copy).
/// @param s The string.
/// @return The view.
inline datamunge_text text(std::string_view s) noexcept { return {s.data(), s.size()}; }

/// @brief Takes ownership of a C API output string and returns it as std::string.
/// @param s A string from the C API (released here), or null for "".
/// @return The contents.
inline std::string take_string(char* s) {
  CBuffer<char> owned(s);
  return s ? std::string(s) : std::string();
}

/// @brief Read-only C vector view of @p x (no copy).
/// @param x The elements.
/// @return The view.
inline datamunge_cvec_f64 cview(std::span<const double> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc cview(std::span<const double>)
inline datamunge_cvec_f32 cview(std::span<const float> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc cview(std::span<const double>)
inline datamunge_cvec_i64 cview(std::span<const std::int64_t> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc cview(std::span<const double>)
inline datamunge_cvec_i32 cview(std::span<const std::int32_t> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc cview(std::span<const double>)
inline datamunge_cvec_u8 cview(std::span<const std::uint8_t> x) noexcept { return {x.data(), x.size(), 1}; }

/// @brief Mutable C vector view of @p x (no copy).
/// @param x The elements.
/// @return The view.
inline datamunge_vec_f64 view(std::span<double> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc view(std::span<double>)
inline datamunge_vec_f32 view(std::span<float> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc view(std::span<double>)
inline datamunge_vec_i64 view(std::span<std::int64_t> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc view(std::span<double>)
inline datamunge_vec_i32 view(std::span<std::int32_t> x) noexcept { return {x.data(), x.size(), 1}; }
/// @copydoc view(std::span<double>)
inline datamunge_vec_u8 view(std::span<std::uint8_t> x) noexcept { return {x.data(), x.size(), 1}; }

} // namespace datamunge::base
