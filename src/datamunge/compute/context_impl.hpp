#pragma once
/// @file context_impl.hpp
/// @brief Private bridge for library code implementing C++ facades over C compute operations.

#include <datamunge/compute/context.hpp>

namespace datamunge::compute::detail {

/// @brief Access native handles without changing the C++ ownership model.
struct ContextAccess {
  /// @brief Borrow the native context for the lifetime of its C++ owner.
  /// @param owner Context keeping the native state alive.
  /// @return Borrowed native context.
  static datamunge_compute_Context* context(const Context& owner) noexcept {
    return owner.state_.get();
  }

  /// @brief Borrow a native buffer view for the lifetime of its C++ owner.
  /// @param owner Buffer keeping the allocation alive.
  /// @return Borrowed byte range, including the source offset.
  static datamunge_compute_Buffer buffer(const Buffer& owner) noexcept {
    return {owner.allocation_.get(), owner.offset_, owner.size_};
  }

  /// @brief Consume one native allocation reference and return its owning C++ view.
  /// @param owned Byte range carrying one owned allocation reference.
  /// @return Buffer owning that reference.
  /// @throws std::bad_alloc Could not allocate the shared owner; releases the native reference.
  static Buffer take_buffer(datamunge_compute_Buffer owned) {
    Buffer buffer;
    buffer.allocation_.reset(owned.allocation, [](datamunge_compute_Allocation* allocation) {
      datamunge_compute_Buffer owner{allocation, 0, 0};
      datamunge_compute_Buffer_release(&owner);
    });
    buffer.offset_ = owned.offset;
    buffer.size_ = owned.size;
    return buffer;
  }
};

} // namespace datamunge::compute::detail
