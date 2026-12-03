#pragma once
/// @file element.hpp
/// @brief Internal bridge from the dstruct C++ templates to the type-erased C containers of
///        datamunge/dstruct/containers.h: element types for any T, comparator / hash trampolines
///        and relocation helpers.
///
/// Elements live in C storage as real C++ objects: they are constructed with placement new and
/// moved with the relocate callback (move-construct, then destroy the source). Relocation is
/// noexcept; a T whose move constructor throws terminates, as it would inside std::vector.
/// Comparator, hash and equality functors are stateless here (they are default-constructed for
/// every call, exactly as the containers default-constructed them before), so the C object never
/// points back into a C++ object that may move.

#include <datamunge/base/bridge.hpp>
#include <datamunge/dstruct/containers.h>

#include <cstddef>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

namespace datamunge::dstruct::detail {

/// @brief Whether T is plain bytes for the C containers (memcpy copy/relocate, no destructor).
template <class T>
inline constexpr bool trivially_relocatable = std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>;

/// @brief Whether value-initialisation of T is all-zero bytes (so init may be NULL).
template <class T>
inline constexpr bool zero_initialisable = std::is_arithmetic_v<T> || std::is_pointer_v<T> || std::is_enum_v<T>;

/// @brief Default-constructs a T in raw storage.
template <class T>
datamunge_status init_element(void* dst, void*) {
  if constexpr (std::is_default_constructible_v<T>) {
    return base::guard([&] { ::new (dst) T(); });
  } else {
    (void)dst;
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "dstruct: element type is not default-constructible");
  }
}

/// @brief Copy-constructs a T in raw storage.
template <class T>
datamunge_status copy_element(void* dst, const void* src, void*) {
  if constexpr (std::is_copy_constructible_v<T>) {
    return base::guard([&] { ::new (dst) T(*static_cast<const T*>(src)); });
  } else {
    (void)dst;
    (void)src;
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "dstruct: element type is not copy-constructible");
  }
}

/// @brief Moves a T into raw storage and destroys the source.
template <class T>
void relocate_element(void* dst, void* src, void*) noexcept {
  T* source = static_cast<T*>(src);
  ::new (dst) T(std::move(*source));
  source->~T();
}

/// @brief Destroys a T.
template <class T>
void destroy_element(void* object, void*) noexcept {
  static_cast<T*>(object)->~T();
}

/// @brief The C element type describing T.
/// @return A pointer to a static descriptor.
template <class T>
const datamunge_dstruct_ElementType* element_type() noexcept {
  static const datamunge_dstruct_ElementType type = [] {
    datamunge_dstruct_ElementType t{};
    t.size  = sizeof(T);
    t.align = alignof(T);
    if constexpr (!zero_initialisable<T>)
      t.init = &init_element<T>;
    if constexpr (!trivially_relocatable<T>) {
      t.copy     = &copy_element<T>;
      t.relocate = &relocate_element<T>;
      t.destroy  = &destroy_element<T>;
    }
    return t;
  }();
  return &type;
}

/// @brief datamunge_dstruct_Less over a default-constructed Compare.
template <class T, class Compare>
datamunge_status less(const void* a, const void* b, int* result, void*) {
  return base::guard([&] { *result = Compare{}(*static_cast<const T*>(a), *static_cast<const T*>(b)) ? 1 : 0; });
}

/// @brief datamunge_dstruct_Equal over a default-constructed Equal.
template <class T, class Equal>
datamunge_status equal(const void* a, const void* b, int* result, void*) {
  return base::guard([&] { *result = Equal{}(*static_cast<const T*>(a), *static_cast<const T*>(b)) ? 1 : 0; });
}

/// @brief datamunge_dstruct_Equal using operator==.
template <class T>
datamunge_status equal_op(const void* a, const void* b, int* result, void*) {
  return base::guard([&] { *result = (*static_cast<const T*>(a) == *static_cast<const T*>(b)) ? 1 : 0; });
}

/// @brief datamunge_dstruct_Hash over a default-constructed Hash.
template <class T, class Hash>
datamunge_status hash(const void* value, std::size_t* result, void*) {
  return base::guard([&] { *result = static_cast<std::size_t>(Hash{}(*static_cast<const T*>(value))); });
}

/// @brief Raw, suitably aligned storage for one T.
template <class T>
struct Slot {
  alignas(T) unsigned char bytes[sizeof(T)]; ///< The storage.
  /// @brief The object constructed in the storage.
  T* get() noexcept { return std::launder(reinterpret_cast<T*>(bytes)); }
};

/// @brief Constructs a T from @p args and hands it to a C insertion that relocates it on success.
/// @param push Called with the object's address; returns the C status.
/// @param args Constructor arguments.
template <class T, class Push, class... Args>
void relocate_in(Push&& push, Args&&... args) {
  Slot<T> slot;
  ::new (static_cast<void*>(slot.bytes)) T(std::forward<Args>(args)...);
  const datamunge_status status = std::forward<Push>(push)(static_cast<void*>(slot.bytes));
  if (status != DATAMUNGE_OK) {
    slot.get()->~T();
    base::check(status);
  }
}

/// @brief Runs a C removal that relocates an element into raw storage.
/// @param pop Called with the storage; returns nonzero when an element was produced.
/// @return The element, or std::nullopt.
template <class T, class Pop>
std::optional<T> relocate_out(Pop&& pop) {
  Slot<T> slot;
  if (!std::forward<Pop>(pop)(static_cast<void*>(slot.bytes)))
    return std::nullopt;
  std::optional<T> result(std::move(*slot.get()));
  slot.get()->~T();
  return result;
}

/// @brief An owning C handle that copies through the C @p Copy function.
template <class T, void (*Free)(T*), datamunge_status (*Copy)(const T*, T**)>
class CopyHandle : public base::Handle<T, Free> {
 public:
  CopyHandle() = default;
  /// @brief Takes ownership of @p p.
  explicit CopyHandle(T* p) noexcept : base::Handle<T, Free>(p) {}
  /// @brief Deep copy through Copy.
  CopyHandle(const CopyHandle& other) : base::Handle<T, Free>() {
    if (other) {
      T* copy = nullptr;
      base::check(Copy(other.get(), &copy));
      this->reset(copy);
    }
  }
  /// @brief Deep copy-assignment (strong guarantee).
  CopyHandle& operator=(const CopyHandle& other) {
    if (this != &other) {
      CopyHandle copy(other);
      *this = std::move(copy);
    }
    return *this;
  }
  CopyHandle(CopyHandle&&) noexcept            = default;
  CopyHandle& operator=(CopyHandle&&) noexcept = default;
  ~CopyHandle()                                = default;
};

} // namespace datamunge::dstruct::detail
