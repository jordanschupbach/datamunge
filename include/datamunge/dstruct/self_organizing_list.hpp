#pragma once
#include <vector>
#include <optional>
#include <utility>
#include <datamunge/dstruct/foundational.hpp>
namespace datamunge::dstruct {
/// @brief List with move-to-front lookup (C datamunge_dstruct_DoublyLinkedList_find_to_front).
template <typename T> class SelfOrganizingList {
 public:
  void push_front(T value) { values_.push_front(std::move(value)); }
  /// @brief Looks up a value and moves it to the front (move-to-front heuristic).
  ///
  /// The elements that were ahead of it keep their relative order behind it; a
  /// miss leaves the list unchanged. Linear in the list's length.
  /// @param value  The value to search for (compared with `==`).
  /// @return A copy of the found value, or std::nullopt.
  std::optional<T> find(const T& value) {
    if (values_.empty()) return std::nullopt;
    datamunge_status status = DATAMUNGE_OK;
    auto* l = values_.c_handle();
    auto found = detail::relocate_out<T>([&](void* out) {
      int hit = 0;
      status = datamunge_dstruct_DoublyLinkedList_find_to_front(l, &value, &detail::equal_op<T>, nullptr, out, &hit);
      return hit;
    });
    base::check(status);
    return found;
  }
  /// @throws std::out_of_range "LinkedList is empty".
  T& front() { return values_.front(); }
  /// @brief Number of stored elements.
  /// @return The element count.
  [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
  /// @brief Copies the elements front to back without reorganizing the list (unlike find()).
  /// @return The elements, most recently found or pushed first.
  [[nodiscard]] std::vector<T> to_vector() const { return values_.to_vector(); }
 private:
  LinkedList<T> values_;
};
}  // namespace datamunge::dstruct
