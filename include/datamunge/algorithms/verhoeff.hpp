#pragma once
/// @file verhoeff.hpp
/// @brief Checked native verhoeff and actual producing diagnostics.
#include <array>
#include <cstddef>
#include <datamunge/algorithms/verhoeff.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace datamunge::algorithms {
namespace detail {
// Dihedral-group D5 multiplication table.
/// @brief Return the immutable canonical Verhoeff lookup table.
inline const std::array<std::array<int, 10>, 10>& verhoeff_d() {
  /// @brief Canonical immutable Verhoeff lookup coefficients.
  static const std::array<std::array<int, 10>, 10> d = {
      {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
       {1, 2, 3, 4, 0, 6, 7, 8, 9, 5},
       {2, 3, 4, 0, 1, 7, 8, 9, 5, 6},
       {3, 4, 0, 1, 2, 8, 9, 5, 6, 7},
       {4, 0, 1, 2, 3, 9, 5, 6, 7, 8},
       {5, 9, 8, 7, 6, 0, 4, 3, 2, 1},
       {6, 5, 9, 8, 7, 1, 0, 4, 3, 2},
       {7, 6, 5, 9, 8, 2, 1, 0, 4, 3},
       {8, 7, 6, 5, 9, 3, 2, 1, 0, 4},
       {9, 8, 7, 6, 5, 4, 3, 2, 1, 0}}};
  return d;
}
// Position-dependent permutation table.
/// @brief Return the immutable canonical Verhoeff lookup table.
inline const std::array<std::array<int, 10>, 8>& verhoeff_p() {
  /// @brief Canonical immutable Verhoeff lookup coefficients.
  static const std::array<std::array<int, 10>, 8> p = {
      {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
       {1, 5, 7, 6, 2, 8, 3, 0, 9, 4},
       {5, 8, 0, 3, 7, 9, 6, 1, 4, 2},
       {8, 9, 1, 6, 0, 4, 3, 5, 2, 7},
       {9, 4, 5, 3, 1, 2, 6, 8, 7, 0},
       {4, 2, 8, 6, 5, 7, 3, 9, 0, 1},
       {2, 7, 9, 3, 8, 0, 6, 4, 1, 5},
       {7, 0, 4, 6, 9, 1, 3, 2, 5, 8}}};
  return p;
}
// Multiplicative inverse in D5.
/// @brief Return the immutable canonical Verhoeff lookup table.
inline const std::array<int, 10>& verhoeff_inv() {
  /// @brief Canonical immutable Verhoeff lookup coefficients.
  static const std::array<int, 10> inv = {0, 4, 3, 2, 1, 5, 6, 7, 8, 9};
  return inv;
}
} // namespace detail
/// @brief One actual right-to-left Verhoeff table transition.
/// @par Example
/// @code
/// dm::algorithms::VerhoeffStep r{};
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VerhoeffStep {
  std::size_t position{0}; ///< Actual right-to-left offset.
  int         digit{0};    ///< Actual input decimal digit.
  int         permuted{0}; ///< Actual permutation lookup result.
  int         before{0};   ///< Actual D5 accumulator before multiplication.
  int         after{0};    ///< Actual D5 accumulator after multiplication.
};
/// @brief Actual Verhoeff producer states and result.
/// @par Example
/// @code
/// auto r=dm::algorithms::verhoeff_trace("236");
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VerhoeffWork {
  std::vector<VerhoeffStep> steps;          ///< Complete actual digit transitions.
  int                       residue{0};     ///< Actual final D5 accumulator.
  int                       check_digit{0}; ///< Inverse of actual residue, for payload generation.
  bool valid{false}; ///< Validation mode only: nonempty decimal input has residue0.
};
/// @brief Run the Verhoeff D5 table producer with actual transitions.
/// Leading zeros preserved; empty payload generates0, empty full number is invalid. O(length) work/storage. No Unicode parsing, punctuation stripping or shared state.
/// @param text ASCII decimal bytes, at most1000000.
/// @param validation False generates payload check digit with permutation offset1; true validates full text with offset0.
/// @return Actual residue, check digit and complete transitions.
/// @throws std::invalid_argument Nondecimal byte.
/// @throws std::length_error Input exceeds1000000 bytes.
/// @par Example
/// @code
/// auto r=dm::algorithms::verhoeff_trace("236"); //check_digit3
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline VerhoeffWork verhoeff_trace(const std::string& text, bool validation = false) {
  datamunge_algorithms_VerhoeffWork c{};
  base::check(datamunge_algorithms_verhoeff_trace(base::text(text), validation ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_VerhoeffWork* p;
    ~Free() { datamunge_algorithms_VerhoeffWork_free(p); }
  } guard{&c};
  VerhoeffWork r;
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.position, s.digit, s.permuted, s.before, s.after});
  }
  r.residue     = c.residue;
  r.check_digit = c.check_digit;
  r.valid       = c.valid != 0;
  return r;
}
/// @brief Generate the ASCII decimal payload check digit.
/// @param payload Decimal text, empty allowed.
/// @return Integer digit in[0,9].
/// @throws std::invalid_argument Nondecimal text.
/// @throws std::length_error Input exceeds1000000 bytes.
/// @par Example
/// @code
/// int digit=dm::algorithms::verhoeff_check_digit("236"); //3
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline int verhoeff_check_digit(const std::string& payload) {
  int out = 0;
  base::check(datamunge_algorithms_verhoeff_check_digit(base::text(payload), &out));
  return out;
}
/// @brief Validate a complete ASCII decimal Verhoeff number.
/// @param full Full number including final check digit.
/// @return False for empty, nondecimal text or nonzero residue.
/// @throws std::length_error Input exceeds1000000 bytes.
/// @par Example
/// @code
/// bool valid=dm::algorithms::verhoeff_validate("2363"); //true
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline bool verhoeff_validate(const std::string& full) {
  int out = 0;
  base::check(datamunge_algorithms_verhoeff_validate(base::text(full), &out));
  return out != 0;
}
/// @brief Actual exhaustive single-substitution and adjacent-swap detection.
/// @par Example
/// @code
/// auto r=dm::algorithms::verhoeff_detection("236");
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VerhoeffDetection {
  std::string full;                     ///< Payload plus actual check digit.
  std::size_t substitutions{0};         ///< Actual distinct single-digit mutations tested.
  std::size_t substitutions_caught{0};  ///< Actual rejected mutations.
  std::size_t transpositions{0};        ///< Actual unequal adjacent swaps tested.
  std::size_t transpositions_caught{0}; ///< Actual rejected swaps.
};
/// @brief Enumerate and validate the actual original error-detection cohort.
/// O(length^2) validation work; equal adjacent digits are excluded because swapping them changes nothing. Detecting these classes does not provide cryptographic integrity.
/// @param payload ASCII decimal payload, at most10000 bytes.
/// @return Owned checked number and actual detection counts.
/// @throws std::invalid_argument Nondecimal payload.
/// @throws std::length_error Payload exceeds10000 bytes.
/// @par Example
/// @code
/// auto r=dm::algorithms::verhoeff_detection("236");
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline VerhoeffDetection verhoeff_detection(const std::string& payload) {
  datamunge_algorithms_VerhoeffDetection c{};
  base::check(datamunge_algorithms_verhoeff_detection(base::text(payload), &c));
  struct Free {
    datamunge_algorithms_VerhoeffDetection* p;
    ~Free() { datamunge_algorithms_VerhoeffDetection_free(p); }
  } guard{&c};
  VerhoeffDetection r;
  r.full.assign(c.full, c.full_size);
  r.substitutions         = c.substitutions;
  r.substitutions_caught  = c.substitutions_caught;
  r.transpositions        = c.transpositions;
  r.transpositions_caught = c.transpositions_caught;
  return r;
}

} // namespace datamunge::algorithms
