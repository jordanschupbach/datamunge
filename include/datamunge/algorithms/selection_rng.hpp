#pragma once
/// @file selection_rng.hpp
/// @brief Shared historical xorshift selection stream, not a cryptographic generator.
#include <datamunge/algorithms/selection_rng.h>

#include <cstddef>
#include <cstdint>
namespace datamunge::algorithms::detail {
/// @brief Invocation-owned historical selection engine with a nonzero fallback seed.
/// @par Example
/// @code
/// dm::algorithms::detail::SelRng r{1};
/// (void)r;
/// @endcode
struct SelRng {
  std::uint64_t s; ///< Actual mutable xorshift state.

  /// @brief Initialize exact historical state; zero uses the fixed nonzero fallback.
  /// @param seed Complete unsigned seed.
  /// @par Example
  /// @code
  /// dm::algorithms::detail::SelRng r{0};
  /// (void)r;
  /// @endcode
  explicit SelRng(std::uint64_t seed) : s(datamunge_algorithms_SelRng_init(seed).s) {}
  /// @brief Advance the actual13/7/17 xorshift transition.
  /// @return Actual next64-bit word.
  /// @par Example
  /// @code
  /// dm::algorithms::detail::SelRng r{1};
  /// (void)r.next();
  /// @endcode
  std::uint64_t next() {
    datamunge_algorithms_SelRng r{s};
    const std::uint64_t v = datamunge_algorithms_SelRng_next(&r);
    s = r.s;
    return v;
  }
  /// @brief Draw one actual top53-bit half-open unit fraction.
  /// @return Actual double in[0,1), not a continuous-uniform mathematical draw.
  /// @par Example
  /// @code
  /// dm::algorithms::detail::SelRng r{1};
  /// (void)r.uniform();
  /// @endcode
  double uniform() {
    datamunge_algorithms_SelRng r{s};
    const double v = datamunge_algorithms_SelRng_uniform(&r);
    s = r.s;
    return v;
  }
  /// @brief Preserve the historical modulo-index primitive.
  /// @param n Strictly positive modulus, required by callers.
  /// @return Actual next word modulo n; modulo bias is not removed.
  /// @par Example
  /// @code
  /// dm::algorithms::detail::SelRng r{1};
  /// (void)r.below(3);
  /// @endcode
  std::size_t below(std::size_t n) {
    datamunge_algorithms_SelRng r{s};
    const std::size_t v = datamunge_algorithms_SelRng_below(&r, n);
    s = r.s;
    return v;
  }
};
} // namespace datamunge::algorithms::detail
