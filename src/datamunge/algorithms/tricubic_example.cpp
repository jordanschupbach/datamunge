/// @file tricubic_example.cpp
/// @brief Smooth-volume line experiment (wrapper over datamunge/algorithms/tricubic_interpolation.h).
#include <datamunge/algorithms/tricubic_interpolation.hpp>
namespace datamunge::algorithms {
/// @brief Implement the checked canonical tricubic_example producer; contracts are declared in the matching header.
TricubicExample tricubic_example() {
  constexpr std::size_t n = DATAMUNGE_ALGORITHMS_TRICUBIC_EXAMPLE_POINTS;
  TricubicExample       r;
  r.x.resize(n);
  r.truth.resize(n);
  r.cubic.resize(n);
  r.linear.resize(n);
  base::check(datamunge_algorithms_tricubic_example(r.x.data(), r.truth.data(), r.cubic.data(), r.linear.data()));
  return r;
}
} // namespace datamunge::algorithms
