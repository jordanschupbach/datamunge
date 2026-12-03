#pragma once

/// @file fft.hpp
/// @brief Copy-owned radix-2 Cooley-Tukey FFT and a Bluestein transform for any length, with an
///        unnormalized forward and 1/N inverse.
#include <datamunge/algorithms/fft.h>
#include <datamunge/base/bridge.hpp>

#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

namespace fft_detail {
/// @brief Views std::complex<double> storage as the layout-compatible C pair.
/// @param z Pointer to complex values (array-of-two-doubles layout, [complex.numbers]).
/// @return The same storage as C pairs.
inline datamunge_algorithms_c128* c(std::complex<double>* z) noexcept {
  return reinterpret_cast<datamunge_algorithms_c128*>(z);
}
} // namespace fft_detail

/// @brief Tests the nonzero power-of-two domain accepted by the radix-2 transform.
/// @param n Integer length, including zero.
/// @return True exactly for 1,2,4,8,...; false for zero. Work/storage O(1).
/// @par Example
/// @code
/// std::print("{} {}\n", dm::algorithms::is_power_of_two(8),
///            dm::algorithms::is_power_of_two(0)); // true false
/// @endcode
inline bool is_power_of_two(std::size_t n) {
  return datamunge_algorithms_is_power_of_two(n);
}

/// @brief Forward or inverse complex DFT using iterative radix-2 butterflies.
/// The forward uses exp(-2*pi*i*k*t/N) with no scaling. Inverse uses the positive
/// exponent and divides by N. Bit reversal followed by log2(N) passes costs O(N log N)
/// time; the by-value working vector uses O(N) storage. Input lvalues are copied and
/// unchanged, rvalues can donate storage; no shared mutable state. Empty returns empty
/// and a singleton is identity. Finite arithmetic has roundoff; nonfinite values or
/// overflow are propagated, not validated by this low-level transform.
/// @param a Owned working samples; nonempty length must be a power of two.
/// @param inverse False (default) for forward; true for normalized inverse.
/// @return Owned N complex coefficients in standard unshifted bin order, or inverse samples.
/// @throws std::invalid_argument Nonempty length is not a power of two.
/// @par Example
/// @code
/// const auto x=dm::algorithms::fft({{1,0},{2,0},{3,0},{4,0}});
/// std::print("{:.0f} {:.0f}\n",x[1].real(),x[1].imag()); // -2 2
/// @endcode
/// @par References
/// - Cooley and Tukey (1965), An algorithm for the machine calculation of complex Fourier series.
///   https://doi.org/10.1090/S0025-5718-1965-0178586-1
/// @see fft_real(), fft_diagnostics()
inline std::vector<std::complex<double>> fft(
    std::vector<std::complex<double>> a,
    bool                              inverse = false) {
  base::check(datamunge_algorithms_fft(fft_detail::c(a.data()), a.size(), inverse));
  return a;
}

/// @brief Forward FFT of real samples, returning the full N-bin complex transform.
/// Unlike a packed rfft, this does not discard the conjugate negative-frequency half.
/// Empty input returns empty. Samples are borrowed unchanged; output owns its storage.
/// Work O(N log N), storage O(N); no shared mutable state or nonfinite-value validation.
/// @param x Real samples, length zero or a power of two.
/// @return N complex coefficients; for finite real input X[N-k]=conj(X[k]) up to roundoff.
/// @throws std::invalid_argument Nonempty length is not a power of two.
/// @par Example
/// @code
/// const auto x=dm::algorithms::fft_real({1,0,-1,0});
/// std::print("{} {:.0f}\n",x.size(),x[1].real()); // 4 2
/// @endcode
/// @par References
/// - Cooley and Tukey (1965). https://doi.org/10.1090/S0025-5718-1965-0178586-1
/// @see fft(), fft_spectrum()
inline std::vector<std::complex<double>> fft_real(const std::vector<double>& x) {
  std::vector<std::complex<double>> a(x.size());
  base::check(datamunge_algorithms_fft_real(x.data(), x.size(), fft_detail::c(a.data())));
  return a;
}

/// @brief Forward or inverse DFT of any length, by Bluestein's chirp-z algorithm.
/// Same conventions as fft(): the forward uses exp(-2*pi*i*k*t/N) with no scaling and the
/// inverse divides by N. Powers of two go straight to fft(). Other lengths are rewritten as a
/// convolution with the chirp exp(-i*pi*k^2/N) and evaluated with power-of-two transforms of
/// length at least 2N-1, so the cost is O(N log N) for every N. The chirp phase uses k^2 mod 2N
/// to keep it accurate for long inputs. Empty input returns empty.
/// @param a Owned samples of any length.
/// @param inverse False (default) for forward; true for normalized inverse.
/// @return Owned N complex coefficients in standard unshifted bin order, or inverse samples.
/// @par Example
/// @code
/// const auto x = dm::algorithms::dft_any_length({{1, 0}, {2, 0}, {3, 0}});
/// std::print("{:.1f} {:.3f}\n", x[1].real(), x[1].imag()); // -1.5 0.866
/// @endcode
/// @par References
/// - L. I. Bluestein (1970). "A linear filtering approach to the computation of discrete
///   Fourier transform." IEEE Transactions on Audio and Electroacoustics 18(4), 451-455.
///   https://doi.org/10.1109/TAU.1970.1162132
/// @see fft()
inline std::vector<std::complex<double>> dft_any_length(
    std::vector<std::complex<double>> a,
    bool                              inverse = false) {
  base::check(datamunge_algorithms_dft_any_length(fft_detail::c(a.data()), a.size(), inverse));
  return a;
}

} // namespace datamunge::algorithms
