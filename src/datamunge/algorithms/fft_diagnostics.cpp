/// @file fft_diagnostics.cpp
/// @brief FFT diagnostics, spectra and convolution (wrapper over the C API in fft_diagnostics.h).

#include <datamunge/algorithms/fft_diagnostics.hpp>

#include <datamunge/algorithms/fft_diagnostics.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

/// @brief C view of complex samples (layout-compatible).
const datamunge_algorithms_c128* cdata(const std::vector<std::complex<double>>& x) {
    return reinterpret_cast<const datamunge_algorithms_c128*>(x.data());
}

/// @brief One-element column.
std::vector<double> one(double v) { return std::vector<double>{v}; }

} // namespace

std::vector<std::complex<double>> dft_reference(const std::vector<std::complex<double>>& x, bool inverse) {
    std::vector<std::complex<double>> out(x.size());
    base::check(datamunge_algorithms_dft_reference(cdata(x), x.size(), inverse,
                                                   reinterpret_cast<datamunge_algorithms_c128*>(out.data())));
    return out;
}

dstruct::DataFrame fft_diagnostics(const std::vector<std::complex<double>>& x) {
    datamunge_algorithms_FftDiagnostics d{};
    base::check(datamunge_algorithms_fft_diagnostics(cdata(x), x.size(), &d));
    dstruct::DataFrame out;
    out.add_column("length", one(d.length));
    out.add_column("max_dft_error", one(d.max_dft_error));
    out.add_column("relative_dft_error", one(d.relative_dft_error));
    out.add_column("max_inverse_error", one(d.max_inverse_error));
    out.add_column("relative_inverse_error", one(d.relative_inverse_error));
    out.add_column("time_energy", one(d.time_energy));
    out.add_column("frequency_energy_over_n", one(d.frequency_energy_over_n));
    out.add_column("relative_energy_error", one(d.relative_energy_error));
    return out;
}

dstruct::DataFrame fft_spectrum(const std::vector<double>& x, double fs, std::size_t n, FftWindow window) {
    datamunge_algorithms_FftSpectrum s{};
    base::check(datamunge_algorithms_fft_spectrum(x.data(), x.size(), fs, n,
                                                  static_cast<datamunge_algorithms_FftWindow>(window), &s));
    const auto column = [&](const double* p) { return std::vector<double>(p, p + s.bins); };
    dstruct::DataFrame out;
    try {
        out.add_column("bin", column(s.bin));
        out.add_column("frequency", column(s.frequency));
        out.add_column("real", column(s.real));
        out.add_column("imaginary", column(s.imaginary));
        out.add_column("magnitude", column(s.magnitude));
        out.add_column("amplitude", column(s.amplitude));
        out.add_column("mean_square", column(s.mean_square));
    } catch (...) {
        datamunge_algorithms_FftSpectrum_clear(&s);
        throw;
    }
    datamunge_algorithms_FftSpectrum_clear(&s);
    return out;
}

std::vector<double> fft_linear_convolution(const std::vector<double>& a, const std::vector<double>& b) {
    double* p = nullptr;
    std::size_t n = 0;
    base::check(datamunge_algorithms_fft_linear_convolution(a.data(), a.size(), b.data(), b.size(), &p, &n));
    std::vector<double> out;
    try {
        out.assign(p, p + n);
    } catch (...) {
        datamunge_free(p);
        throw;
    }
    datamunge_free(p);
    return out;
}

} // namespace datamunge::algorithms
