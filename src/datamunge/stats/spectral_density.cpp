/// @file spectral_density.cpp
/// @brief Welch, multitaper and coherence estimates (wrappers over the C API in spectral_density.h).

#include <datamunge/stats/spectral_density.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/spectral_density.h>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ records.
namespace {

/// @brief C Welch options.
datamunge_stats_WelchOptions to_c(const WelchOptions& o) {
    return {o.sampling_rate,
            o.segment_length,
            o.overlap.has_value(),
            o.overlap.value_or(0),
            o.fft_length,
            static_cast<datamunge_stats_SpectralWindow>(o.window),
            static_cast<datamunge_stats_SegmentDetrend>(o.detrend),
            static_cast<datamunge_stats_SpectralScaling>(o.scaling),
            static_cast<datamunge_stats_SegmentAverage>(o.average),
            o.confidence};
}

/// @brief Copies @p n values of a C array.
std::vector<double> copy(const double* p, std::size_t n) { return std::vector<double>(p, p + n); }

/// @brief Takes a C estimate (released by the caller).
SpectralEstimate from_c(const datamunge_stats_SpectralEstimate& e) {
    SpectralEstimate out;
    out.frequencies = copy(e.frequencies, e.bins);
    out.density = copy(e.density, e.bins);
    out.lower = copy(e.lower, e.bins);
    out.upper = copy(e.upper, e.bins);
    out.degrees_of_freedom = copy(e.degrees_of_freedom, e.bins);
    out.averaged = e.averaged;
    return out;
}

/// @brief Releases a C estimate on scope exit.
struct EstimateGuard {
    datamunge_stats_SpectralEstimate* p; ///< The estimate.
    ~EstimateGuard() { datamunge_stats_SpectralEstimate_free(p); }
};

} // namespace

SpectralEstimate welch_spectrum(const std::vector<double>& x, const WelchOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_SpectralEstimate e{};
    base::check(datamunge_stats_welch_spectrum(x.data(), x.size(), &o, &e));
    const EstimateGuard guard{&e};
    return from_c(e);
}

DpssTapers dpss_tapers(std::size_t n, double time_bandwidth, std::size_t count) {
    datamunge_stats_DpssTapers t{};
    base::check(datamunge_stats_dpss_tapers(n, time_bandwidth, count, &t));
    struct Guard {
        datamunge_stats_DpssTapers* p;
        ~Guard() { datamunge_stats_DpssTapers_free(p); }
    } guard{&t};
    DpssTapers out;
    out.tapers = linalg::DenseMatrix<double>(t.n, t.count, copy(t.tapers, t.n * t.count));
    out.concentrations = copy(t.concentrations, t.count);
    return out;
}

SpectralEstimate multitaper_spectrum(const std::vector<double>& x, const MultitaperOptions& options) {
    const datamunge_stats_MultitaperOptions o{options.sampling_rate, options.time_bandwidth, options.tapers,
                                              options.adaptive,      options.fft_length,     options.demean,
                                              options.confidence,    options.max_iterations};
    datamunge_stats_SpectralEstimate e{};
    base::check(datamunge_stats_multitaper_spectrum(x.data(), x.size(), &o, &e));
    const EstimateGuard guard{&e};
    return from_c(e);
}

Coherence welch_coherence(const std::vector<double>& x, const std::vector<double>& y, const WelchOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_Coherence c{};
    base::check(datamunge_stats_welch_coherence(x.data(), x.size(), y.data(), y.size(), &o, &c));
    struct Guard {
        datamunge_stats_Coherence* p;
        ~Guard() { datamunge_stats_Coherence_free(p); }
    } guard{&c};
    Coherence out;
    out.frequencies = copy(c.frequencies, c.bins);
    out.coherence = copy(c.coherence, c.bins);
    out.phase = copy(c.phase, c.bins);
    out.threshold = c.threshold;
    out.segments = c.segments;
    return out;
}

} // namespace datamunge::stats
