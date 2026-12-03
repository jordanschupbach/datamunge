/// @file goertzel.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/goertzel.h).
#include <datamunge/algorithms/goertzel.h>
#include <datamunge/algorithms/goertzel.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

datamunge_algorithms_GoertzelFrequencyMode c_mode(GoertzelFrequencyMode mode) {
    return static_cast<datamunge_algorithms_GoertzelFrequencyMode>(mode);
}

GoertzelRun convert(const datamunge_algorithms_GoertzelRun& r) {
    GoertzelRun out;
    out.sample_count    = r.sample_count;
    out.bin_indexed     = r.bin_indexed;
    out.frequency_mode  = static_cast<GoertzelFrequencyMode>(r.frequency_mode);
    out.selected_bin    = r.selected_bin;
    out.bin             = r.bin;
    out.has_coefficient = r.has_coefficient;
    out.omega           = r.omega;
    out.coefficient     = r.coefficient;
    out.s1              = r.s1;
    out.s2              = r.s2;
    out.power           = r.power;
    out.sample_updates  = r.sample_updates;
    return out;
}

struct TraceOwner {
    datamunge_algorithms_GoertzelTrace t{};
    ~TraceOwner() { datamunge_algorithms_GoertzelTrace_free(&t); }
};

GoertzelTrace convert(const datamunge_algorithms_GoertzelTrace& t) {
    GoertzelTrace out;
    out.run = convert(t.run);
    out.events.reserve(t.event_count);
    for (std::size_t i = 0; i < t.event_count; ++i) {
        const auto& e = t.events[i];
        out.events.push_back(
            {static_cast<GoertzelEventKind>(e.kind), e.index, e.input, e.before_s1, e.before_s2, e.value});
    }
    return out;
}

std::vector<double> take(double* data, std::size_t n) {
    b::CBuffer<double> owned(data);
    return std::vector<double>(data, data + n);
}
} // namespace

double goertzel_power(const std::vector<double>& x, double target_freq, double sample_rate) {
    return goertzel_run(x, target_freq, sample_rate).power;
}

double goertzel_power_bin(const std::vector<double>& x, std::size_t k) { return goertzel_bin_run(x, k).power; }

double goertzel_power_at_frequency(const std::vector<double>& x, double target_freq, double sample_rate) {
    return goertzel_run(x, target_freq, sample_rate, GoertzelFrequencyMode::unrounded).power;
}

GoertzelRun goertzel_run(const std::vector<double>& x, double target_freq, double sample_rate,
                         GoertzelFrequencyMode mode) {
    datamunge_algorithms_GoertzelRun r{};
    b::check(datamunge_algorithms_goertzel_run(x.data(), x.size(), target_freq, sample_rate, c_mode(mode), &r));
    return convert(r);
}

GoertzelRun goertzel_bin_run(const std::vector<double>& x, std::size_t k) {
    datamunge_algorithms_GoertzelRun r{};
    b::check(datamunge_algorithms_goertzel_bin_run(x.data(), x.size(), k, &r));
    return convert(r);
}

GoertzelTrace goertzel_trace(const std::vector<double>& x, double target_freq, double sample_rate,
                             GoertzelFrequencyMode mode, std::size_t max_records) {
    TraceOwner o;
    b::check(datamunge_algorithms_goertzel_trace(x.data(), x.size(), target_freq, sample_rate, c_mode(mode),
                                                 max_records, &o.t));
    return convert(o.t);
}

GoertzelTrace goertzel_bin_trace(const std::vector<double>& x, std::size_t k, std::size_t max_records) {
    TraceOwner o;
    b::check(datamunge_algorithms_goertzel_bin_trace(x.data(), x.size(), k, max_records, &o.t));
    return convert(o.t);
}

std::vector<double> sinusoid_signal(std::size_t n, double sample_rate, const std::vector<Sinusoid>& terms,
                                    std::size_t max_samples) {
    std::vector<datamunge_algorithms_Sinusoid> c;
    c.reserve(terms.size());
    for (const auto& t : terms) c.push_back({t.frequency_hz, t.amplitude, t.phase_radians});
    double* data = nullptr;
    b::check(datamunge_algorithms_sinusoid_signal(n, sample_rate, c.data(), c.size(), max_samples, &data));
    return take(data, n);
}

std::vector<double> dtmf_signal(char key, std::size_t n, double sample_rate, std::size_t max_samples) {
    double* data = nullptr;
    b::check(datamunge_algorithms_dtmf_signal(key, n, sample_rate, max_samples, &data));
    return take(data, n);
}

DtmfPeaks dtmf_peaks(const std::vector<double>& x, double sample_rate, GoertzelFrequencyMode mode) {
    datamunge_algorithms_DtmfPeaks p{};
    b::check(datamunge_algorithms_dtmf_peaks(x.data(), x.size(), sample_rate, c_mode(mode), &p));
    DtmfPeaks out;
    for (std::size_t i = 0; i < 8; ++i) {
        out.target_hz[i] = p.target_hz[i];
        out.responses[i] = convert(p.responses[i]);
    }
    out.row            = p.row;
    out.column         = p.column;
    out.candidate      = p.candidate;
    out.sample_updates = p.sample_updates;
    return out;
}
} // namespace datamunge::algorithms
