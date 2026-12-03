/// @file lomb_scargle.cpp
/// @brief Lomb-Scargle periodogram, grid, false-alarm calibration and model (wrappers over the C
///        API in lomb_scargle.h).

#include <datamunge/stats/lomb_scargle.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/lomb_scargle.h>

namespace datamunge::stats {

namespace {
datamunge_stats_LombScargleOptions to_c(const LombScargleOptions& o) {
    return {o.fit_mean ? 1 : 0,
            o.center_data ? 1 : 0,
            static_cast<datamunge_stats_LombScargleNormalization>(o.normalization),
            o.samples_per_peak,
            o.nyquist_factor,
            o.minimum_frequency.has_value() ? 1 : 0,
            o.minimum_frequency.value_or(0.0),
            o.maximum_frequency.has_value() ? 1 : 0,
            o.maximum_frequency.value_or(0.0),
            static_cast<datamunge_stats_FalseAlarmMethod>(o.method)};
}
} // namespace

std::vector<double> lomb_scargle_power(const std::vector<double>& t, const std::vector<double>& y,
                                       const std::vector<double>& dy, const std::vector<double>& frequencies,
                                       const LombScargleOptions& options) {
    const auto o = to_c(options);
    std::vector<double> out(frequencies.size());
    base::check(datamunge_stats_lomb_scargle_power(t.data(), t.size(), y.data(), y.size(), dy.data(), dy.size(),
                                                   frequencies.data(), frequencies.size(), &o, out.data()));
    return out;
}

std::vector<double> lomb_scargle_frequencies(const std::vector<double>& t, const LombScargleOptions& options) {
    const auto o = to_c(options);
    double* f = nullptr;
    std::size_t count = 0;
    base::check(datamunge_stats_lomb_scargle_frequencies(t.data(), t.size(), &o, &f, &count));
    base::CBuffer<double> owned(f);
    return std::vector<double>(f, f + count);
}

double lomb_scargle_false_alarm_probability(double power, const std::vector<double>& t, const std::vector<double>& y,
                                            const std::vector<double>& dy, const LombScargleOptions& options) {
    const auto o = to_c(options);
    double out = 0.0;
    base::check(datamunge_stats_lomb_scargle_false_alarm_probability(power, t.data(), t.size(), y.data(), y.size(),
                                                                     dy.data(), dy.size(), &o, &out));
    return out;
}

double lomb_scargle_false_alarm_level(double probability, const std::vector<double>& t, const std::vector<double>& y,
                                      const std::vector<double>& dy, const LombScargleOptions& options) {
    const auto o = to_c(options);
    double out = 0.0;
    base::check(datamunge_stats_lomb_scargle_false_alarm_level(probability, t.data(), t.size(), y.data(), y.size(),
                                                               dy.data(), dy.size(), &o, &out));
    return out;
}

std::vector<double> lomb_scargle_model(const std::vector<double>& t, const std::vector<double>& y,
                                       const std::vector<double>& dy, double frequency,
                                       const std::vector<double>& t_fit, const LombScargleOptions& options) {
    const auto o = to_c(options);
    std::vector<double> out(t_fit.size());
    base::check(datamunge_stats_lomb_scargle_model(t.data(), t.size(), y.data(), y.size(), dy.data(), dy.size(),
                                                   frequency, t_fit.data(), t_fit.size(), &o, out.data()));
    return out;
}

LombScargleResult lomb_scargle(const std::vector<double>& t, const std::vector<double>& y,
                               const std::vector<double>& dy, const LombScargleOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_LombScargleResult c{};
    base::check(datamunge_stats_lomb_scargle(t.data(), t.size(), y.data(), y.size(), dy.data(), dy.size(), &o, &c));
    LombScargleResult r;
    r.frequencies.assign(c.frequencies, c.frequencies + c.count);
    r.power.assign(c.power, c.power + c.count);
    r.best_frequency = c.best_frequency;
    r.best_power = c.best_power;
    r.false_alarm_probability = c.false_alarm_probability;
    r.offset = c.offset;
    r.amplitude = c.amplitude;
    datamunge_stats_LombScargleResult_free(&c);
    return r;
}

} // namespace datamunge::stats
