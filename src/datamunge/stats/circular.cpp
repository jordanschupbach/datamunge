/// @file circular.cpp
/// @brief Circular statistics wrappers over the C implementation (circular.h).
#include <datamunge/stats/circular.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/circular.hpp>

namespace datamunge::stats {
namespace {
/// @brief C options of @p o.
/// @param o C++ options.
/// @return The same fields.
datamunge_stats_CircularTestOptions c_options(const CircularTestOptions& o) { return {o.simulations, o.seed}; }
/// @brief Converts a C test result.
/// @param t C result.
/// @return C++ result.
CircularTest convert(const datamunge_stats_CircularTest& t) { return {t.statistic, t.p_value, t.monte_carlo_p_value}; }
/// @brief Calls a borrowed CDF from C (exceptions are carried by base::guard).
/// @param x Angle in [0, 2 pi).
/// @param out Receives the CDF value.
/// @param user The std::function.
/// @return DATAMUNGE_OK, or an error status with the exception pending.
datamunge_status cdf_trampoline(double x, double* out, void* user) {
    return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(user))(x); });
}
} // namespace

TrigonometricMoment trigonometric_moment(const std::vector<double>& angles, std::size_t order) {
    datamunge_stats_TrigonometricMoment m{};
    base::check(datamunge_stats_trigonometric_moment(angles.data(), angles.size(), order, &m));
    return {m.direction, m.resultant_length, m.cosine, m.sine};
}

CircularSummary circular_summary(const std::vector<double>& angles, double confidence) {
    datamunge_stats_CircularSummary s{};
    base::check(datamunge_stats_circular_summary(angles.data(), angles.size(), confidence, &s));
    return {s.n, s.mean_direction, s.resultant_length, s.circular_variance, s.circular_sd, s.angular_deviation,
            s.second_central_cosine, s.circular_dispersion, s.standard_error, s.lower, s.upper};
}

CircularInterval circular_mean_bootstrap_interval(const std::vector<double>& angles, double confidence,
                                                  std::size_t replicates, std::uint64_t seed) {
    double out[2];
    base::check(datamunge_stats_circular_mean_bootstrap_interval(angles.data(), angles.size(), confidence, replicates,
                                                                 seed, out));
    return {out[0], out[1]};
}

std::vector<double> von_mises_sample(std::size_t n, double mean_direction, double concentration, std::uint64_t seed) {
    std::vector<double> out(n);
    base::check(datamunge_stats_von_mises_sample(n, mean_direction, concentration, seed, out.data()));
    return out;
}

CircularTest rayleigh_test(const std::vector<double>& angles, const CircularTestOptions& options) {
    const auto c = c_options(options);
    datamunge_stats_CircularTest t{};
    base::check(datamunge_stats_rayleigh_test(angles.data(), angles.size(), &c, &t));
    return convert(t);
}

CircularTest rayleigh_test_direction(const std::vector<double>& angles, double direction,
                                     const CircularTestOptions& options) {
    const auto c = c_options(options);
    datamunge_stats_CircularTest t{};
    base::check(datamunge_stats_rayleigh_test_direction(angles.data(), angles.size(), direction, &c, &t));
    return convert(t);
}

CircularTest kuiper_test(const std::vector<double>& angles, const std::function<double(double)>& cdf,
                         const CircularTestOptions& options) {
    const auto c = c_options(options);
    datamunge_stats_CircularTest t{};
    base::check(datamunge_stats_kuiper_test(angles.data(), angles.size(), cdf ? cdf_trampoline : nullptr,
                                            const_cast<void*>(static_cast<const void*>(&cdf)), &c, &t));
    return convert(t);
}

double von_mises_a1(double concentration) {
    double out = 0;
    base::check(datamunge_stats_von_mises_a1(concentration, &out));
    return out;
}

double von_mises_a1_inverse(double resultant_length) {
    double out = 0;
    base::check(datamunge_stats_von_mises_a1_inverse(resultant_length, &out));
    return out;
}

double von_mises_log_likelihood(const std::vector<double>& angles, double mean_direction, double concentration) {
    double out = 0;
    base::check(datamunge_stats_von_mises_log_likelihood(angles.data(), angles.size(), mean_direction, concentration,
                                                         &out));
    return out;
}

double von_mises_cdf(double angle, double mean_direction, double concentration) {
    double out = 0;
    base::check(datamunge_stats_von_mises_cdf(angle, mean_direction, concentration, &out));
    return out;
}

VonMisesFit von_mises_fit(const std::vector<double>& angles, const VonMisesFitOptions& options) {
    const datamunge_stats_VonMisesFitOptions c{options.mean_direction, options.exact_inverse ? 1 : 0,
                                               options.bias_correction ? 1 : 0, options.confidence};
    datamunge_stats_VonMisesFit f{};
    base::check(datamunge_stats_von_mises_fit(angles.data(), angles.size(), &c, &f));
    return {f.n, f.mean_direction, f.concentration, f.mean_se, f.concentration_se, f.resultant_length,
            f.log_likelihood, f.aic, f.mean_lower, f.mean_upper, f.concentration_lower, f.concentration_upper,
            f.rayleigh_p_value, f.boundary != 0, f.vanishing_resultant != 0};
}

} // namespace datamunge::stats
