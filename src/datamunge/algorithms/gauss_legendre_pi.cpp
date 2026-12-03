/// @file gauss_legendre_pi.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/gauss_legendre_pi.h).
#include <datamunge/algorithms/gauss_legendre_pi.h>
#include <datamunge/algorithms/gauss_legendre_pi.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

GaussLegendreState convert(const datamunge_algorithms_GaussLegendreState& s) { return {s.a, s.b, s.t, s.p}; }

GaussLegendreRun convert(const datamunge_algorithms_GaussLegendreRun& r) {
    GaussLegendreRun out;
    out.value                         = r.value;
    out.iterations                    = r.iterations;
    out.initial                       = convert(r.initial);
    out.final                         = convert(r.final);
    out.work.square_roots             = r.work.square_roots;
    out.work.arithmetic_means         = r.work.arithmetic_means;
    out.work.geometric_means          = r.work.geometric_means;
    out.work.correction_updates       = r.work.correction_updates;
    out.work.power_updates            = r.work.power_updates;
    out.work.estimate_evaluations     = r.work.estimate_evaluations;
    out.first_unchanged_estimate      = r.first_unchanged_estimate;
    out.first_unchanged_mean_state    = r.first_unchanged_mean_state;
    return out;
}

struct TraceOwner {
    datamunge_algorithms_GaussLegendreTrace t{};
    ~TraceOwner() { datamunge_algorithms_GaussLegendreTrace_free(&t); }
};
} // namespace

int gauss_legendre_pi_limit() { return datamunge_algorithms_gauss_legendre_pi_limit(); }

std::size_t gauss_legendre_pi_trace_records(int iterations) {
    std::size_t out = 0;
    b::check(datamunge_algorithms_gauss_legendre_pi_trace_records(iterations, &out));
    return out;
}

GaussLegendreRun gauss_legendre_pi_run(int iterations) {
    datamunge_algorithms_GaussLegendreRun r{};
    b::check(datamunge_algorithms_gauss_legendre_pi_run(iterations, &r));
    return convert(r);
}

GaussLegendreTrace gauss_legendre_pi_trace(int iterations, std::size_t max_records) {
    TraceOwner o;
    b::check(datamunge_algorithms_gauss_legendre_pi_trace(iterations, max_records, &o.t));
    GaussLegendreTrace out;
    out.run = convert(o.t.run);
    out.steps.reserve(o.t.step_count);
    for (std::size_t i = 0; i < o.t.step_count; ++i) {
        const auto& s = o.t.steps[i];
        out.steps.push_back({s.iteration, convert(s.before), convert(s.after), s.correction, s.estimate,
                             s.estimate_changed, s.mean_state_changed});
    }
    out.captured_records = o.t.captured_records;
    return out;
}

/// @brief Declared in datamunge/algorithms/pi_and_cordic.hpp.
double gauss_legendre_pi(int iterations) {
    double out = 0;
    b::check(datamunge_algorithms_gauss_legendre_pi(iterations, &out));
    return out;
}

PiReferenceAccuracy pi_reference_accuracy(double value) {
    datamunge_algorithms_PiReferenceAccuracy a{};
    b::check(datamunge_algorithms_pi_reference_accuracy(value, &a));
    PiReferenceAccuracy out;
    out.rounded_reference      = a.rounded_reference;
    out.wider_reference        = a.wider_reference;
    out.rounded_absolute_error = a.rounded_absolute_error;
    out.wider_absolute_error   = a.wider_absolute_error;
    out.rounded_ulp_offset     = a.rounded_ulp_offset;
    out.rounded_log10_error    = a.rounded_log10_error;
    out.wider_log10_error      = a.wider_log10_error;
    out.has_rounded_log_error  = a.has_rounded_log_error;
    out.has_wider_log_error    = a.has_wider_log_error;
    out.wider_has_more_bits    = a.wider_has_more_bits;
    return out;
}
} // namespace datamunge::algorithms
