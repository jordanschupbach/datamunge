/// @file approximate_counting.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/approximate_counting.h).

#include <datamunge/algorithms/approximate_counting.h>
#include <datamunge/algorithms/approximate_counting.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

/// @brief Raw words from a caller's std::mt19937_64.
datamunge_status engine_next(void* engine, std::uint64_t* out) {
    *out = (*static_cast<std::mt19937_64*>(engine))();
    return DATAMUNGE_OK;
}

} // namespace

MorrisCounter::MorrisCounter(double base) : base_(base) {
    datamunge_algorithms_MorrisCounter c;
    base::check(datamunge_algorithms_MorrisCounter_init(&c, base));
}

void MorrisCounter::increment(std::mt19937_64& rng) {
    datamunge_algorithms_MorrisCounter c{base_, exponent_};
    auto source = datamunge_random_source(engine_next, &rng);
    base::check(datamunge_algorithms_MorrisCounter_increment(&c, &source));
    exponent_ = c.exponent;
}

void MorrisCounter::add(std::uint64_t events, std::mt19937_64& rng) {
    datamunge_algorithms_MorrisCounter c{base_, exponent_};
    auto source = datamunge_random_source(engine_next, &rng);
    base::check(datamunge_algorithms_MorrisCounter_add(&c, events, &source));
    exponent_ = c.exponent;
}

int MorrisCounter::register_bits() const {
    const datamunge_algorithms_MorrisCounter c{base_, exponent_};
    return datamunge_algorithms_MorrisCounter_register_bits(&c);
}

double MorrisCounter::estimate() const {
    const datamunge_algorithms_MorrisCounter c{base_, exponent_};
    return datamunge_algorithms_MorrisCounter_estimate(&c);
}

double morris_variance(double n, double base) { return datamunge_algorithms_morris_variance(n, base); }

std::vector<double> morris_exponent_pmf(std::uint64_t n, double base, std::size_t max_level) {
    double* out = nullptr;
    base::check(datamunge_algorithms_morris_exponent_pmf(n, base, max_level, &out));
    base::CBuffer<double> owned(out);
    return std::vector<double>(out, out + max_level + 1);
}

}  // namespace datamunge::algorithms
