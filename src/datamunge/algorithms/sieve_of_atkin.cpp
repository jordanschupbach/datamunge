/// @file sieve_of_atkin.cpp
/// @brief C++ wrappers over the C sieve API (algorithms/sieve_of_atkin.h).

#include <datamunge/algorithms/primality.hpp>
#include <datamunge/algorithms/sieve_of_atkin.h>
#include <datamunge/algorithms/sieve_of_atkin.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

SieveWork to_cpp(const datamunge_algorithms_SieveWork& w) {
    SieveWork out;
    out.limit           = w.limit;
    out.primes          = w.primes;
    out.lattice_points  = w.lattice_points;
    out.toggles         = w.toggles;
    out.square_removals = w.square_removals;
    out.crossings       = w.crossings;
    return out;
}

}  // namespace

std::vector<std::uint64_t> atkin_primes(std::uint64_t limit) {
    std::uint64_t* data  = nullptr;
    std::size_t    count = 0;
    base::check(datamunge_algorithms_atkin_primes(limit, &data, &count));
    base::CBuffer<std::uint64_t> owned(data);
    return std::vector<std::uint64_t>(data, data + count);
}

std::uint64_t atkin_form_representations(std::uint64_t n, AtkinForm form) {
    return datamunge_algorithms_atkin_form_representations(n, static_cast<datamunge_algorithms_AtkinForm>(form));
}

bool atkin_form_for(std::uint64_t n, AtkinForm& form) {
    datamunge_algorithms_AtkinForm f;
    if (!datamunge_algorithms_atkin_form_for(n, &f)) return false;
    form = static_cast<AtkinForm>(f);
    return true;
}

SieveWork atkin_sieve_work(std::uint64_t limit) {
    datamunge_algorithms_SieveWork w;
    base::check(datamunge_algorithms_atkin_sieve_work(limit, &w));
    return to_cpp(w);
}

SieveWork eratosthenes_sieve_work(std::uint64_t limit) {
    datamunge_algorithms_SieveWork w;
    base::check(datamunge_algorithms_eratosthenes_sieve_work(limit, &w));
    return to_cpp(w);
}

double logarithmic_integral(double x) {
    double out;
    base::check(datamunge_algorithms_logarithmic_integral(x, &out));
    return out;
}

double riemann_prime_count(double x) {
    double out;
    base::check(datamunge_algorithms_riemann_prime_count(x, &out));
    return out;
}

}  // namespace datamunge::algorithms
