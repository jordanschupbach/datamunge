/// @file number_theory_more.cpp
/// @brief Lucas sequences and probable-prime tests (wrapper over
///        datamunge/algorithms/number_theory_more.h).

#include <datamunge/algorithms/number_theory_more.h>
#include <datamunge/algorithms/number_theory_more.hpp>
#include <datamunge/base/bridge.hpp>

#include <cstdint>

namespace datamunge::algorithms {

int jacobi_symbol(long long a, std::uint64_t n) {
    int out = 0;
    base::check(datamunge_algorithms_jacobi_symbol(a, n, &out));
    return out;
}

SelfridgeParameters selfridge_parameters(std::uint64_t n) {
    datamunge_algorithms_SelfridgeParameters c{};
    base::check(datamunge_algorithms_selfridge_parameters(n, &c));
    SelfridgeParameters out;
    out.D              = c.D;
    out.P              = c.P;
    out.Q              = c.Q;
    out.perfect_square = c.perfect_square;
    return out;
}

LucasTerms lucas_sequence_mod(std::uint64_t k, long long P, long long Q, std::uint64_t n) {
    datamunge_algorithms_LucasTerms c{};
    base::check(datamunge_algorithms_lucas_sequence_mod(k, P, Q, n, &c));
    return LucasTerms{c.U, c.V, c.Qk};
}

bool lucas_probable_prime(std::uint64_t n) { return datamunge_algorithms_lucas_probable_prime(n); }

bool strong_lucas_probable_prime(std::uint64_t n) { return datamunge_algorithms_strong_lucas_probable_prime(n); }

bool baillie_psw(std::uint64_t n) { return datamunge_algorithms_baillie_psw(n); }

} // namespace datamunge::algorithms
