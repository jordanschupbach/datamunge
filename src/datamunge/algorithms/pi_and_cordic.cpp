/// @file pi_and_cordic.cpp
/// @brief C++ wrappers over the C BBP and Machin pi digits (pi_and_cordic.h); AGM pi and CORDIC live in
///        separate files.

#include <datamunge/algorithms/pi_and_cordic.h>
#include <datamunge/algorithms/pi_and_cordic.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

double bbp_pi_fraction(const int n) {
    double out = 0.0;
    base::check(datamunge_algorithms_bbp_pi_fraction(n, &out));
    return out;
}

std::string bbp_pi_hex_digits(const int n, const int count) {
    char out[13];
    base::check(datamunge_algorithms_bbp_pi_hex_digits(n, count, out));
    return std::string(out);
}

std::string pi_hex_digits(const int count) {
    char* out = nullptr;
    base::check(datamunge_algorithms_pi_hex_digits(count, &out));
    base::CBuffer<char> owned(out);
    return std::string(out);
}

int bbp_pi_hex_digit(int n) { return datamunge_algorithms_bbp_pi_hex_digit(n); }

} // namespace datamunge::algorithms
