/// @file berlekamp.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/berlekamp.h).

#include <datamunge/algorithms/berlekamp.h>
#include <datamunge/algorithms/berlekamp.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

std::vector<std::int64_t> berlekamp_roots(const BPoly& f, std::int64_t p, std::uint64_t seed) {
    std::int64_t* roots = nullptr;
    std::size_t   count = 0;
    base::check(datamunge_algorithms_berlekamp_roots(f.data(), f.size(), p, seed, &roots, &count));
    base::CBuffer<std::int64_t> owned(roots);
    return std::vector<std::int64_t>(roots, roots + count);
}

} // namespace datamunge::algorithms
