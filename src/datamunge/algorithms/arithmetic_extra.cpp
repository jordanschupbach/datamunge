#include <cstdint>
#include <datamunge/algorithms/arithmetic_extra.hpp>
#include <datamunge/base/bridge.hpp>
#include <vector>

namespace datamunge::algorithms {

std::vector<std::uint64_t> addition_chain(std::uint64_t e) {
  std::uint64_t* p = nullptr;
  std::size_t    n = 0;
  base::check(datamunge_algorithms_addition_chain(e, &p, &n));
  base::CBuffer<std::uint64_t> owned(p);
  return std::vector<std::uint64_t>(p, p + n);
}

} // namespace datamunge::algorithms
