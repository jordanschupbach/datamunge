/// @file diffie_hellman.cpp
/// @brief C++ wrappers over the C Diffie-Hellman API (diffie_hellman.h).
#include <datamunge/algorithms/diffie_hellman.h>
#include <datamunge/algorithms/diffie_hellman.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
std::uint64_t dh_public_key(std::uint64_t g, std::uint64_t secret, std::uint64_t p) {
  std::uint64_t out;
  base::check(datamunge_algorithms_dh_public_key(g, secret, p, &out));
  return out;
}
std::uint64_t dh_shared_secret(std::uint64_t peer_public, std::uint64_t secret, std::uint64_t p) {
  std::uint64_t out;
  base::check(datamunge_algorithms_dh_shared_secret(peer_public, secret, p, &out));
  return out;
}
DhExchange dh_exchange(std::uint64_t g, std::uint64_t a, std::uint64_t b, std::uint64_t p) {
  datamunge_algorithms_DhExchange x;
  base::check(datamunge_algorithms_dh_exchange(g, a, b, p, &x));
  return {x.generator, x.modulus, x.alice_public, x.bob_public, x.alice_shared, x.bob_shared};
}
DhPowerCycle dh_power_cycle(std::uint64_t g, std::uint64_t p, std::size_t max_order) {
  datamunge_algorithms_DhPowerCycle c{};
  base::check(datamunge_algorithms_dh_power_cycle(g, p, max_order, &c));
  struct Release {
    datamunge_algorithms_DhPowerCycle* c;
    ~Release() { datamunge_algorithms_DhPowerCycle_free(c); }
  } release{&c};
  DhPowerCycle cycle;
  cycle.modulus   = c.modulus;
  cycle.generator = c.generator;
  cycle.order     = c.order;
  cycle.values.assign(c.values, c.values + c.value_count);
  return cycle;
}
} // namespace datamunge::algorithms
