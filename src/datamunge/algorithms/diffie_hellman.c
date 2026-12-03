/** @file diffie_hellman.c
 *  @brief Toy arithmetic exchange composition and bounded exact prime-field power cycles.
 */
#include <datamunge/algorithms/diffie_hellman.h>
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_DhPowerCycle_free(datamunge_algorithms_DhPowerCycle* cycle) {
  if (!cycle) return;
  datamunge_free(cycle->values);
  memset(cycle, 0, sizeof *cycle);
}

datamunge_status datamunge_algorithms_dh_public_key(uint64_t g, uint64_t secret, uint64_t p, uint64_t* out) {
  return datamunge_algorithms_mod_pow(g, secret, p, out);
}

datamunge_status datamunge_algorithms_dh_shared_secret(uint64_t peer_public, uint64_t secret, uint64_t p,
                                                       uint64_t* out) {
  return datamunge_algorithms_mod_pow(peer_public, secret, p, out);
}

datamunge_status datamunge_algorithms_dh_exchange(uint64_t g, uint64_t a, uint64_t b, uint64_t p,
                                                  datamunge_algorithms_DhExchange* out) {
  datamunge_algorithms_DhExchange x;
  x.generator = g;
  x.modulus   = p;
  DATAMUNGE_TRY(datamunge_algorithms_dh_public_key(g, a, p, &x.alice_public));
  DATAMUNGE_TRY(datamunge_algorithms_dh_public_key(g, b, p, &x.bob_public));
  DATAMUNGE_TRY(datamunge_algorithms_dh_shared_secret(x.bob_public, a, p, &x.alice_shared));
  DATAMUNGE_TRY(datamunge_algorithms_dh_shared_secret(x.alice_public, b, p, &x.bob_shared));
  *out = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dh_power_cycle(uint64_t g, uint64_t p, size_t max_order,
                                                     datamunge_algorithms_DhPowerCycle* out) {
  if (!datamunge_algorithms_is_probable_prime(p) || g == 0 || g >= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dh_power_cycle: prime p and 1<=g<p required");
  const size_t max_size = (size_t)PTRDIFF_MAX / sizeof(uint64_t);
  uint64_t* values      = NULL;
  size_t size = 0, capacity = 0;
  uint64_t value = 1;
  do {
    if ((max_order && size >= max_order) || size == max_size) {
      datamunge_free(values);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dh_power_cycle: actual order cap or capacity");
    }
    if (size == capacity) {
      size_t next = capacity ? (capacity > max_size / 2 ? max_size : capacity * 2) : 16;
      uint64_t* grown = (uint64_t*)datamunge_realloc(values, next * sizeof(uint64_t));
      if (!grown) {
        datamunge_free(values);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "dh_power_cycle: out of memory");
      }
      values   = grown;
      capacity = next;
    }
    values[size++] = value;
    datamunge_status s = datamunge_algorithms_mul_mod(value, g, p, &value);
    if (s != DATAMUNGE_OK) {
      datamunge_free(values);
      return s;
    }
  } while (value != 1);
  out->modulus     = p;
  out->generator   = g;
  out->order       = size;
  out->values      = values;
  out->value_count = size;
  return DATAMUNGE_OK;
}
