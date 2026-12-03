/** @file bernstein_vazirani.c
 *  @brief Bernstein-Vazirani on the state-vector simulator (quantum_sim.h).
 */
#include <datamunge/algorithms/bernstein_vazirani.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>

datamunge_status datamunge_algorithms_bernstein_vazirani(int n, size_t secret, size_t* out) {
  /* std::vector<std::complex<double>> holds at most PTRDIFF_MAX / 16 elements. */
  if (n < 0 || n >= 64 || ((size_t)1 << n) > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_c128))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const size_t size = (size_t)1 << n;
  datamunge_algorithms_c128* s = (datamunge_algorithms_c128*)datamunge_alloc(size * sizeof *s);
  if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "bernstein_vazirani: out of memory");
  datamunge_algorithms_qstate_zero(s, size);
  for (int q = 0; q < n; ++q) datamunge_algorithms_h_gate(s, size, q);
  for (size_t x = 0; x < size; ++x) {
    /* f(x) = parity of (x & secret) */
    size_t masked = x & secret;
    int parity = 0;
    while (masked) {
      parity ^= 1;
      masked &= masked - 1;
    }
    if (parity) { /* phase oracle */
      s[x].re = -s[x].re;
      s[x].im = -s[x].im;
    }
  }
  for (int q = 0; q < n; ++q) datamunge_algorithms_h_gate(s, size, q);
  *out = datamunge_algorithms_most_probable(s, size);
  datamunge_free(s);
  return DATAMUNGE_OK;
}
