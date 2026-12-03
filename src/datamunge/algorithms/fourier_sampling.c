/** @file fourier_sampling.c
 *  @brief Fourier sampling circuit, fast Walsh-Hadamard transform and measurement sampling.
 */
#include <datamunge/algorithms/fourier_sampling.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdbool.h>

/** @brief Qubit count of a power-of-two truth-table size. */
static datamunge_status qubits_for(size_t size, const char* who, int* n) {
  if (size == 0 || (size & (size - 1)) != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: the truth table size must be a power of two", who);
  int k = 0;
  while (!((size >> k) & 1)) ++k;
  *n = k;
  return DATAMUNGE_OK;
}

/** @brief Population count. */
static int popcount(size_t x) {
  int c = 0;
  while (x) {
    x &= x - 1;
    ++c;
  }
  return c;
}

datamunge_status datamunge_algorithms_parity_truth_table(int n, size_t secret, int* out) {
  if (n < 0 || n > 30) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parity_truth_table: n must be 0 to 30");
  if (secret >> n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parity_truth_table: secret has bits above n");
  const size_t size = (size_t)1 << n;
  for (size_t x = 0; x < size; ++x) out[x] = popcount(x & secret) & 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fourier_sampling_state(const int* truth_table, size_t size,
                                                             datamunge_algorithms_c128* psi) {
  int n = 0;
  DATAMUNGE_TRY(qubits_for(size, "fourier_sampling_state", &n));
  datamunge_algorithms_qstate_zero(psi, size);
  for (int q = 0; q < n; ++q) datamunge_algorithms_h_gate(psi, size, q);
  for (size_t x = 0; x < size; ++x)
    if (truth_table[x] & 1) {
      psi[x].re = -psi[x].re;
      psi[x].im = -psi[x].im;
    }
  for (int q = 0; q < n; ++q) datamunge_algorithms_h_gate(psi, size, q);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_walsh_spectrum(const int* truth_table, size_t size, double* F) {
  int n = 0;
  DATAMUNGE_TRY(qubits_for(size, "walsh_spectrum", &n));
  for (size_t x = 0; x < size; ++x) F[x] = (truth_table[x] & 1) ? -1.0 : 1.0;
  for (size_t h = 1; h < size; h <<= 1)
    for (size_t i = 0; i < size; i += 2 * h)
      for (size_t j = i; j < i + h; ++j) {
        const double a = F[j], b = F[j + h];
        F[j] = a + b;
        F[j + h] = a - b;
      }
  const double scale = ldexp(1.0, -n);
  for (size_t x = 0; x < size; ++x) F[x] *= scale;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_measure_shots(const datamunge_algorithms_c128* state, size_t size, size_t shots,
                                                    uint64_t seed, size_t* out) {
  double* cumulative = NULL;
  if (size) {
    cumulative = (double*)datamunge_alloc(size * sizeof(double));
    if (!cumulative) return datamunge_error(DATAMUNGE_NO_MEMORY, "measure_shots: out of memory");
  }
  double total = 0.0;
  for (size_t i = 0; i < size; ++i) cumulative[i] = total += state[i].re * state[i].re + state[i].im * state[i].im;
  if (!(total > 0.0)) {
    datamunge_free(cumulative);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "measure_shots: the state has zero norm");
  }
  if (isinf(total)) {
    /* An infinite draw lies past every finite cumulative weight: the clamp picks the last index. */
    for (size_t k = 0; k < shots; ++k) out[k] = size - 1;
    datamunge_free(cumulative);
    return DATAMUNGE_OK;
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t k = 0; k < shots; ++k) {
    double u;
    const datamunge_status s = datamunge_random_uniform(&source, 0.0, total, &u);
    if (s != DATAMUNGE_OK) {
      datamunge_free(cumulative);
      return s;
    }
    /* upper_bound: first index with cumulative > u */
    size_t lo = 0, hi = size;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (u < cumulative[mid]) hi = mid;
      else lo = mid + 1;
    }
    out[k] = lo < size - 1 ? lo : size - 1;
  }
  datamunge_free(cumulative);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bernstein_vazirani_classical(int n, datamunge_algorithms_FourierOracle oracle,
                                                                   void* user, size_t* out) {
  size_t s = 0;
  for (int i = 0; i < n; ++i) {
    int v = 0;
    DATAMUNGE_TRY(oracle(user, (size_t)1 << i, &v));
    if (v & 1) s |= (size_t)1 << i;
  }
  *out = s;
  return DATAMUNGE_OK;
}
