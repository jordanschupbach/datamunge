/** @file vector_clock.c
 *  @brief Checked vector clock updates and causal comparisons. */
#include <datamunge/algorithms/vector_clock.h>
#include <limits.h>
#include <string.h>

datamunge_status datamunge_algorithms_vc_check_size(size_t n) {
  if (n > DATAMUNGE_ALGORITHMS_VECTOR_CLOCK_MAX_SIZE) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "clock size");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vc_validate(const int* v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (v[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative clock counter");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vc_event(int* v, size_t n, size_t pid) {
  DATAMUNGE_TRY(datamunge_algorithms_vc_validate(v, n));
  if (pid >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clock pid");
  if (v[pid] == INT_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "clock overflow");
  ++v[pid];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vc_receive(int* v, size_t n, size_t pid, const int* message, size_t message_n) {
  DATAMUNGE_TRY(datamunge_algorithms_vc_validate(v, n));
  DATAMUNGE_TRY(datamunge_algorithms_vc_validate(message, message_n));
  if (n != message_n || pid >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clock shape/pid");
  if ((v[pid] < message[pid] ? message[pid] : v[pid]) == INT_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "clock overflow");
  for (size_t i = 0; i < n; ++i) v[i] = v[i] < message[i] ? message[i] : v[i];
  ++v[pid];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vc_happens_before(const int* a, size_t na, const int* b, size_t nb, int* out) {
  DATAMUNGE_TRY(datamunge_algorithms_vc_validate(a, na));
  DATAMUNGE_TRY(datamunge_algorithms_vc_validate(b, nb));
  if (na != nb) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clock shape");
  int strict = 0;
  for (size_t i = 0; i < na; ++i) {
    if (a[i] > b[i]) {
      *out = 0;
      return DATAMUNGE_OK;
    }
    if (a[i] < b[i]) strict = 1;
  }
  *out = strict;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vc_concurrent(const int* a, size_t na, const int* b, size_t nb, int* out) {
  int ab = 0, ba = 0;
  DATAMUNGE_TRY(datamunge_algorithms_vc_happens_before(a, na, b, nb, &ab));
  if (ab) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(datamunge_algorithms_vc_happens_before(b, nb, a, na, &ba));
  if (ba) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  *out = !(na == nb && (na == 0 || memcmp(a, b, na * sizeof(int)) == 0));
  return DATAMUNGE_OK;
}
