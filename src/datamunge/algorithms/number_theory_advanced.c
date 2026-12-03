/** @file number_theory_advanced.c
 *  @brief AKS verdict forwarding to the traced producer (number_theory_advanced.h). */
#include <datamunge/algorithms/aks.h>
#include <datamunge/algorithms/number_theory_advanced.h>

datamunge_status datamunge_algorithms_aks_is_prime(uint64_t n, bool* out) {
  datamunge_algorithms_AksTrace t;
  DATAMUNGE_TRY(datamunge_algorithms_aks_trace(n, true, &t));
  *out = t.is_prime;
  return DATAMUNGE_OK;
}
