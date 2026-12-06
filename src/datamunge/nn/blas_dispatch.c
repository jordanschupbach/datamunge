/** @file blas_dispatch.c
 *  @brief Runtime selection of the baseline, AVX2 or AVX-512 BLAS kernel set. */
#include "blas_dispatch.h"

#include "../base/platform/atomic.h"
#include <stdlib.h>
#include <string.h>

/** @brief Runtime capability check and native table for a selectable instruction set. */
typedef struct BlasIsa {
  const char* name;
  const datamunge_nn_BlasKernels* (*get)(void);
  bool (*supported)(void);
} BlasIsa;

#if defined(DATAMUNGE_BLAS_X86) && (defined(__GNUC__) || defined(__clang__))
/** @brief Whether this CPU and OS support AVX-512 F/VL/DQ/BW and FMA. */
static bool cpu_avx512(void) {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("fma");
}

/** @brief Whether this CPU and OS support AVX2 and FMA. */
static bool cpu_avx2(void) {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#endif

/** @brief Candidate sets in descending preference. A null check means universally available. */
static const BlasIsa candidates[] = {
#if defined(DATAMUNGE_BLAS_X86) && (defined(__GNUC__) || defined(__clang__))
    {"avx512", datamunge_nn_blas_avx512, cpu_avx512},
    {"avx2", datamunge_nn_blas_avx2, cpu_avx2},
#endif
    {"generic", datamunge_nn_blas_generic, NULL},
};

/** @brief Current process-wide selection, initialized by the first caller. */
static DATAMUNGE_ATOMIC(const datamunge_nn_BlasKernels*) selected;

/** @brief Whether a candidate can be called safely on this CPU. */
static bool supported(const BlasIsa* isa) {
  return !isa->supported || isa->supported();
}

/** @brief Find a named and supported candidate. */
static const datamunge_nn_BlasKernels* find(const char* name) {
  for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; ++i) {
    const BlasIsa* isa = &candidates[i];
    if (strcmp(name, isa->name) == 0 && supported(isa))
      return isa->get();
  }
  return NULL;
}

/** @brief Apply the environment override, then select the best supported candidate. */
static const datamunge_nn_BlasKernels* detect(void) {
  const char* env = getenv("DATAMUNGE_BLAS_ISA");
  if (env) {
    const datamunge_nn_BlasKernels* isa = find(env);
    if (isa)
      return isa;
  }
  for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; ++i)
    if (supported(&candidates[i]))
      return candidates[i].get();
  return datamunge_nn_blas_generic();
}

const datamunge_nn_BlasKernels* datamunge_nn_blas_kernels(void) {
  const datamunge_nn_BlasKernels* kernels = atomic_load_explicit(&selected, memory_order_acquire);
  if (!kernels) {
    kernels                                  = detect();
    const datamunge_nn_BlasKernels* expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &selected, &expected, kernels, memory_order_acq_rel, memory_order_acquire))
      kernels = expected;
  }
  return kernels;
}

const char* datamunge_nn_blas_isa(void) {
  return datamunge_nn_blas_kernels()->name;
}

bool datamunge_nn_blas_set_isa(const char* name) {
  if (!name)
    return false;
  const datamunge_nn_BlasKernels* kernels = strcmp(name, "auto") == 0 ? detect() : find(name);
  if (!kernels)
    return false;
  atomic_store_explicit(&selected, kernels, memory_order_release);
  return true;
}

const char* datamunge_nn_blas_isa_name(size_t index) {
  for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; ++i)
    if (supported(&candidates[i])) {
      if (index == 0)
        return candidates[i].name;
      --index;
    }
  return NULL;
}
