/** @file addition_chain.c
 *  @brief Binary and sliding-window chains, chain validation and chain-driven modular powers,
 *         behind datamunge/algorithms/addition_chain.h. */
#include <datamunge/algorithms/addition_chain.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

static int top_bit(uint64_t e) {
  int t = 63;
  while (((e >> t) & 1U) == 0U) --t;
  return t;
}

static int popcount64(uint64_t e) {
  int c = 0;
  for (; e != 0; e &= e - 1) ++c;
  return c;
}

datamunge_status datamunge_algorithms_binary_chain(uint64_t e, uint64_t** out, size_t* size) {
  return datamunge_algorithms_window_chain(e, 1, out, size);
}

datamunge_status datamunge_algorithms_window_chain(uint64_t e, int k, uint64_t** out, size_t* size) {
  if (e == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "window_chain: e must be at least 1");
  if (k < 1 || k > 16) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "window_chain: k must be in [1, 16]");
  const int top = top_bit(e);
  /* Windows (start bit, odd value) scanned from the top: at most 64. */
  int win_low[64];
  uint64_t win_val[64];
  size_t nwin = 0;
  for (int b = top; b >= 0;) {
    if (((e >> b) & 1U) == 0U) {
      --b;
      continue;
    }
    int low = b - k + 1 < 0 ? 0 : b - k + 1;
    while (((e >> low) & 1U) == 0U) ++low; /* a window ends in a 1 bit */
    win_low[nwin] = low;
    win_val[nwin] = (e >> low) & ((((uint64_t)1) << (b - low + 1)) - 1U);
    ++nwin;
    b = low - 1;
  }
  uint64_t largest = 1;
  for (size_t w = 0; w < nwin; ++w)
    if (largest < win_val[w]) largest = win_val[w];
  /* 1, 2, odd values up to largest (< 2^16), then at most 64 doublings and 64 window additions. */
  const size_t cap = 2 + (size_t)(largest / 2) + 130;
  uint64_t* chain = (uint64_t*)datamunge_alloc(cap * sizeof(uint64_t));
  if (!chain) return datamunge_error(DATAMUNGE_NO_MEMORY, "window_chain: out of memory");
  size_t n = 0;
  chain[n++] = 1;
  if (largest > 1) {
    chain[n++] = 2;
    for (uint64_t odd = 3; odd <= largest; odd += 2) chain[n++] = odd;
  }
  /* Invariant: cur == e >> position. */
  uint64_t cur = win_val[0];
  int position = win_low[0];
  for (size_t w = 1; w < nwin; ++w) {
    for (; position > win_low[w]; --position) chain[n++] = (cur *= 2);
    chain[n++] = (cur += win_val[w]);
  }
  for (; position > 0; --position) chain[n++] = (cur *= 2); /* trailing zero bits */
  /* Sort ascending (insertion sort: the input is two sorted runs) and drop repeats. */
  for (size_t i = 1; i < n; ++i) {
    const uint64_t v = chain[i];
    size_t j = i;
    while (j > 0 && v < chain[j - 1]) {
      chain[j] = chain[j - 1];
      --j;
    }
    chain[j] = v;
  }
  size_t m = 0;
  for (size_t i = 0; i < n; ++i)
    if (m == 0 || chain[m - 1] != chain[i]) chain[m++] = chain[i];
  *out = chain;
  *size = m;
  return DATAMUNGE_OK;
}

int datamunge_algorithms_is_addition_chain(const uint64_t* chain, size_t n) {
  if (n == 0 || chain[0] != 1) return 0;
  for (size_t k = 1; k < n; ++k) {
    if (chain[k] <= chain[k - 1]) return 0;
    size_t lo = 0, hi = k - 1;
    int found = 0;
    while (lo <= hi) {
      const uint64_t s = chain[lo] + chain[hi];
      if (s == chain[k]) {
        found = 1;
        break;
      }
      if (s < chain[k])
        ++lo;
      else if (hi == 0)
        break;
      else
        --hi;
    }
    if (!found) return 0;
  }
  return 1;
}

/** @brief Index of @p v among the strictly increasing chain[0..k), or k when absent. */
static size_t find_term(const uint64_t* chain, size_t k, uint64_t v) {
  size_t lo = 0, hi = k;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (chain[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < k && chain[lo] == v ? lo : k;
}

datamunge_status datamunge_algorithms_chain_steps(const uint64_t* chain, size_t n, datamunge_algorithms_ChainStep** out,
                                                  size_t* size) {
  if (!datamunge_algorithms_is_addition_chain(chain, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chain_steps: not an addition chain");
  datamunge_algorithms_ChainStep* steps =
      (datamunge_algorithms_ChainStep*)datamunge_alloc((n > 1 ? n - 1 : 1) * sizeof(datamunge_algorithms_ChainStep));
  if (!steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "chain_steps: out of memory");
  for (size_t k = 1; k < n; ++k) {
    datamunge_algorithms_ChainStep step = {k, k};
    for (size_t i = k; i-- > 0;) {
      const size_t j = find_term(chain, k, chain[k] - chain[i]);
      if (j != k && j <= i) {
        step.i = i;
        step.j = j;
        break;
      }
    }
    steps[k - 1] = step;
  }
  *out = steps;
  *size = n - 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mod_pow_chain(uint64_t base, const uint64_t* chain, size_t n, uint64_t modulus,
                                                    uint64_t* out) {
  if (modulus == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mod_pow_chain: modulus must be positive");
  datamunge_algorithms_ChainStep* steps = NULL;
  size_t ns = 0;
  DATAMUNGE_TRY(datamunge_algorithms_chain_steps(chain, n, &steps, &ns));
  uint64_t* power = (uint64_t*)datamunge_alloc((ns + 1) * sizeof(uint64_t));
  if (!power) {
    datamunge_free(steps);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "mod_pow_chain: out of memory");
  }
  power[0] = base % modulus;
  for (size_t s = 0; s < ns; ++s) power[s + 1] = datamunge_mulmod64(power[steps[s].i], power[steps[s].j], modulus);
  *out = modulus == 1 ? 0 : power[ns];
  datamunge_free(power);
  datamunge_free(steps);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chain_lower_bound(uint64_t e, int* out) {
  if (e == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chain_lower_bound: e must be at least 1");
  const int lambda = top_bit(e), nu = popcount64(e);
  *out = lambda + (nu >= 2 ? 1 : 0) + (nu >= 3 ? 1 : 0);
  return DATAMUNGE_OK;
}
