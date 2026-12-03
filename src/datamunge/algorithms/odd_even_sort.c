/** @file odd_even_sort.c
 *  @brief Serial odd-even transposition sort with histories.
 */
#include <datamunge/algorithms/odd_even_sort.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_OddEvenSortTrace oe_trace;

static datamunge_status oe_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odd-even count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status oe_charge(oe_trace* out, size_t cap, size_t units) {
  if (!out) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(oe_add(out->captured_entries, units, &next));
  if (cap && next > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odd-even capture quota");
  out->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status oe_grow(void** p, size_t* cap, size_t need, size_t size) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc *= 2;
  void* q = datamunge_realloc(*p, nc * size);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "odd-even: out of memory");
  *p = q;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status oe_run(int* a, size_t n, size_t* ids, datamunge_algorithms_OddEvenSortWork* work_out,
                               oe_trace* out, size_t cap) {
  datamunge_algorithms_OddEvenSortWork w = {0, 0, 0, 0};
  size_t comp_cap = 0, phase_cap = 0, values_cap = 0, ids_cap = 0, tmp = 0, units = 0;
  if (out) {
    DATAMUNGE_TRY(oe_add(n, n, &tmp));
    DATAMUNGE_TRY(oe_add(n, tmp, &units));
    DATAMUNGE_TRY(oe_charge(out, cap, units));
  }
  if (ids)
    for (size_t i = 0; i < n; ++i) ids[i] = i;
  bool sorted = false;
  while (!sorted) {
    sorted = true;
    DATAMUNGE_TRY(oe_add(w.rounds, 1, &w.rounds));
    for (int pass = 0; pass < 2; ++pass) {
      const bool odd = pass == 0;
      datamunge_algorithms_OddEvenSortPhase phase;
      memset(&phase, 0, sizeof phase);
      phase.ordinal = w.phases;
      phase.odd = odd;
      DATAMUNGE_TRY(oe_add(w.phases, 1, &w.phases));
      for (size_t i = odd ? 1 : 0; i < n && n - i > 1; i += 2) {
        datamunge_algorithms_OddEvenSortComparison c;
        memset(&c, 0, sizeof c);
        c.phase = phase.ordinal;
        c.left = i;
        c.left_value = a[i];
        c.right_value = a[i + 1];
        if (ids) {
          c.left_id = ids[i];
          c.right_id = ids[i + 1];
        }
        c.swapped = a[i] > a[i + 1];
        DATAMUNGE_TRY(oe_add(w.comparisons, 1, &w.comparisons));
        DATAMUNGE_TRY(oe_add(phase.comparisons, 1, &phase.comparisons));
        if (out) {
          DATAMUNGE_TRY(oe_charge(out, cap, 1));
          DATAMUNGE_TRY(oe_grow((void**)&out->comparisons, &comp_cap, out->comparison_count + 1, sizeof c));
          out->comparisons[out->comparison_count++] = c;
        }
        if (c.swapped) {
          const int t = a[i];
          a[i] = a[i + 1];
          a[i + 1] = t;
          if (ids) {
            const size_t u = ids[i];
            ids[i] = ids[i + 1];
            ids[i + 1] = u;
          }
          sorted = false;
          DATAMUNGE_TRY(oe_add(w.swaps, 1, &w.swaps));
          DATAMUNGE_TRY(oe_add(phase.swaps, 1, &phase.swaps));
        }
      }
      if (out) {
        DATAMUNGE_TRY(oe_add(n, n, &tmp));
        DATAMUNGE_TRY(oe_add(1, tmp, &units));
        DATAMUNGE_TRY(oe_charge(out, cap, units));
        const size_t k = out->phase_count;
        DATAMUNGE_TRY(oe_grow((void**)&out->phases, &phase_cap, k + 1, sizeof phase));
        DATAMUNGE_TRY(oe_grow((void**)&out->phase_values, &values_cap, (k + 1) * n, sizeof(int)));
        DATAMUNGE_TRY(oe_grow((void**)&out->phase_ids, &ids_cap, (k + 1) * n, sizeof(size_t)));
        out->phases[k] = phase;
        if (n) {
          memcpy(out->phase_values + k * n, a, n * sizeof(int));
          memcpy(out->phase_ids + k * n, ids, n * sizeof(size_t));
        }
        out->phase_count = k + 1;
      }
    }
  }
  if (work_out) *work_out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_odd_even_sort(int* a, size_t n, size_t* ids,
                                                    datamunge_algorithms_OddEvenSortWork* work) {
  return oe_run(a, n, ids, work, NULL, 0);
}

void datamunge_algorithms_OddEvenSortTrace_free(oe_trace* t) {
  if (!t) return;
  datamunge_free(t->comparisons);
  datamunge_free(t->phases);
  datamunge_free(t->phase_values);
  datamunge_free(t->phase_ids);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_odd_even_sort_trace(int* a, size_t n, size_t* ids,
                                                          datamunge_algorithms_OddEvenSortWork* work,
                                                          size_t max_entries, oe_trace* trace) {
  memset(trace, 0, sizeof *trace);
  datamunge_status st = oe_run(a, n, ids, work, trace, max_entries);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OddEvenSortTrace_free(trace);
  return st;
}

void datamunge_algorithms_odd_even_sort_demo_input(int values[7]) {
  static const int demo[7] = {5, 3, 8, 1, 9, 2, 7};
  memcpy(values, demo, sizeof demo);
}
