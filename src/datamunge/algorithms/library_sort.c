/** @file library_sort.c
 *  @brief Fixed-capacity gapped insertion sort with placement evidence (see library_sort.h). */
#include <datamunge/algorithms/library_sort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked increment. */
static datamunge_status ls_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Shelf capacity for @p n values (0 when n <= 1). */
static datamunge_status ls_geometry(size_t n, size_t* cap) {
  *cap = 0;
  if (n <= 1) return DATAMUNGE_OK;
  const size_t max = (size_t)PTRDIFF_MAX;
  if (n > (max - 2) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort signed shelf geometry");
  const size_t c = 2 * n + 2;
  if (c > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort shelf container");
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief The shelf producer (n >= 2); @p t receives insertions and shelves when non-NULL. */
static datamunge_status ls_run(const int* input, size_t n, size_t capacity, int* values,
                               datamunge_algorithms_LibrarySortWork* w, datamunge_algorithms_LibrarySortTrace* t) {
  int* slots = datamunge_alloc(capacity * sizeof(int));
  unsigned char* occupied = datamunge_alloc(capacity);
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (!slots || !occupied) goto done;
  st = DATAMUNGE_OK;
  memset(slots, 0, capacity * sizeof(int));
  memset(occupied, 0, capacity);
  w->capacity = capacity;
  if (t) {
    memcpy(t->slots, slots, capacity * sizeof(int));
    memcpy(t->occupied, occupied, capacity);
    t->shelf_count = 1;
  }
  const ptrdiff_t cap = (ptrdiff_t)capacity;
  for (size_t e = 0; e < n; ++e) {
    const int x = input[e];
    datamunge_algorithms_LibrarySortInsertion ev;
    memset(&ev, 0, sizeof ev);
    ev.input_index = e;
    ev.value = x;
    ev.predecessor = -1;
    ev.kind = DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SEED;
    if (e == 0) {
      ev.target = ev.gap = capacity / 2;
    } else {
      ptrdiff_t lo = 0, hi = cap - 1, answer = -1;
      while (lo <= hi) {
        if ((st = ls_add(&w->search_iterations, 1)) != DATAMUNGE_OK) goto done;
        const ptrdiff_t mid = lo + (hi - lo) / 2;
        ptrdiff_t p = mid;
        while (p >= lo) {
          if ((st = ls_add(&w->occupancy_reads, 1)) != DATAMUNGE_OK) goto done;
          if (occupied[p]) break;
          --p;
        }
        if (p < lo) {
          lo = mid + 1;
          continue;
        }
        if ((st = ls_add(&w->comparisons, 1)) != DATAMUNGE_OK) goto done;
        if (slots[p] <= x) {
          answer = p;
          lo = p + 1;
        } else {
          hi = p - 1;
        }
      }
      ev.predecessor = answer;
      const ptrdiff_t start = answer + 1;
      int direct = 0;
      if (start < cap) {
        if ((st = ls_add(&w->occupancy_reads, 1)) != DATAMUNGE_OK) goto done;
        direct = !occupied[start];
      }
      if (direct) {
        ev.target = ev.gap = (size_t)start;
        ev.kind = DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_DIRECT;
      } else {
        ptrdiff_t j = start;
        while (j < cap) {
          if ((st = ls_add(&w->occupancy_reads, 1)) != DATAMUNGE_OK) goto done;
          if (!occupied[j]) break;
          ++j;
        }
        if (j >= cap) {
          /* Unreachable: after e placements the largest slot is below capacity - 1. */
          st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "library sort guaranteed right-gap invariant");
          goto done;
        }
        ev.kind = DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SHIFT_RIGHT;
        ev.target = (size_t)start;
        ev.gap = (size_t)j;
        for (ptrdiff_t k = j; k > start; --k) {
          slots[k] = slots[k - 1];
          occupied[k] = occupied[k - 1];
          if ((st = ls_add(&w->shift_writes, 1)) != DATAMUNGE_OK) goto done;
          ++ev.moved;
        }
      }
    }
    slots[ev.target] = x;
    occupied[ev.target] = 1;
    if ((st = ls_add(&w->placements, 1)) != DATAMUNGE_OK) goto done;
    if (t) {
      t->insertions[t->insertion_count++] = ev;
      memcpy(t->slots + t->shelf_count * capacity, slots, capacity * sizeof(int));
      memcpy(t->occupied + t->shelf_count * capacity, occupied, capacity);
      ++t->shelf_count;
    }
  }
  {
    size_t k = 0;
    for (size_t i = 0; i < capacity; ++i) {
      if ((st = ls_add(&w->output_slots, 1)) != DATAMUNGE_OK) goto done;
      if (occupied[i]) values[k++] = slots[i];
    }
  }
done:
  datamunge_free(slots);
  datamunge_free(occupied);
  return st;
}

datamunge_status datamunge_algorithms_library_sort_analyze(const int* input, size_t n, int* values,
                                                           datamunge_algorithms_LibrarySortWork* work) {
  size_t cap;
  DATAMUNGE_TRY(ls_geometry(n, &cap));
  datamunge_algorithms_LibrarySortWork w;
  memset(&w, 0, sizeof w);
  if (n <= 1) {
    if (n) values[0] = input[0];
  } else {
    DATAMUNGE_TRY(ls_run(input, n, cap, values, &w, NULL));
  }
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_library_sort_trace(const int* input, size_t n, size_t max_entries,
                                                         datamunge_algorithms_LibrarySortTrace* out) {
  memset(out, 0, sizeof *out);
  size_t cap;
  DATAMUNGE_TRY(ls_geometry(n, &cap));
  size_t capture = n;
  if (n > 1) {
    DATAMUNGE_TRY(ls_add(&capture, n));
    if (cap > (SIZE_MAX - 1) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort capture geometry");
    const size_t per = 1 + 2 * cap;
    if (n + 1 > SIZE_MAX / per) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort complete capture geometry");
    DATAMUNGE_TRY(ls_add(&capture, (n + 1) * per));
  }
  if (max_entries && capture > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort complete capture quota");
  out->captured_entries = capture;
  out->count = n;
  out->capacity = cap;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  out->values = datamunge_alloc(n ? n * sizeof(int) : 1);
  if (!out->values) goto fail;
  if (n <= 1) {
    if (n) out->values[0] = input[0];
    return DATAMUNGE_OK;
  }
  if (n + 1 > (size_t)PTRDIFF_MAX / sizeof(int) / cap) goto fail;
  out->insertions = datamunge_alloc(n * sizeof *out->insertions);
  out->slots = datamunge_alloc((n + 1) * cap * sizeof(int));
  out->occupied = datamunge_alloc((n + 1) * cap);
  if (!out->insertions || !out->slots || !out->occupied) goto fail;
  st = ls_run(input, n, cap, out->values, &out->work, out);
  if (st == DATAMUNGE_OK) return DATAMUNGE_OK;
fail:
  datamunge_algorithms_LibrarySortTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_library_sort_demo_input(size_t count, uint32_t seed, int** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "library sort fixture geometry");
  int* v = datamunge_alloc(count ? count * sizeof(int) : 1);
  if (!v) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i) {
    seed = seed * 1103515245u + 12345u;
    v[i] = (int)((seed >> 16) % 100);
  }
  *out = v;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LibrarySortTrace_free(datamunge_algorithms_LibrarySortTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->values);
  datamunge_free(trace->insertions);
  datamunge_free(trace->slots);
  datamunge_free(trace->occupied);
  memset(trace, 0, sizeof *trace);
}
