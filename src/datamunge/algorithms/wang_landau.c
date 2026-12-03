/** @file wang_landau.c
 *  @brief Original xorshift spin-flip proposals, log-density visits and flatness checks. */
#include <datamunge/algorithms/wang_landau.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

void datamunge_algorithms_WangLandauWork_free(datamunge_algorithms_WangLandauWork* w) {
  if (!w) return;
  datamunge_free(w->log_density);
  datamunge_free(w->histogram);
  datamunge_free(w->move_records);
  datamunge_free(w->check_records);
  datamunge_free(w->check_histograms);
  memset(w, 0, sizeof *w);
}

/** @brief xorshift64 step. */
static uint64_t next_word(uint64_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return *s;
}

datamunge_status datamunge_algorithms_wang_landau_work(int N, datamunge_algorithms_WangLandauOptions o,
                                                       datamunge_algorithms_WangLandauWork* out) {
  memset(out, 0, sizeof *out);
  if (N < 1 || N > 1000 || !isfinite(o.flatness) || o.flatness <= 0 || o.flatness > 1 || !isfinite(o.log_f_min) ||
      o.log_f_min <= 0 || o.log_f_min >= 1 || o.check_interval > 10000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wang-Landau inputs");
  const size_t bins = (size_t)N + 1;
  if (o.max_moves > 100000000 || o.max_move_records > 100000 || o.max_check_records > 1000000 / bins)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Wang-Landau budget");
  const size_t interval = o.check_interval ? o.check_interval : bins * 1000;
  datamunge_algorithms_WangLandauWork r;
  memset(&r, 0, sizeof r);
  r.bins = bins;
  r.log_f_remaining = 1;
  r.log_density = (double*)datamunge_calloc(bins, sizeof(double));
  r.histogram = (size_t*)datamunge_calloc(bins, sizeof(size_t));
  unsigned char* spin = (unsigned char*)datamunge_calloc((size_t)N, 1);
  size_t move_cap = 0, check_cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!r.log_density || !r.histogram || !spin) goto oom;
  int E = 0;
  uint64_t s = o.seed ? o.seed : UINT64_C(0x100000001B3);
  while (r.log_f_remaining > o.log_f_min && r.moves < o.max_moves) {
    memset(r.histogram, 0, bins * sizeof(size_t));
    int flat = 0;
    while (!flat && r.moves < o.max_moves) {
      size_t left = o.max_moves - r.moves;
      size_t todo = left < interval ? left : interval;
      for (size_t step = 0; step < todo; ++step) {
        size_t i = (size_t)(next_word(&s) % (size_t)N);
        int before = E, proposed = E + (spin[i] ? -1 : 1);
        double ratio = r.log_density[E] - r.log_density[proposed];
        int random = ratio < 0;
        double u = random ? (double)(next_word(&s) >> 11) * (1.0 / 9007199254740992.0) : 0;
        int accepted = !random || u < exp(ratio);
        if (accepted) {
          spin[i] ^= 1;
          E = proposed;
          ++r.accepted;
        }
        if (r.move_record_count < o.max_move_records) {
          if (r.move_record_count == move_cap) {
            size_t cap = move_cap ? move_cap * 2 : 64;
            if (cap > o.max_move_records) cap = o.max_move_records;
            void* p = datamunge_realloc(r.move_records, cap * sizeof *r.move_records);
            if (!p) goto oom;
            r.move_records = (datamunge_algorithms_WangLandauMove*)p;
            move_cap = cap;
          }
          datamunge_algorithms_WangLandauMove* m = &r.move_records[r.move_record_count++];
          m->before = before;
          m->proposed = proposed;
          m->after = E;
          m->spin = i;
          m->log_ratio = ratio;
          m->uniform = u;
          m->log_f = r.log_f_remaining;
          m->random_used = random;
          m->accepted = accepted;
        }
        r.log_density[E] += r.log_f_remaining;
        ++r.histogram[E];
        ++r.moves;
      }
      if (todo < interval) break;
      size_t minimum = r.histogram[0], total = 0;
      for (size_t b = 0; b < bins; ++b) {
        if (r.histogram[b] < minimum) minimum = r.histogram[b];
        total += r.histogram[b];
      }
      double mean = (double)total / bins;
      flat = minimum > 0 && (double)minimum >= o.flatness * mean;
      ++r.checks;
      if (r.check_record_count < o.max_check_records) {
        if (r.check_record_count == check_cap) {
          size_t cap = check_cap ? check_cap * 2 : 16;
          if (cap > o.max_check_records) cap = o.max_check_records;
          void* p = datamunge_realloc(r.check_records, cap * sizeof *r.check_records);
          if (!p) goto oom;
          r.check_records = (datamunge_algorithms_WangLandauCheck*)p;
          void* q = datamunge_realloc(r.check_histograms, cap * bins * sizeof(size_t));
          if (!q) goto oom;
          r.check_histograms = (size_t*)q;
          check_cap = cap;
          /* Re-point earlier records into the moved storage. */
          for (size_t c = 0; c < r.check_record_count; ++c) r.check_records[c].histogram = r.check_histograms + c * bins;
        }
        size_t* h = r.check_histograms + r.check_record_count * bins;
        memcpy(h, r.histogram, bins * sizeof(size_t));
        datamunge_algorithms_WangLandauCheck* c = &r.check_records[r.check_record_count++];
        c->moves = r.moves;
        c->log_f = r.log_f_remaining;
        c->histogram = h;
        c->minimum = minimum;
        c->mean = mean;
        c->flat = flat;
      }
    }
    if (flat) {
      r.log_f_remaining *= .5;
      ++r.completed_stages;
    } else {
      break;
    }
  }
  r.complete = r.log_f_remaining <= o.log_f_min;
  {
    double base = r.log_density[0];
    for (size_t b = 0; b < bins; ++b) r.log_density[b] -= base;
  }
  goto finish;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
finish:
  datamunge_free(spin);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_WangLandauWork_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
