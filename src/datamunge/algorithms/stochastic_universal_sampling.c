/** @file stochastic_universal_sampling.c
 *  @brief One checked widened-pointer selection producer. */
#include <datamunge/algorithms/stochastic_universal_sampling.h>

#include <datamunge/algorithms/selection_rng.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

datamunge_algorithms_SUSOptions datamunge_algorithms_SUSOptions_default(void) {
  datamunge_algorithms_SUSOptions o;
  o.max_population = 1000000;
  o.max_picks = 1000000;
  o.max_records = 1000000;
  return o;
}

void datamunge_algorithms_SUSRun_free(datamunge_algorithms_SUSRun* run) {
  if (!run) return;
  datamunge_free(run->indices);
  datamunge_free(run->counts);
  datamunge_free(run->cumulative);
  datamunge_free(run->expected);
  datamunge_free(run->pointers);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_sus_run(const double* fitness, size_t m, int requested, uint64_t seed,
                                              const datamunge_algorithms_SUSOptions* options, int capture,
                                              datamunge_algorithms_SUSRun* r) {
  memset(r, 0, sizeof *r);
  const datamunge_algorithms_SUSOptions o = options ? *options : datamunge_algorithms_SUSOptions_default();
  if (requested < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SUS: negative picks");
  const size_t n = (size_t)requested;
  if ((o.max_population && m > o.max_population) || (o.max_picks && n > o.max_picks) ||
      (capture && o.max_records && n > o.max_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SUS: complete geometry");
  double maximum = 0;
  for (size_t i = 0; i < m; ++i) {
    const double w = fitness[i];
    if (!isfinite(w) || w < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SUS: finite nonnegative weights");
    maximum = maximum < w ? w : maximum;
  }
  if (n && maximum == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SUS: positive total");
  datamunge_status st = DATAMUNGE_OK;
  long double* scaled = NULL;
  r->population = m;
  r->counts = (size_t*)datamunge_calloc(m ? m : 1, sizeof(size_t));
  r->expected = (long double*)datamunge_calloc(m ? m : 1, sizeof(long double));
  r->cumulative = (long double*)datamunge_calloc(m ? m : 1, sizeof(long double));
  if (!r->counts || !r->expected || !r->cumulative) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SUS: out of memory");
    goto done;
  }
  if (!n) goto done;
  scaled = (long double*)datamunge_calloc(m, sizeof(long double));
  r->indices = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (capture) r->pointers = (datamunge_algorithms_SUSPointer*)datamunge_calloc(n, sizeof(datamunge_algorithms_SUSPointer));
  if (!scaled || !r->indices || (capture && !r->pointers)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SUS: out of memory");
    goto done;
  }
  long double total = 0;
  for (size_t i = 0; i < m; ++i) {
    scaled[i] = (long double)fitness[i] / maximum;
    if (fitness[i] > 0 && scaled[i] == 0) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "SUS: lost positive weight");
      goto done;
    }
    const long double next = total + scaled[i];
    if (!isfinite(next) || (scaled[i] > 0 && next == total)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "SUS: cumulative precision");
      goto done;
    }
    total = next;
    r->cumulative[i] = total;
  }
  r->spacing = total / n;
  if (!isfinite(r->spacing) || r->spacing <= 0) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "SUS: spacing");
    goto done;
  }
  for (size_t i = 0; i < m; ++i) r->expected[i] = n * scaled[i] / total;
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(seed);
  r->unit_offset = datamunge_algorithms_SelRng_uniform(&rng);
  r->random_words = 1;
  size_t index = 0;
  for (size_t k = 0; k < n; ++k) {
    long double pointer = ((long double)r->unit_offset + k) * r->spacing;
    if (pointer >= total) pointer = nextafterl(total, 0.L);
    while (index + 1 < m && r->cumulative[index] <= pointer) {
      ++index;
      ++r->boundary_advances;
    }
    if (fitness[index] <= 0) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "SUS: zero interval selected");
      goto done;
    }
    r->indices[r->pick_count++] = index;
    ++r->counts[index];
    if (capture) {
      datamunge_algorithms_SUSPointer* p = &r->pointers[r->pointer_count++];
      p->pick = k;
      p->position = pointer;
      p->selected = index;
    }
  }
done:
  datamunge_free(scaled);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SUSRun_free(r);
  return st;
}
