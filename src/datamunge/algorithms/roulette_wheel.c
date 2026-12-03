/** @file roulette_wheel.c
 *  @brief Checked raw stream and strict-upper-CDF selection kernel. */
#include <datamunge/algorithms/roulette_wheel.h>
#include <datamunge/algorithms/selection_rng.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_status datamunge_algorithms_roulette_wheel_run(const double* fitness, size_t size, size_t n, uint64_t seed,
                                                         datamunge_algorithms_RouletteOptions o, int capture,
                                                         datamunge_algorithms_RouletteRun* out) {
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "roulette: empty model");
  if ((o.max_population && size > o.max_population) || (o.max_draws && n > o.max_draws) ||
      (capture && o.max_trace_entries && n > o.max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "roulette: complete policy");
  double maximum = 0, total = 0;
  bool scaled = false;
  for (size_t i = 0; i < size; ++i) {
    const double f = fitness[i];
    if (!isfinite(f) || f < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "roulette: invalid fitness");
    maximum = maximum < f ? f : maximum;
    total += f;
    if (!isfinite(total)) scaled = true;
  }
  if (maximum == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "roulette: zero model");
  memset(out, 0, sizeof *out);
  out->scaled = scaled;
  out->population = size;
  out->cumulative = (double*)datamunge_alloc(size * sizeof(double));
  out->counts = (size_t*)datamunge_alloc(size * sizeof(size_t));
  if (!out->cumulative || !out->counts) goto nomem;
  memset(out->counts, 0, size * sizeof(size_t));
  total = 0;
  for (size_t i = 0; i < size; ++i) {
    total += scaled ? fitness[i] / maximum : fitness[i];
    out->cumulative[i] = total;
  }
  out->total = total;
  if (n > (size_t)PTRDIFF_MAX / sizeof(size_t)) {
    datamunge_algorithms_RouletteRun_free(out);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  }
  if (n) {
    out->picks = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!out->picks) goto nomem;
    if (capture) {
      if (n > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_RouletteDraw)) {
        datamunge_algorithms_RouletteRun_free(out);
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
      }
      out->draws = (datamunge_algorithms_RouletteDraw*)datamunge_alloc(n * sizeof *out->draws);
      if (!out->draws) goto nomem;
    }
  }
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(seed);
  for (size_t draw = 0; draw < n; ++draw) {
    const uint64_t raw = datamunge_algorithms_SelRng_next(&rng);
    const double uniform = (double)(raw >> 11) * (1.0 / 9007199254740992.0);
    double target = uniform * total;
    if (!(target < total)) target = nextafter(total, 0.);
    size_t lo = 0, hi = size - 1, comparisons = 0;
    while (lo < hi) {
      if (out->comparisons == SIZE_MAX) {
        datamunge_algorithms_RouletteRun_free(out);
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "roulette: work capacity");
      }
      ++comparisons;
      ++out->comparisons;
      const size_t mid = lo + (hi - lo) / 2;
      if (out->cumulative[mid] <= target)
        lo = mid + 1;
      else
        hi = mid;
    }
    out->picks[out->picks_size++] = lo;
    ++out->counts[lo];
    if (capture) {
      datamunge_algorithms_RouletteDraw* d = &out->draws[out->draws_size++];
      d->raw = raw;
      d->uniform = uniform;
      d->target = target;
      d->index = lo;
      d->lower = lo ? out->cumulative[lo - 1] : 0;
      d->upper = out->cumulative[lo];
      d->comparisons = comparisons;
    }
  }
  return DATAMUNGE_OK;
nomem:
  datamunge_algorithms_RouletteRun_free(out);
  return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
}

void datamunge_algorithms_RouletteRun_free(datamunge_algorithms_RouletteRun* run) {
  if (!run) return;
  datamunge_free(run->picks);
  datamunge_free(run->counts);
  datamunge_free(run->cumulative);
  datamunge_free(run->draws);
  memset(run, 0, sizeof *run);
}
