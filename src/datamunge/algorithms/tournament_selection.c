/** @file tournament_selection.c
 *  @brief Checked modulo draws and first-on-tie winner updates. */
#include <datamunge/algorithms/tournament_selection.h>

#include <datamunge/algorithms/selection_rng.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

datamunge_algorithms_TournamentOptions datamunge_algorithms_TournamentOptions_default(void) {
  datamunge_algorithms_TournamentOptions o;
  o.max_population = 1000000;
  o.max_picks = 1000000;
  o.max_contestants = 100000000;
  o.max_records = 1000000;
  return o;
}

void datamunge_algorithms_TournamentRun_free(datamunge_algorithms_TournamentRun* run) {
  if (!run) return;
  datamunge_free(run->indices);
  datamunge_free(run->counts);
  datamunge_free(run->contestant_counts);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_tournament_run(const double* fitness, size_t m, int n, int k, uint64_t seed,
                                                     const datamunge_algorithms_TournamentOptions* options,
                                                     int capture, datamunge_algorithms_TournamentRun* r) {
  memset(r, 0, sizeof *r);
  const datamunge_algorithms_TournamentOptions o =
      options ? *options : datamunge_algorithms_TournamentOptions_default();
  if (n < 0 || k <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tournament counts");
  for (size_t i = 0; i < m; ++i)
    if (!isfinite(fitness[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tournament finite fitness");
  if (n > 0 && m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tournament empty population");
  const size_t nn = (size_t)n, kk = (size_t)k;
  if ((o.max_population && m > o.max_population) || (o.max_picks && nn > o.max_picks) ||
      (nn && kk > SIZE_MAX / nn))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tournament geometry");
  const size_t draws = nn * kk;
  if (o.max_contestants && draws > o.max_contestants)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tournament complete draws");
  if (capture && o.max_records && draws > o.max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tournament capture geometry");
  r->population = m;
  r->counts = (size_t*)datamunge_calloc(m ? m : 1, sizeof(size_t));
  r->contestant_counts = (size_t*)datamunge_calloc(m ? m : 1, sizeof(size_t));
  r->indices = (size_t*)datamunge_calloc(nn ? nn : 1, sizeof(size_t));
  if (capture && draws)
    r->steps = (datamunge_algorithms_TournamentStep*)datamunge_calloc(draws, sizeof(datamunge_algorithms_TournamentStep));
  if (!r->counts || !r->contestant_counts || !r->indices || (capture && draws && !r->steps)) {
    datamunge_algorithms_TournamentRun_free(r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tournament: out of memory");
  }
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(seed);
  for (int s = 0; s < n; ++s) {
    size_t best = 0;
    for (int round = 0; round < k; ++round) {
      const uint64_t raw = datamunge_algorithms_SelRng_next(&rng);
      const size_t candidate = (size_t)(raw % m);
      ++r->random_words;
      ++r->contestant_counts[candidate];
      const size_t before = round ? best : candidate;
      if (!round)
        best = candidate;
      else {
        ++r->comparisons;
        if (fitness[candidate] > fitness[best]) best = candidate;
      }
      if (capture) {
        datamunge_algorithms_TournamentStep* st = &r->steps[r->step_count++];
        st->pick = (size_t)s;
        st->round = round;
        st->raw_word = raw;
        st->candidate = candidate;
        st->before = before;
        st->after = best;
      }
    }
    r->indices[r->pick_count++] = best;
    ++r->counts[best];
  }
  return DATAMUNGE_OK;
}
