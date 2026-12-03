/** @file lsh_study.c
 *  @brief Original seeded collision/search workload (lsh_study.h). */
#include <datamunge/algorithms/lsh.h>
#include <datamunge/algorithms/lsh_study.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

enum { ANGLES = DATAMUNGE_ALGORITHMS_LSH_STUDY_ANGLES, ROWS = DATAMUNGE_ALGORITHMS_LSH_STUDY_ROWS,
       DIM = DATAMUNGE_ALGORITHMS_LSH_STUDY_DIM, QUERIES = DATAMUNGE_ALGORITHMS_LSH_STUDY_QUERIES };

static const double PI = 3.141592653589793238462643383279502884;

void datamunge_algorithms_LSHDemoStudy_free(datamunge_algorithms_LSHDemoStudy* s) {
  if (!s) return;
  datamunge_free(s->data);
  datamunge_free(s->queries);
  s->data = NULL;
  s->queries = NULL;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

static datamunge_status study(datamunge_algorithms_LSHDemoStudy* out, datamunge_random_MersenneTwister64* rng,
                              datamunge_algorithms_CosineLSH* index) {
  /* separate sources keep separate Box-Muller caches, as the two normal distributions did */
  datamunge_random_Source g = datamunge_random_source(mt_next, rng);
  datamunge_random_Source pick = datamunge_random_source(mt_next, rng);
  datamunge_random_Source noise = datamunge_random_source(mt_next, rng);
  int a;
  size_t i, t;
  for (a = 0; a < ANGLES; ++a) {
    const int degrees = 20 * a;
    const double theta = degrees * PI / 180;
    const double x = cos(theta), y = sin(theta);
    const size_t trials = 20000;
    size_t agreements = 0;
    datamunge_algorithms_LSHCollisionCount* c = &out->angles[a];
    for (t = 0; t < trials; ++t) {
      double r0, r1, da, db;
      DATAMUNGE_TRY(datamunge_random_normal(&g, &r0));
      DATAMUNGE_TRY(datamunge_random_normal(&g, &r1));
      da = r0 * 1. + r1 * 0.;
      db = r0 * x + r1 * y;
      agreements += (da >= 0) == (db >= 0);
    }
    c->degrees = degrees;
    c->agreements = agreements;
    c->trials = trials;
    c->empirical = (double)agreements / (double)trials;
    DATAMUNGE_TRY(datamunge_algorithms_lsh_collision_probability(theta, &c->theory));
  }
  for (i = 0; i < (size_t)ROWS * DIM; ++i) DATAMUNGE_TRY(datamunge_random_normal(&g, &out->data[i]));
  DATAMUNGE_TRY(datamunge_algorithms_CosineLSH_create(out->data, ROWS, DIM, 15, 14, 99, index));
  for (t = 0; t < QUERIES; ++t) {
    datamunge_algorithms_LSHDemoQuery* q = &out->queries[t];
    datamunge_algorithms_LSHQueryAnalysis actual;
    uint64_t source;
    size_t exact = 0;
    double best = -2;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&pick, 0, ROWS - 1, &source));
    for (i = 0; i < DIM; ++i) {
      double e;
      DATAMUNGE_TRY(datamunge_random_normal_scaled(&noise, 0, .3, &e));
      q->query[i] = out->data[source * DIM + i] + e;
    }
    for (i = 0; i < ROWS; ++i) {
      double s;
      DATAMUNGE_TRY(datamunge_algorithms_lsh_cosine(q->query, DIM, out->data + i * DIM, DIM, &s));
      if (s > best) {
        best = s;
        exact = i;
      }
    }
    DATAMUNGE_TRY(datamunge_algorithms_CosineLSH_query_analysis(index, q->query, DIM, &actual));
    q->source = (size_t)source;
    q->exact = exact;
    q->approximate = actual.best;
    q->examined = actual.examined;
    q->exact_similarity = best;
    q->approximate_similarity = actual.similarity;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_original_study(datamunge_algorithms_LSHDemoStudy* out) {
  datamunge_random_MersenneTwister64* rng;
  datamunge_algorithms_CosineLSH index;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  memset(&index, 0, sizeof index);
  rng = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(*rng));
  out->data = (double*)datamunge_alloc((size_t)ROWS * DIM * sizeof(double));
  out->queries = (datamunge_algorithms_LSHDemoQuery*)datamunge_alloc(QUERIES * sizeof(datamunge_algorithms_LSHDemoQuery));
  if (!rng || !out->data || !out->queries) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "lsh_original_study: out of memory");
  } else {
    datamunge_random_MersenneTwister64_seed(rng, 3);
    st = study(out, rng, &index);
  }
  datamunge_algorithms_CosineLSH_free(&index);
  datamunge_free(rng);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LSHDemoStudy_free(out);
  return st;
}
