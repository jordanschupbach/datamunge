/** @file multistate.c
 *  @brief Aalen-Johansen product-limit estimator, cumulative incidence and Gray's test. */
#include <datamunge/stats/multistate.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "multistate: out of memory"); }

static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }
static size_t* zalloc(size_t count) { return (size_t*)datamunge_calloc(count ? count : 1, sizeof(size_t)); }

static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

void datamunge_stats_AalenJohansenEstimate_clear(datamunge_stats_AalenJohansenEstimate* e) {
  if (!e) return;
  datamunge_free(e->initial);
  datamunge_free(e->times);
  datamunge_free(e->probabilities);
  datamunge_free(e->standard_errors);
  datamunge_free(e->at_risk);
  datamunge_free(e->increments);
  memset(e, 0, sizeof *e);
}

void datamunge_stats_aalen_johansen_state_probabilities(size_t states, const double* initial, const double* times,
                                                        size_t time_count, const double* probabilities, double time,
                                                        double* out) {
  memcpy(out, initial, states * sizeof *out);
  for (size_t k = 0; k < time_count && times[k] <= time; ++k)
    for (size_t s = 0; s < states; ++s) out[s] = probabilities[k * states + s];
}

datamunge_status datamunge_stats_aalen_johansen_transition_matrix(size_t states, const double* times, size_t time_count,
                                                                  const double* increments, double s, double t,
                                                                  double* out) {
  if (t < s) return invalid("AalenJohansenEstimate::transition_matrix: need s <= t");
  const size_t K = states;
  double* next = dalloc(K * K);
  if (!next) return no_memory();
  for (size_t a = 0; a < K * K; ++a) out[a] = 0.0;
  for (size_t a = 0; a < K; ++a) out[a * K + a] = 1.0;
  for (size_t k = 0; k < time_count; ++k) {
    if (times[k] <= s || times[k] > t) continue;
    const double* inc = increments + k * K * K;
    for (size_t a = 0; a < K; ++a)
      for (size_t b = 0; b < K; ++b) {
        double v = out[a * K + b];
        for (size_t c = 0; c < K; ++c) v += out[a * K + c] * inc[c * K + b];
        next[a * K + b] = v;
      }
    memcpy(out, next, K * K * sizeof *out);
  }
  datamunge_free(next);
  return DATAMUNGE_OK;
}

typedef struct {
  double key;
  size_t index;
} DKey;

static int dkey_cmp(const void* pa, const void* pb) {
  const DKey* a = (const DKey*)pa;
  const DKey* b = (const DKey*)pb;
  if (a->key < b->key) return -1;
  if (b->key < a->key) return 1;
  return a->index < b->index ? -1 : (b->index < a->index ? 1 : 0);
}

typedef struct {
  int key;
  size_t index;
} IKey;

static int ikey_cmp(const void* pa, const void* pb) {
  const IKey* a = (const IKey*)pa;
  const IKey* b = (const IKey*)pb;
  if (a->key != b->key) return a->key < b->key ? -1 : 1;
  return a->index < b->index ? -1 : (b->index < a->index ? 1 : 0);
}

datamunge_status datamunge_stats_aalen_johansen(const datamunge_stats_MultiStateRecord* records, size_t n, size_t states,
                                                datamunge_stats_AalenJohansenEstimate* out) {
  memset(out, 0, sizeof *out);
  if (n == 0) return invalid("aalen_johansen: no records");
  int largest = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_MultiStateRecord* r = &records[i];
    if (!isfinite(r->start) || !isfinite(r->stop) || !(r->start < r->stop))
      return invalid("aalen_johansen: intervals need finite start < stop");
    if (r->from < 0 || r->to < 0) return invalid("aalen_johansen: states must be nonnegative");
    if (largest < r->from) largest = r->from;
    if (largest < r->to) largest = r->to;
  }
  const size_t K = states == 0 ? (size_t)largest + 1 : states;
  if ((size_t)largest >= K) return invalid("aalen_johansen: a state exceeds the state count");

  size_t* cluster = zalloc(n);
  IKey* ids = (IKey*)datamunge_calloc(n, sizeof(IKey));
  size_t* first = zalloc(n);
  DKey* by_stop = (DKey*)datamunge_calloc(n, sizeof(DKey));
  size_t* active = zalloc(n);
  double* Y = dalloc(K);
  double* dA = dalloc(K * K);
  double* p = dalloc(K);
  double* q = dalloc(K);
  double* U = NULL;
  double* next = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!cluster || !ids || !first || !by_stop || !active || !Y || !dA || !p || !q) {
    st = no_memory();
    goto done;
  }
  /* Subjects: records with the same nonnegative id form one cluster, numbered by first appearance. */
  size_t with_id = 0;
  for (size_t i = 0; i < n; ++i)
    if (records[i].id >= 0) {
      ids[with_id].key = records[i].id;
      ids[with_id].index = i;
      ++with_id;
    }
  qsort(ids, with_id, sizeof *ids, ikey_cmp);
  for (size_t a = 0; a < with_id; ++a)
    first[ids[a].index] = (a > 0 && ids[a - 1].key == ids[a].key) ? first[ids[a - 1].index] : ids[a].index;
  size_t clusters = 0;
  for (size_t i = 0; i < n; ++i) {
    if (records[i].id < 0 || first[i] == i)
      cluster[i] = clusters++;
    else
      cluster[i] = cluster[first[i]];
  }
  U = dalloc(clusters * K);
  next = dalloc(clusters * K);
  out->states = K;
  out->initial = dalloc(K);
  out->times = dalloc(n);
  out->probabilities = dalloc(n * K);
  out->standard_errors = dalloc(n * K);
  out->at_risk = dalloc(n * K);
  out->increments = dalloc(n * K * K);
  if (!U || !next || !out->initial || !out->times || !out->probabilities || !out->standard_errors || !out->at_risk ||
      !out->increments) {
    st = no_memory();
    goto done;
  }
  /* Initial distribution: states of records entering at the earliest start time. */
  double t0 = records[0].start;
  for (size_t i = 0; i < n; ++i) t0 = records[i].start < t0 ? records[i].start : t0;
  double starters = 0;
  for (size_t i = 0; i < n; ++i)
    if (records[i].start == t0) {
      out->initial[records[i].from] += 1;
      starters += 1;
    }
  for (size_t s = 0; s < K; ++s) out->initial[s] /= starters;
  for (size_t i = 0; i < n; ++i)
    if (records[i].start == t0)
      for (size_t s = 0; s < K; ++s)
        U[cluster[i] * K + s] += (((size_t)records[i].from == s ? 1.0 : 0.0) - out->initial[s]) / starters;

  /* Records sorted by stop for the sweep; at risk at t means start < t <= stop. */
  for (size_t i = 0; i < n; ++i) {
    by_stop[i].key = records[i].stop;
    by_stop[i].index = i;
  }
  qsort(by_stop, n, sizeof *by_stop, dkey_cmp);
  memcpy(p, out->initial, K * sizeof *p);
  size_t T = 0;
  for (size_t k = 0; k < n;) {
    const double t = by_stop[k].key;
    size_t end = k;
    while (end < n && by_stop[end].key == t) ++end;
    for (size_t s = 0; s < K; ++s) Y[s] = 0.0;
    size_t active_count = 0;
    for (size_t i = 0; i < n; ++i)
      if (records[i].start < t && t <= records[i].stop) {
        Y[records[i].from] += 1;
        active[active_count++] = i;
      }
    for (size_t a = 0; a < K * K; ++a) dA[a] = 0.0;
    int any = 0;
    for (size_t j = k; j < end; ++j) {
      const datamunge_stats_MultiStateRecord* r = &records[by_stop[j].index];
      if (r->to != r->from) {
        dA[(size_t)r->from * K + (size_t)r->to] += 1;
        any = 1;
      }
    }
    for (size_t h = 0; h < K; ++h) {
      double outflow = 0;
      for (size_t c = 0; c < K; ++c)
        if (c != h && Y[h] > 0) {
          dA[h * K + c] /= Y[h];
          outflow += dA[h * K + c];
        }
      dA[h * K + h] = -outflow;
    }
    if (any) {
      /* Influence: U(t) = U(t-)(I + dA) + p(t-) dA_i. */
      for (size_t c = 0; c < clusters; ++c)
        for (size_t b = 0; b < K; ++b) {
          double v = U[c * K + b];
          for (size_t a = 0; a < K; ++a) v += U[c * K + a] * dA[a * K + b];
          next[c * K + b] = v;
        }
      for (size_t a_i = 0; a_i < active_count; ++a_i) {
        const size_t i = active[a_i];
        const size_t h = (size_t)records[i].from;
        const int moved = records[i].stop == t && records[i].to != records[i].from;
        for (size_t b = 0; b < K; ++b) {
          if (b == h) continue;
          const double jump = moved && (size_t)records[i].to == b ? 1.0 : 0.0;
          const double influence = (jump - dA[h * K + b]) / Y[h]; /* on dA(h, b); dA(h, h) gets the negative */
          next[cluster[i] * K + b] += p[h] * influence;
          next[cluster[i] * K + h] -= p[h] * influence;
        }
      }
      double* swap = U;
      U = next;
      next = swap;
      for (size_t b = 0; b < K; ++b) {
        q[b] = p[b];
        for (size_t a = 0; a < K; ++a) q[b] += p[a] * dA[a * K + b];
      }
      memcpy(p, q, K * sizeof *p);
    }
    double* se = out->standard_errors + T * K;
    for (size_t b = 0; b < K; ++b) se[b] = 0.0;
    for (size_t c = 0; c < clusters; ++c)
      for (size_t b = 0; b < K; ++b) se[b] += U[c * K + b] * U[c * K + b];
    for (size_t b = 0; b < K; ++b) se[b] = sqrt(se[b]);
    out->times[T] = t;
    memcpy(out->increments + T * K * K, dA, K * K * sizeof *dA);
    memcpy(out->probabilities + T * K, p, K * sizeof *p);
    memcpy(out->at_risk + T * K, Y, K * sizeof *Y);
    ++T;
    k = end;
  }
  out->time_count = T;
done:
  datamunge_free(cluster);
  datamunge_free(ids);
  datamunge_free(first);
  datamunge_free(by_stop);
  datamunge_free(active);
  datamunge_free(Y);
  datamunge_free(dA);
  datamunge_free(p);
  datamunge_free(q);
  datamunge_free(U);
  datamunge_free(next);
  if (st != DATAMUNGE_OK) datamunge_stats_AalenJohansenEstimate_clear(out);
  return st;
}

datamunge_status datamunge_stats_cumulative_incidence(const datamunge_stats_CompetingRiskObservation* observations,
                                                      size_t n, datamunge_stats_AalenJohansenEstimate* out) {
  memset(out, 0, sizeof *out);
  if (n == 0) return invalid("cumulative_incidence: no observations");
  datamunge_stats_MultiStateRecord* records =
      (datamunge_stats_MultiStateRecord*)datamunge_calloc(n, sizeof(datamunge_stats_MultiStateRecord));
  if (!records) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_CompetingRiskObservation* o = &observations[i];
    if (o->cause < 0 || !isfinite(o->time) || !(o->time > 0)) {
      datamunge_free(records);
      return invalid("cumulative_incidence: need positive finite times and causes >= 0");
    }
    records[i].start = 0;
    records[i].stop = o->time;
    records[i].from = 0;
    records[i].to = o->cause;
    records[i].id = -1;
  }
  const datamunge_status st = datamunge_stats_aalen_johansen(records, n, 0, out);
  datamunge_free(records);
  return st;
}

/* Gray's score and variance contributions of one stratum (y sorted increasingly; m in {0, 1, 2}). */
static datamunge_status gray_stratum(const double* y, const int* m, const size_t* ig, size_t n, size_t ng, double rho,
                                     double* s, double* v) {
  const size_t ng1 = ng - 1;
  double* rs = dalloc(ng);
  double* f1m = dalloc(ng);
  double* f1 = dalloc(ng);
  double* skmm = dalloc(ng);
  double* skm = dalloc(ng);
  double* v3 = dalloc(ng);
  double* c = dalloc(ng * ng);
  double* a = dalloc(ng * ng);
  double* v2 = dalloc(ng1 * ng);
  double* d = dalloc(ng * 3);
  if (!rs || !f1m || !f1 || !skmm || !skm || !v3 || !c || !a || !v2 || !d) {
    datamunge_free(rs);
    datamunge_free(f1m);
    datamunge_free(f1);
    datamunge_free(skmm);
    datamunge_free(skm);
    datamunge_free(v3);
    datamunge_free(c);
    datamunge_free(a);
    datamunge_free(v2);
    datamunge_free(d);
    return no_memory();
  }
  for (size_t i = 0; i < ng; ++i) skmm[i] = skm[i] = 1.0;
  for (size_t i = 0; i < ng1; ++i) s[i] = 0.0;
  for (size_t i = 0; i < ng1 * ng1; ++i) v[i] = 0.0;
  for (size_t i = 0; i < n; ++i) rs[ig[i]] += 1;
  double fm = 0, f = 0;
  for (size_t ll = 0; ll < n;) {
    size_t lu = ll;
    while (lu + 1 < n && y[lu + 1] <= y[ll]) ++lu;
    for (size_t i = 0; i < ng * 3; ++i) d[i] = 0;
    for (size_t i = ll; i <= lu; ++i) d[ig[i] * 3 + (size_t)m[i]] += 1;
    double nd1 = 0, nd2 = 0;
    for (size_t i = 0; i < ng; ++i) {
      nd1 += d[i * 3 + 1];
      nd2 += d[i * 3 + 2];
    }
    if (nd1 != 0 || nd2 != 0) {
      double tr = 0, tq = 0;
      for (size_t i = 0; i < ng; ++i) {
        if (rs[i] <= 0) continue;
        const double td = d[i * 3 + 1] + d[i * 3 + 2];
        skm[i] = skmm[i] * (rs[i] - td) / rs[i];
        f1[i] = f1m[i] + skmm[i] * d[i * 3 + 1] / rs[i];
        tr += rs[i] / skmm[i];
        tq += rs[i] * (1 - f1m[i]) / skmm[i];
      }
      f = fm + nd1 / tr;
      const double fb = pow(1 - fm, rho);
      for (size_t i = 0; i < ng; ++i) {
        for (size_t j = i; j < ng; ++j) a[i * ng + j] = 0;
        if (rs[i] <= 0) continue;
        const double t1 = rs[i] / skmm[i];
        a[i * ng + i] = fb * t1 * (1 - t1 / tr);
        if (a[i * ng + i] != 0) c[i * ng + i] += a[i * ng + i] * nd1 / (tr * (1 - fm));
        for (size_t j = i + 1; j < ng; ++j) {
          if (rs[j] <= 0) continue;
          a[i * ng + j] = -fb * t1 * rs[j] / (skmm[j] * tr);
          if (a[i * ng + j] != 0) c[i * ng + j] += a[i * ng + j] * nd1 / (tr * (1 - fm));
        }
      }
      for (size_t i = 1; i < ng; ++i)
        for (size_t j = 0; j < i; ++j) {
          a[i * ng + j] = a[j * ng + i];
          c[i * ng + j] = c[j * ng + i];
        }
      for (size_t i = 0; i < ng1; ++i)
        if (rs[i] > 0) s[i] += fb * (d[i * 3 + 1] - nd1 * rs[i] * (1 - f1m[i]) / (skmm[i] * tq));
      if (nd1 > 0)
        for (size_t k = 0; k < ng; ++k) {
          if (rs[k] <= 0) continue;
          const double t4 = skm[k] > 0 ? 1 - (1 - f) / skm[k] : 1.0;
          const double t5 = nd1 > 1 ? 1 - (nd1 - 1) / (tr * skmm[k] - 1) : 1.0;
          const double t3 = t5 * skmm[k] * nd1 / (tr * rs[k]);
          v3[k] += t4 * t4 * t3;
          for (size_t i = 0; i < ng1; ++i) {
            const double t1 = a[i * ng + k] - t4 * c[i * ng + k];
            v2[i * ng + k] += t1 * t4 * t3;
            for (size_t j = 0; j <= i; ++j) v[i * ng1 + j] += t1 * (a[j * ng + k] - t4 * c[j * ng + k]) * t3;
          }
        }
      if (nd2 != 0)
        for (size_t k = 0; k < ng; ++k) {
          if (skm[k] <= 0 || d[k * 3 + 2] <= 0) continue;
          const double t4 = (1 - f) / skm[k];
          const double t5 = d[k * 3 + 2] > 1 ? 1 - (d[k * 3 + 2] - 1) / (rs[k] - 1) : 1.0;
          const double t3 = t5 * skmm[k] * skmm[k] * d[k * 3 + 2] / (rs[k] * rs[k]);
          v3[k] += t4 * t4 * t3;
          for (size_t i = 0; i < ng1; ++i) {
            const double t1 = t4 * c[i * ng + k];
            v2[i * ng + k] -= t1 * t4 * t3;
            for (size_t j = 0; j <= i; ++j) v[i * ng1 + j] += t1 * t4 * c[j * ng + k] * t3;
          }
        }
    }
    if (lu + 1 >= n) break;
    for (size_t i = ll; i <= lu; ++i) rs[ig[i]] -= 1;
    fm = f;
    memcpy(f1m, f1, ng * sizeof *f1);
    memcpy(skmm, skm, ng * sizeof *skm);
    ll = lu + 1;
  }
  for (size_t i = 0; i < ng1; ++i)
    for (size_t j = 0; j <= i; ++j) {
      for (size_t k = 0; k < ng; ++k)
        v[i * ng1 + j] += c[i * ng + k] * c[j * ng + k] * v3[k] + c[i * ng + k] * v2[j * ng + k] + c[j * ng + k] * v2[i * ng + k];
      v[j * ng1 + i] = v[i * ng1 + j];
    }
  datamunge_free(rs);
  datamunge_free(f1m);
  datamunge_free(f1);
  datamunge_free(skmm);
  datamunge_free(skm);
  datamunge_free(v3);
  datamunge_free(c);
  datamunge_free(a);
  datamunge_free(v2);
  datamunge_free(d);
  return DATAMUNGE_OK;
}

void datamunge_stats_GrayTests_clear(datamunge_stats_GrayTests* t) {
  if (!t) return;
  datamunge_free(t->causes);
  datamunge_free(t->scores);
  datamunge_free(t->variances);
  datamunge_free(t->statistics);
  datamunge_free(t->p_values);
  memset(t, 0, sizeof *t);
}

static int int_cmp(const void* pa, const void* pb) {
  const int a = *(const int*)pa, b = *(const int*)pb;
  return a < b ? -1 : (b < a ? 1 : 0);
}

/* Sorts and deduplicates; returns the new length. */
static size_t unique_sorted(int* v, size_t n) {
  qsort(v, n, sizeof *v, int_cmp);
  size_t c = 0;
  for (size_t i = 0; i < n; ++i)
    if (c == 0 || v[c - 1] != v[i]) v[c++] = v[i];
  return c;
}

datamunge_status datamunge_stats_gray_test(const datamunge_stats_CompetingRiskObservation* observations, size_t n,
                                           const int* groups, size_t groups_size, double rho, const int* strata_in,
                                           size_t strata_size, datamunge_stats_GrayTests* out) {
  memset(out, 0, sizeof *out);
  if (n == 0 || groups_size != n || (strata_size != 0 && strata_size != n))
    return invalid("gray_test: need one group (and stratum) per observation");
  if (!isfinite(rho) || rho < 0) return invalid("gray_test: rho must be finite and nonnegative");
  int* labels = (int*)datamunge_calloc(n, sizeof(int));
  int* causes = (int*)datamunge_calloc(n, sizeof(int));
  int* strata = (int*)datamunge_calloc(n, sizeof(int));
  int* stratum_labels = (int*)datamunge_calloc(n, sizeof(int));
  DKey* order = (DKey*)datamunge_calloc(n, sizeof(DKey));
  double* y = dalloc(n);
  int* m = (int*)datamunge_calloc(n, sizeof(int));
  size_t* ig = zalloc(n);
  double *s = NULL, *v = NULL, *L = NULL, *solution = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!labels || !causes || !strata || !stratum_labels || !order || !y || !m || !ig) {
    st = no_memory();
    goto done;
  }
  memcpy(labels, groups, n * sizeof *labels);
  const size_t ng = unique_sorted(labels, n);
  if (ng < 2) {
    st = invalid("gray_test: need at least two groups");
    goto done;
  }
  size_t cause_count = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_CompetingRiskObservation* o = &observations[i];
    if (!isfinite(o->time) || o->time < 0 || o->cause < 0) {
      st = invalid("gray_test: invalid time or cause");
      goto done;
    }
    if (o->cause > 0) causes[cause_count++] = o->cause;
  }
  cause_count = unique_sorted(causes, cause_count);
  if (cause_count == 0) {
    st = invalid("gray_test: no failures");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    order[i].key = observations[i].time;
    order[i].index = i;
  }
  qsort(order, n, sizeof *order, dkey_cmp); /* stable by construction: ties keep the input order */
  for (size_t i = 0; i < n; ++i) strata[i] = strata_size ? strata_in[i] : 0;
  memcpy(stratum_labels, strata, n * sizeof *strata);
  const size_t stratum_count = unique_sorted(stratum_labels, n);
  const size_t ng1 = ng - 1;
  s = dalloc(ng1);
  v = dalloc(ng1 * ng1);
  L = dalloc(ng1 * ng1);
  solution = dalloc(ng1);
  out->causes = (int*)datamunge_calloc(cause_count, sizeof(int));
  out->scores = dalloc(cause_count * ng1);
  out->variances = dalloc(cause_count * ng1 * ng1);
  out->statistics = dalloc(cause_count);
  out->p_values = dalloc(cause_count);
  if (!s || !v || !L || !solution || !out->causes || !out->scores || !out->variances || !out->statistics ||
      !out->p_values) {
    st = no_memory();
    goto done;
  }
  out->df = ng1;
  for (size_t ci = 0; ci < cause_count; ++ci) {
    const int cause = causes[ci];
    double* score = out->scores + ci * ng1;
    double* variance = out->variances + ci * ng1 * ng1;
    for (size_t sl = 0; sl < stratum_count; ++sl) {
      const int label = stratum_labels[sl];
      size_t count = 0;
      for (size_t a = 0; a < n; ++a) {
        const size_t i = order[a].index;
        if (strata[i] != label) continue;
        y[count] = observations[i].time;
        m[count] = observations[i].cause == 0 ? 0 : observations[i].cause == cause ? 1 : 2;
        size_t lo = 0, hi = ng;
        while (lo < hi) {
          const size_t mid = lo + (hi - lo) / 2;
          if (labels[mid] < groups[i])
            lo = mid + 1;
          else
            hi = mid;
        }
        ig[count] = lo;
        ++count;
      }
      if ((st = gray_stratum(y, m, ig, count, ng, rho, s, v)) != DATAMUNGE_OK) goto done;
      for (size_t a = 0; a + 1 < ng; ++a) {
        score[a] += s[a];
        for (size_t b = 0; b + 1 < ng; ++b) variance[a * ng1 + b] += v[a * ng1 + b];
      }
    }
    for (size_t a = 0; a < ng1 * ng1; ++a) L[a] = 0.0;
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(variance, ng1, ng1), datamunge_mat_f64_of(L, ng1, ng1),
                                            &ok)) != DATAMUNGE_OK)
      goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gray_test: score variance is singular");
      goto done;
    }
    for (size_t a = 0; a < ng1; ++a) solution[a] = 0.0;
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, ng1, ng1), ok,
                                                               datamunge_cvec_f64_of(score, ng1),
                                                               datamunge_vec_f64_of(solution, ng1))) != DATAMUNGE_OK)
      goto done;
    double statistic = 0;
    for (size_t a = 0; a + 1 < ng; ++a) statistic += solution[a] * score[a];
    out->causes[ci] = cause;
    out->statistics[ci] = statistic;
    out->p_values[ci] = datamunge_stats_detail_chi_squared_test_survival(statistic, (double)(ng - 1));
    out->count = ci + 1;
  }
done:
  datamunge_free(labels);
  datamunge_free(causes);
  datamunge_free(strata);
  datamunge_free(stratum_labels);
  datamunge_free(order);
  datamunge_free(y);
  datamunge_free(m);
  datamunge_free(ig);
  datamunge_free(s);
  datamunge_free(v);
  datamunge_free(L);
  datamunge_free(solution);
  if (st != DATAMUNGE_OK) datamunge_stats_GrayTests_clear(out);
  return st;
}
