/** @file staggered_did.c
 *  @brief Callaway-Sant'Anna group-time effects and aggregations (C port of staggered_did.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/staggered_did.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define OOM() datamunge_error(DATAMUNGE_NO_MEMORY, "staggered_did: out of memory")

/* Grows *p (element size elem) so that it holds at least need elements. */
static bool reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return true;
  size_t c = *cap ? *cap : 8;
  while (c < need) {
    if (c > SIZE_MAX / 2) return false;
    c *= 2;
  }
  if (c > SIZE_MAX / elem) return false;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return false;
  *p = q;
  *cap = c;
  return true;
}

/* Stable merge sort of indices by key[index] ascending (keys finite). */
static void sort_by_key(size_t* o, size_t* tmp, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = key[o[j]] < key[o[i]] ? o[j++] : o[i++];
      while (i < mid) tmp[k++] = o[i++];
      while (j < hi) tmp[k++] = o[j++];
    }
    memcpy(o, tmp, n * sizeof(size_t));
    if (width > SIZE_MAX / 2) break;
  }
}

static double influence_se(const double* f, size_t n) {
  double ss = 0;
  for (size_t i = 0; i < n; ++i) ss += f[i] * f[i];
  return sqrt(ss) / (double)n;
}

static datamunge_causal_AggregatedEffect make_effect(double key, double att, const double* f, size_t n, double z) {
  const double se = influence_se(f, n);
  datamunge_causal_AggregatedEffect e = {key, att, se, att - z * se, att + z * se};
  return e;
}

/* R did's aggregation: weights pg_k / sum(pg_keep) plus the weight influence function. inf is K x n. */
static double combine(const size_t* keep, size_t nk, const double* att, const double* pg, const double* group,
                      const double* inf, const double* unit_group, size_t n, double* f) {
  double total = 0;
  for (size_t a = 0; a < nk; ++a) total += pg[keep[a]];
  double estimate = 0;
  for (size_t i = 0; i < n; ++i) f[i] = 0.0;
  for (size_t a = 0; a < nk; ++a) {
    const size_t k = keep[a];
    const double w = pg[k] / total;
    estimate += w * att[k];
    for (size_t i = 0; i < n; ++i) f[i] += w * inf[k * n + i];
  }
  for (size_t i = 0; i < n; ++i) {
    double row_sum = 0;
    for (size_t a = 0; a < nk; ++a) row_sum += (unit_group[i] == group[keep[a]] ? 1.0 : 0.0) - pg[keep[a]];
    for (size_t a = 0; a < nk; ++a) {
      const size_t k = keep[a];
      const double if1 = ((unit_group[i] == group[k] ? 1.0 : 0.0) - pg[k]) / total;
      const double if2 = row_sum * pg[k] / (total * total);
      f[i] += (if1 - if2) * att[k];
    }
  }
  return estimate;
}

void datamunge_causal_StaggeredDid_free(datamunge_causal_StaggeredDid* r) {
  if (!r) return;
  datamunge_free(r->group_time);
  datamunge_free(r->event_study);
  datamunge_free(r->by_group);
  memset(r, 0, sizeof *r);
}

/* Index of the period equivalent to x in the sorted distinct periods (present by construction). */
static size_t find_period(const double* periods, size_t T, double x) {
  size_t lo = 0, hi = T;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (periods[mid] < x)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

datamunge_status datamunge_causal_staggered_did(const double* unit, const double* period, const double* cohort,
                                                const double* outcome, size_t rows,
                                                const datamunge_causal_StaggeredDidOptions* options,
                                                datamunge_causal_StaggeredDid* out) {
  const datamunge_causal_StaggeredDidOptions o = options ? *options : datamunge_causal_StaggeredDidOptions_default();
  if (rows == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "staggered_did: unit, period, cohort and outcome must have equal length");
  if (!(o.confidence > 0 && o.confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: confidence must lie in (0, 1)");
  for (size_t r = 0; r < rows; ++r)
    if (!isfinite(unit[r]) || !isfinite(period[r]) || !isfinite(cohort[r]) || !isfinite(outcome[r]) || cohort[r] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: values must be finite and cohorts nonnegative");
  if (rows > SIZE_MAX / (4 * sizeof(double))) return OOM();

  datamunge_status s = DATAMUNGE_OK;
  datamunge_causal_StaggeredDid res;
  memset(&res, 0, sizeof res);
  size_t gt_cap = 0, es_cap = 0, bg_cap = 0;
  /* scratch */
  size_t *order = NULL, *tmp = NULL, *uidx = NULL, *kept = NULL, *keep = NULL, *cohort_count = NULL, *ev_order = NULL;
  double *periods = NULL, *y = NULL, *g_of = NULL, *unit_group = NULL, *cohorts = NULL, *f = NULL, *dyn_f = NULL;
  double *inf = NULL, *att = NULL, *pg = NULL, *group = NULL, *time = NULL, *ev_key = NULL;
  double *c_att = NULL, *c_pg = NULL, *c_key = NULL, *c_inf = NULL;
  bool* first = NULL;
  size_t inf_cap = 0, k_cap = 0;

  order = (size_t*)datamunge_alloc(rows * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(rows * sizeof(size_t));
  uidx = (size_t*)datamunge_alloc(rows * sizeof(size_t));
  periods = (double*)datamunge_alloc(rows * sizeof(double));
  first = (bool*)datamunge_calloc(rows, sizeof(bool));
  if (!order || !tmp || !uidx || !periods || !first) goto oom;

  /* Distinct periods ascending; among equal values the first in row order (as std::set). */
  for (size_t r = 0; r < rows; ++r) order[r] = r;
  sort_by_key(order, tmp, rows, period);
  size_t T = 0;
  for (size_t a = 0; a < rows; ++a)
    if (a == 0 || period[order[a - 1]] < period[order[a]]) periods[T++] = period[order[a]];

  /* Unit indices in order of first appearance (as std::map::emplace with size()). */
  for (size_t r = 0; r < rows; ++r) order[r] = r;
  sort_by_key(order, tmp, rows, unit);
  for (size_t a = 0; a < rows; ++a)
    if (a == 0 || unit[order[a - 1]] < unit[order[a]]) first[order[a]] = true;
  size_t all_units = 0;
  for (size_t r = 0; r < rows; ++r)
    if (first[r]) tmp[r] = all_units++;
  for (size_t a = 0, head = 0; a < rows; ++a) {
    if (first[order[a]]) head = order[a];
    uidx[order[a]] = tmp[head];
  }
  if (all_units > SIZE_MAX / T || rows != all_units * T) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                        "staggered_did: the panel must be balanced (every unit in every period once)");
    goto done;
  }
  y = (double*)datamunge_alloc(rows * sizeof(double));
  g_of = (double*)datamunge_alloc(all_units * sizeof(double));
  if (!y || !g_of) goto oom;
  for (size_t i = 0; i < rows; ++i) y[i] = NAN;
  for (size_t i = 0; i < all_units; ++i) g_of[i] = NAN;
  for (size_t r = 0; r < rows; ++r) {
    const size_t i = uidx[r], t = find_period(periods, T, period[r]);
    if (!isnan(y[i * T + t])) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: duplicate unit-period observation");
      goto done;
    }
    y[i * T + t] = outcome[r];
    const double g = cohort[r] > periods[T - 1] ? 0.0 : cohort[r];
    if (!isnan(g_of[i]) && g_of[i] != g) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: cohort must be constant within a unit");
      goto done;
    }
    g_of[i] = g;
  }
  kept = (size_t*)datamunge_alloc(all_units * sizeof(size_t));
  unit_group = (double*)datamunge_alloc(all_units * sizeof(double));
  cohorts = (double*)datamunge_alloc(all_units * sizeof(double));
  cohort_count = (size_t*)datamunge_alloc(all_units * sizeof(size_t));
  keep = (size_t*)datamunge_alloc(all_units * sizeof(size_t));
  if (!kept || !unit_group || !cohorts || !cohort_count || !keep) goto oom;
  size_t n = 0;
  for (size_t i = 0; i < all_units; ++i)
    if (g_of[i] == 0 || g_of[i] > periods[0]) kept[n++] = i;
  /* Distinct positive cohorts ascending with their sizes (as std::map). */
  size_t npos = 0;
  for (size_t k = 0; k < n; ++k) {
    unit_group[k] = g_of[kept[k]];
    if (unit_group[k] > 0) keep[npos++] = k;
  }
  sort_by_key(keep, tmp, npos, unit_group);
  size_t C = 0;
  for (size_t a = 0; a < npos; ++a) {
    if (a == 0 || unit_group[keep[a - 1]] < unit_group[keep[a]]) {
      cohorts[C] = unit_group[keep[a]];
      cohort_count[C++] = 0;
    }
    ++cohort_count[C - 1];
  }
  if (C == 0) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: no cohort is treated within the panel");
    goto done;
  }
  const double a_ = (double)o.anticipation;
  double z = 0;
  if ((s = datamunge_random_normal_quantile(0.5 + o.confidence / 2, 0.0, 1.0, &z)) != DATAMUNGE_OK) goto done;
  res.units = n;
  if (n > SIZE_MAX / sizeof(double)) goto oom;
  /* order and tmp (rows >= n entries) are reused as the treated and control lists. */
  size_t* treated = order;
  size_t* controls = tmp;
  size_t K = 0;
  for (size_t c = 0; c < C; ++c) {
    const double g = cohorts[c];
    const size_t size = cohort_count[c];
    ptrdiff_t post_base = -1;
    for (size_t t = 0; t < T; ++t)
      if (periods[t] + a_ < g) post_base = (ptrdiff_t)t;
    if (post_base < 0) continue;
    for (size_t t = 0; t < T; ++t) {
      const bool post = periods[t] + a_ >= g;
      ptrdiff_t b = post_base;
      if (!post && o.base_period == DATAMUNGE_CAUSAL_DID_BASE_VARYING) b = (ptrdiff_t)t - 1;
      if (b < 0) continue;
      const double base = periods[(size_t)b];
      datamunge_causal_GroupTimeEffect e;
      memset(&e, 0, sizeof e);
      e.group = g;
      e.time = periods[t];
      e.base = base;
      if (K + 1 > SIZE_MAX / sizeof(double) / n) goto oom;
      if (!reserve((void**)&inf, &inf_cap, (K + 1) * n, sizeof(double)) ||
          !reserve((void**)&res.group_time, &gt_cap, K + 1, sizeof(datamunge_causal_GroupTimeEffect)))
        goto oom;
      if (K + 1 > k_cap) {
        size_t cap = k_cap;
        if (!reserve((void**)&att, &cap, K + 1, sizeof(double))) goto oom;
        cap = k_cap;
        if (!reserve((void**)&pg, &cap, K + 1, sizeof(double))) goto oom;
        cap = k_cap;
        if (!reserve((void**)&group, &cap, K + 1, sizeof(double))) goto oom;
        cap = k_cap;
        if (!reserve((void**)&time, &cap, K + 1, sizeof(double))) goto oom;
        k_cap = cap;
      }
      double* fk = inf + K * n;
      for (size_t i = 0; i < n; ++i) fk[i] = 0.0;
      size_t nt = 0, nc = 0;
      const double later = periods[t] < base ? base : periods[t];
      for (size_t k = 0; k < n; ++k) {
        const double gk = unit_group[k];
        if (gk == g)
          treated[nt++] = k;
        else if (gk == 0 || (o.control_group == DATAMUNGE_CAUSAL_DID_NOT_YET_TREATED && gk > later + a_))
          controls[nc++] = k;
      }
      e.treated = nt;
      e.controls = nc;
      if ((size_t)b == t) {
        e.att = 0;
        e.standard_error = e.lower = e.upper = NAN;
      } else {
        if (nc == 0) {
          s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "staggered_did: no comparison units for a group-time effect");
          goto done;
        }
#define CHANGE(k) (y[kept[k] * T + t] - y[kept[k] * T + (size_t)b])
        double mt = 0, mc = 0;
        for (size_t q = 0; q < nt; ++q) mt += CHANGE(treated[q]) / (double)nt;
        for (size_t q = 0; q < nc; ++q) mc += CHANGE(controls[q]) / (double)nc;
        e.att = mt - mc;
        const double nn = (double)n;
        for (size_t q = 0; q < nt; ++q) fk[treated[q]] = nn * (CHANGE(treated[q]) - mt) / (double)nt;
        for (size_t q = 0; q < nc; ++q) fk[controls[q]] = -nn * (CHANGE(controls[q]) - mc) / (double)nc;
#undef CHANGE
        e.standard_error = influence_se(fk, n);
        e.lower = e.att - z * e.standard_error;
        e.upper = e.att + z * e.standard_error;
      }
      res.group_time[K] = e;
      att[K] = e.att;
      pg[K] = (double)size / (double)n;
      group[K] = g;
      time[K] = periods[t];
      ++K;
    }
  }
  res.group_time_count = K;
  f = (double*)datamunge_alloc(n * sizeof(double) + 1);
  dyn_f = (double*)datamunge_calloc(n + 1, sizeof(double));
  ev_order = (size_t*)datamunge_alloc(K * sizeof(size_t) + 1);
  ev_key = (double*)datamunge_alloc(K * sizeof(double) + 1);
  size_t* ktmp = (size_t*)datamunge_alloc(K * sizeof(size_t) + 1);
  if (!f || !dyn_f || !ev_order || !ev_key || !ktmp) {
    datamunge_free(ktmp);
    goto oom;
  }
  /* Event study: group-time indices grouped by t - g ascending, each in index order (as std::map). */
  for (size_t k = 0; k < K; ++k) {
    ev_key[k] = time[k] - group[k];
    ev_order[k] = k;
  }
  sort_by_key(ev_order, ktmp, K, ev_key);
  datamunge_free(ktmp);
  double dynamic_sum = 0;
  size_t dynamic_count = 0;
  for (size_t a = 0; a < K;) {
    size_t bnd = a + 1;
    while (bnd < K && !(ev_key[ev_order[a]] < ev_key[ev_order[bnd]])) ++bnd;
    const double e = ev_key[ev_order[a]];
    const double estimate = combine(ev_order + a, bnd - a, att, pg, group, inf, unit_group, n, f);
    datamunge_causal_AggregatedEffect effect = make_effect(e, estimate, f, n, z);
    for (size_t q = a; q < bnd; ++q)
      if (isnan(res.group_time[ev_order[q]].standard_error)) {
        effect.standard_error = effect.lower = effect.upper = NAN;
        break;
      }
    if (!reserve((void**)&res.event_study, &es_cap, res.event_study_count + 1, sizeof effect)) goto oom;
    res.event_study[res.event_study_count++] = effect;
    if (e >= 0) {
      dynamic_sum += estimate;
      ++dynamic_count;
      for (size_t i = 0; i < n; ++i) dyn_f[i] += f[i];
    }
    a = bnd;
  }
  if (dynamic_count > 0) {
    for (size_t i = 0; i < n; ++i) dyn_f[i] /= (double)dynamic_count;
    res.dynamic_overall = make_effect(0, dynamic_sum / (double)dynamic_count, dyn_f, n, z);
  }
  /* Cohort averages over post-treatment periods, then weighted by cohort share. */
  c_att = (double*)datamunge_alloc(C * sizeof(double));
  c_pg = (double*)datamunge_alloc(C * sizeof(double));
  c_key = (double*)datamunge_alloc(C * sizeof(double));
  if (!c_att || !c_pg || !c_key) goto oom;
  if (n && C > SIZE_MAX / sizeof(double) / n) goto oom;
  c_inf = (double*)datamunge_alloc(C * n * sizeof(double) + 1);
  if (!c_inf) goto oom;
  size_t* kk = ev_order; /* reuse: K entries */
  size_t CC = 0;
  for (size_t c = 0; c < C; ++c) {
    const double g = cohorts[c];
    size_t nk = 0;
    for (size_t k = 0; k < K; ++k)
      if (group[k] == g && time[k] >= g) kk[nk++] = k;
    if (nk == 0) continue;
    double estimate = 0;
    double* fc = c_inf + CC * n;
    for (size_t i = 0; i < n; ++i) fc[i] = 0.0;
    for (size_t q = 0; q < nk; ++q) {
      const size_t k = kk[q];
      estimate += att[k] / (double)nk;
      for (size_t i = 0; i < n; ++i) fc[i] += inf[k * n + i] / (double)nk;
    }
    if (!reserve((void**)&res.by_group, &bg_cap, res.by_group_count + 1, sizeof(datamunge_causal_AggregatedEffect)))
      goto oom;
    res.by_group[res.by_group_count++] = make_effect(g, estimate, fc, n, z);
    c_att[CC] = estimate;
    c_pg[CC] = (double)cohort_count[c] / (double)n;
    c_key[CC] = g;
    ++CC;
  }
  if (CC > 0) {
    for (size_t c = 0; c < CC; ++c) keep[c] = c;
    const double estimate = combine(keep, CC, c_att, c_pg, c_key, c_inf, unit_group, n, f);
    res.group_overall = make_effect(0, estimate, f, n, z);
  }
  size_t np = 0;
  for (size_t k = 0; k < K; ++k)
    if (time[k] >= group[k]) kk[np++] = k;
  if (np > 0) {
    const double estimate = combine(kk, np, att, pg, group, inf, unit_group, n, f);
    res.simple = make_effect(0, estimate, f, n, z);
  }
  *out = res;
  memset(&res, 0, sizeof res);
  goto done;
oom:
  s = OOM();
done:
  datamunge_causal_StaggeredDid_free(&res);
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(uidx);
  datamunge_free(periods);
  datamunge_free(first);
  datamunge_free(y);
  datamunge_free(g_of);
  datamunge_free(kept);
  datamunge_free(keep);
  datamunge_free(unit_group);
  datamunge_free(cohorts);
  datamunge_free(cohort_count);
  datamunge_free(f);
  datamunge_free(dyn_f);
  datamunge_free(inf);
  datamunge_free(att);
  datamunge_free(pg);
  datamunge_free(group);
  datamunge_free(time);
  datamunge_free(ev_order);
  datamunge_free(ev_key);
  datamunge_free(c_att);
  datamunge_free(c_pg);
  datamunge_free(c_key);
  datamunge_free(c_inf);
  return s;
}
