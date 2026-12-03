/** @file generalizability.c
 *  @brief ANOVA (expected mean square) variance components for crossed designs, and D-studies. */
#include <datamunge/stats/generalizability.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t gs_mask; /* factor subsets over at most 31 factors */

static int popcount32(gs_mask x) {
  int n = 0;
  for (; x; x &= x - 1) ++n;
  return n;
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Marginal means over the factors in mask (others averaged), row-major over those factors.
   sum must hold the product of the kept levels; idx holds m entries. */
static void marginal_means(const double* x, size_t nx, const size_t* levels, size_t m, gs_mask mask, double* sum,
                           size_t* idx) {
  size_t size = 1;
  for (size_t f = 0; f < m; ++f)
    if (mask >> f & 1U) size *= levels[f];
  for (size_t i = 0; i < size; ++i) sum[i] = 0.0;
  for (size_t f = 0; f < m; ++f) idx[f] = 0;
  for (size_t cell = 0; cell < nx; ++cell) {
    size_t key = 0;
    for (size_t f = 0; f < m; ++f)
      if (mask >> f & 1U) key = key * levels[f] + idx[f];
    sum[key] += x[cell];
    for (size_t f = m; f-- > 0;) { /* advance the row-major counter */
      if (++idx[f] < levels[f]) break;
      idx[f] = 0;
    }
  }
  const double per = (double)nx / (double)size;
  for (size_t i = 0; i < size; ++i) sum[i] /= per;
}

/* Sum of squares of the effect of a factor subset by inclusion-exclusion over marginal means. */
static datamunge_status sum_of_squares(const double* x, size_t nx, const size_t* levels, size_t m, gs_mask mask,
                                       double* out) {
  size_t fs[32];
  size_t nfs = 0;
  for (size_t f = 0; f < m; ++f)
    if (mask >> f & 1U) fs[nfs++] = f;
  size_t size = 1;
  for (size_t a = 0; a < nfs; ++a) size *= levels[fs[a]];
  double* effect = (double*)datamunge_alloc(2 * size * sizeof(double));
  size_t* idx = (size_t*)datamunge_alloc((m + 1) * sizeof(size_t));
  if (!effect || !idx) {
    datamunge_free(effect);
    datamunge_free(idx);
    return no_memory();
  }
  double* mt = effect + size;
  for (size_t c = 0; c < size; ++c) effect[c] = 0.0;
  size_t aidx[32];
  /* alpha_S = sum over T subset of S of (-1)^{|S|-|T|} mean_T, each mean_T broadcast over S's cells. */
  for (gs_mask t = mask;; t = (t - 1) & mask) {
    marginal_means(x, nx, levels, m, t, mt, idx);
    const double sign = (popcount32(mask) - popcount32(t)) % 2 == 0 ? 1.0 : -1.0;
    for (size_t a = 0; a < nfs; ++a) aidx[a] = 0;
    for (size_t c = 0; c < size; ++c) {
      size_t key = 0;
      for (size_t a = 0; a < nfs; ++a)
        if (t >> fs[a] & 1U) key = key * levels[fs[a]] + aidx[a];
      effect[c] += sign * mt[key];
      for (size_t a = nfs; a-- > 0;) {
        if (++aidx[a] < levels[fs[a]]) break;
        aidx[a] = 0;
      }
    }
    if (t == 0) break;
  }
  double ss = 0;
  for (size_t c = 0; c < size; ++c) ss += effect[c] * effect[c];
  datamunge_free(effect);
  datamunge_free(idx);
  *out = ss * (double)nx / (double)size;
  return DATAMUNGE_OK;
}

void datamunge_stats_GStudy_free(datamunge_stats_GStudy* g) {
  if (!g) return;
  for (size_t i = 0; i < g->component_count; ++i)
    if (g->components) datamunge_free(g->components[i].factors);
  datamunge_free(g->components);
  datamunge_free(g->levels);
  memset(g, 0, sizeof *g);
}

/* Product of the levels of the factors not in s. */
static double not_in(const size_t* levels, size_t m, gs_mask s) {
  double p = 1;
  for (size_t f = 0; f < m; ++f)
    if (!(s >> f & 1U)) p *= (double)levels[f];
  return p;
}

static datamunge_status g_study_impl(const double* scores, size_t nx, const size_t* levels, size_t m, gs_mask* masks,
                                     size_t* pos, double* ms, double* df, double* ss, double* coef,
                                     datamunge_stats_GStudy* g) {
  const gs_mask full = (gs_mask)((1U << m) - 1);
  size_t e = 0;
  for (int k = 1; k <= (int)m; ++k)
    for (gs_mask s = 1; s <= full; ++s)
      if (popcount32(s) == k) {
        pos[s] = e;
        masks[e++] = s;
      }
  for (size_t i = 0; i < e; ++i) {
    DATAMUNGE_TRY(sum_of_squares(scores, nx, levels, m, masks[i], &ss[i]));
    df[i] = 1;
    for (size_t f = 0; f < m; ++f)
      if (masks[i] >> f & 1U) df[i] *= (double)(levels[f] - 1);
    ms[i] = ss[i] / df[i];
  }
  /* Coefficients of each raw variance component on the mean squares, from the top down. */
  for (size_t i = e; i-- > 0;) {
    const gs_mask s = masks[i];
    double* c = coef + i * e;
    for (size_t a = 0; a < e; ++a) c[a] = 0.0;
    c[i] = 1;
    for (gs_mask t = full; t > 0; --t)
      if ((t & s) == s && t != s) {
        const double* cj = coef + pos[t] * e;
        for (size_t a = 0; a < e; ++a) c[a] -= not_in(levels, m, t) * cj[a];
      }
    for (size_t a = 0; a < e; ++a) c[a] /= not_in(levels, m, s);
  }
  g->components = (datamunge_stats_VarianceComponent*)datamunge_alloc(e * sizeof(datamunge_stats_VarianceComponent));
  if (!g->components) return no_memory();
  memset(g->components, 0, e * sizeof(datamunge_stats_VarianceComponent));
  g->component_count = e;
  double total = 0;
  for (size_t i = 0; i < e; ++i) {
    datamunge_stats_VarianceComponent* vc = &g->components[i];
    vc->factors = (size_t*)datamunge_alloc((size_t)popcount32(masks[i]) * sizeof(size_t));
    if (!vc->factors) return no_memory();
    for (size_t f = 0; f < m; ++f)
      if (masks[i] >> f & 1U) vc->factors[vc->factor_count++] = f;
    vc->df = df[i];
    vc->sum_of_squares = ss[i];
    vc->mean_square = ms[i];
    double se2 = 0;
    const double* ci = coef + i * e;
    for (size_t a = 0; a < e; ++a) {
      vc->raw_variance += ci[a] * ms[a];
      se2 += 2 * ci[a] * ci[a] * ms[a] * ms[a] / (df[a] + 2);
    }
    vc->variance = 0.0 < vc->raw_variance ? vc->raw_variance : 0.0;
    vc->standard_error = sqrt(se2);
    total += vc->variance;
  }
  for (size_t i = 0; i < e; ++i)
    g->components[i].percent = total > 0 ? 100 * g->components[i].variance / total : 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_g_study(const double* scores, size_t nx, const size_t* levels, size_t m,
                                         datamunge_stats_GStudy* out) {
  memset(out, 0, sizeof *out);
  if (m < 2 || m > 16) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "g_study: need between 2 and 16 factors");
  size_t n = 1;
  for (size_t f = 0; f < m; ++f) {
    if (levels[f] < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "g_study: every factor needs at least two levels");
    n *= levels[f];
  }
  int finite = 1;
  for (size_t i = 0; i < nx && finite; ++i) finite = isfinite(scores[i]);
  if (nx != n || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "g_study: need one finite score per cell of the crossed design");
  datamunge_stats_GStudy g;
  memset(&g, 0, sizeof g);
  g.levels = (size_t*)datamunge_alloc(m * sizeof(size_t));
  if (!g.levels) return no_memory();
  memcpy(g.levels, levels, m * sizeof(size_t));
  g.level_count = m;
  for (size_t i = 0; i < nx; ++i) g.grand_mean += scores[i] / (double)n;
  const size_t e = ((size_t)1 << m) - 1;
  gs_mask* masks = (gs_mask*)datamunge_alloc(e * sizeof(gs_mask));
  size_t* pos = (size_t*)datamunge_alloc((e + 1) * sizeof(size_t));
  double* vec = (double*)datamunge_alloc(3 * e * sizeof(double));
  double* coef = (double*)datamunge_alloc(e * e * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!masks || !pos || !vec || !coef)
    s = no_memory();
  else
    s = g_study_impl(scores, nx, levels, m, masks, pos, vec, vec + e, vec + 2 * e, coef, &g);
  datamunge_free(masks);
  datamunge_free(pos);
  datamunge_free(vec);
  datamunge_free(coef);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_GStudy_free(&g);
    return s;
  }
  *out = g;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_d_study(const datamunge_stats_GStudy* g, const double* facet_sizes, size_t count,
                                         datamunge_stats_DStudy* out) {
  const size_t m = g->level_count;
  int ok = count + 1 == m;
  for (size_t i = 0; i < count && ok; ++i) ok = facet_sizes[i] > 0 && isfinite(facet_sizes[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d_study: need one positive size per facet");
  datamunge_stats_DStudy d;
  memset(&d, 0, sizeof d);
  for (size_t i = 0; i < g->component_count; ++i) {
    const datamunge_stats_VarianceComponent* vc = &g->components[i];
    const int persons = vc->factor_count > 0 && vc->factors[0] == 0;
    double divisor = 1;
    for (size_t k = 0; k < vc->factor_count; ++k)
      if (vc->factors[k] != 0) divisor *= facet_sizes[vc->factors[k] - 1];
    if (persons && vc->factor_count == 1)
      d.universe_variance = vc->variance;
    else if (persons)
      d.relative_error += vc->variance / divisor;
    else
      d.absolute_error += vc->variance / divisor;
  }
  d.absolute_error += d.relative_error;
  const double p = d.universe_variance;
  d.generalizability = p + d.relative_error > 0 ? p / (p + d.relative_error) : 0.0;
  d.dependability = p + d.absolute_error > 0 ? p / (p + d.absolute_error) : 0.0;
  d.relative_sem = sqrt(d.relative_error);
  d.absolute_sem = sqrt(d.absolute_error);
  *out = d;
  return DATAMUNGE_OK;
}
