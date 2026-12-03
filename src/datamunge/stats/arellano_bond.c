/** @file arellano_bond.c
 *  @brief First-difference GMM, Windmeijer covariance and serial correlation tests behind
 *         datamunge/stats/arellano_bond.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/arellano_bond.h>
#include <datamunge/stats/detail/test_common.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef long double LD;

#define TRYA(expr)                     \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Arellano-Bond: out of memory"); }

static LD maxl(LD a, LD b) { return a < b ? b : a; }

/** @brief std::midpoint for long double (P0811R3 reference algorithm). */
static LD midpointl(LD a, LD b) {
  const LD lo = LDBL_MIN * 2, hi = LDBL_MAX / 2, abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Positive distance between sorted period labels, without signed overflow. */
static uint64_t distance(int64_t later, int64_t earlier) { return (uint64_t)later - (uint64_t)earlier; }

/** @brief Zeroed long double array of @p n (at least one element). */
static LD* zeros(size_t n) { return (LD*)datamunge_calloc(n ? n : 1, sizeof(LD)); }

/** @brief Grows @p *p to hold @p need elements of @p elem bytes. */
static int grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return 1;
  size_t c = *cap ? *cap : 16;
  while (c < need) c *= 2;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return 0;
  *p = q;
  *cap = c;
  return 1;
}

/** @brief Resizes @p *p to @p bytes, keeping the old block (still owned by the caller) on failure. */
static int resize(void** p, size_t bytes) {
  void* q = datamunge_realloc(*p, bytes);
  if (!q) return 0;
  *p = q;
  return 1;
}

static datamunge_status check_storage(size_t rows, size_t cols) {
  if (cols > 0 && rows > ((size_t)PTRDIFF_MAX / sizeof(LD)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Arellano-Bond: dense moment workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static datamunge_status output(LD value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Arellano-Bond: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ dense helpers (row-major) */

static datamunge_cmat_ld cm(const LD* a, size_t r, size_t c) {
  datamunge_cmat_ld v = {a, r, c, (ptrdiff_t)c, 1};
  return v;
}
static datamunge_mat_ld mm_(LD* a, size_t r, size_t c) {
  datamunge_mat_ld v = {a, r, c, (ptrdiff_t)c, 1};
  return v;
}
/** @brief out (r x c) = a (r x k) b (k x c), newly allocated. */
static datamunge_status mul(const LD* a, size_t r, size_t k, const LD* b, size_t c, LD** out) {
  *out = zeros(r * c);
  if (!*out) return no_memory();
  return datamunge_linalg_dense_matmul_ld(cm(a, r, k), cm(b, k, c), mm_(*out, r, c));
}
/** @brief out (c x r) = a' for a (r x c), newly allocated. */
static datamunge_status trans(const LD* a, size_t r, size_t c, LD** out) {
  *out = zeros(r * c);
  if (!*out) return no_memory();
  return datamunge_linalg_dense_transpose_ld(cm(a, r, c), mm_(*out, c, r));
}
/** @brief y (r) = a (r x c) x, newly allocated. */
static datamunge_status mulv(const LD* a, size_t r, size_t c, const LD* x, LD** y) {
  *y = zeros(r);
  if (!*y) return no_memory();
  datamunge_cvec_ld xv = {x, c, 1};
  datamunge_vec_ld yv = {*y, r, 1};
  return datamunge_linalg_dense_matvec_ld(cm(a, r, c), xv, yv);
}
/** @brief out = a b' for a (r x k), b (c x k). */
static datamunge_status mul_bt(const LD* a, size_t r, size_t k, const LD* b, size_t c, LD** out) {
  LD* bt = NULL;
  datamunge_status st = trans(b, c, k, &bt);
  if (st == DATAMUNGE_OK) st = mul(a, r, k, bt, c, out);
  datamunge_free(bt);
  return st;
}

static LD dot(const LD* a, const LD* b, size_t n) {
  LD s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
  return s;
}

/* ------------------------------------------------------------------ panel */

/** @brief Sparse instrument entry. */
typedef struct Inst {
  size_t col;
  LD value;
} Inst;

/** @brief Instrument key (variable, period, lag) and its column. */
typedef struct Key {
  size_t var;
  int64_t period;
  uint64_t lag;
  size_t id;
} Key;

/** @brief Scaled equations grouped by unit. */
typedef struct Panel {
  size_t n, slopes, q, ngroups, nlevels;
  size_t* original;
  int64_t* time;
  LD* response;
  LD* design; /* n x slopes */
  size_t* istart;
  size_t* icount;
  Inst* inst;
  size_t ninst;
  size_t* gbegin;
  size_t* gend;
  int64_t* levels;
  LD* design_scale;
  LD response_scale;
  /* build state */
  size_t cap_eq, cap_d0, cap_inst, cap_g, nkeys, cap_keys;
  LD* d0;
  Key* keys;
} Panel;

static void panel_free(Panel* P) {
  datamunge_free(P->original);
  datamunge_free(P->time);
  datamunge_free(P->response);
  datamunge_free(P->design);
  datamunge_free(P->istart);
  datamunge_free(P->icount);
  datamunge_free(P->inst);
  datamunge_free(P->gbegin);
  datamunge_free(P->gend);
  datamunge_free(P->levels);
  datamunge_free(P->design_scale);
  datamunge_free(P->d0);
  datamunge_free(P->keys);
}

static int key_cmp(const Key* a, size_t var, int64_t period, uint64_t lag) {
  if (a->var != var) return a->var < var ? -1 : 1;
  if (a->period != period) return a->period < period ? -1 : 1;
  if (a->lag != lag) return a->lag < lag ? -1 : 1;
  return 0;
}

/** @brief Appends an instrument entry, assigning a new column to an unseen key (std::map try_emplace). */
static datamunge_status add_instrument(Panel* P, size_t var, int64_t period, uint64_t lag, LD value) {
  size_t lo = 0, hi = P->nkeys;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (key_cmp(&P->keys[mid], var, period, lag) < 0) lo = mid + 1;
    else hi = mid;
  }
  size_t id;
  if (lo < P->nkeys && key_cmp(&P->keys[lo], var, period, lag) == 0) {
    id = P->keys[lo].id;
  } else {
    if (!grow((void**)&P->keys, &P->cap_keys, P->nkeys + 1, sizeof(Key))) return no_memory();
    memmove(&P->keys[lo + 1], &P->keys[lo], (P->nkeys - lo) * sizeof(Key));
    id = P->nkeys;
    P->keys[lo].var = var;
    P->keys[lo].period = period;
    P->keys[lo].lag = lag;
    P->keys[lo].id = id;
    ++P->nkeys;
  }
  if (!grow((void**)&P->inst, &P->cap_inst, P->ninst + 1, sizeof(Inst))) return no_memory();
  P->inst[P->ninst].col = id;
  P->inst[P->ninst].value = value;
  ++P->ninst;
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of row indices by (unit, time). */
static void sort_rows(size_t* a, size_t* tmp, size_t n, const int64_t* unit, const int64_t* time) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_rows(a, tmp, h, unit, time);
  sort_rows(a + h, tmp, n - h, unit, time);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    const size_t x = a[i], y = a[j];
    const int less = unit[y] < unit[x] || (unit[y] == unit[x] && time[y] < time[x]);
    tmp[k++] = less ? a[j++] : a[i++];
  }
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

#define PRED(r, c) X.data[(ptrdiff_t)(r) * X.row_stride + (ptrdiff_t)(c) * X.col_stride]

static datamunge_status build_panel(datamunge_cmat_f64 X, const double* response, size_t nobs, const int64_t* unit,
                                    const int64_t* time, const datamunge_stats_ArellanoBondOptions* o, Panel* P) {
  const size_t p = X.cols;
  datamunge_status st = DATAMUNGE_OK;
  size_t* idx = (size_t*)datamunge_alloc(nobs * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(nobs * sizeof(size_t));
  LD* z_scale = NULL;
  Inst* rebuilt = NULL;
  if (!idx || !tmp) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < nobs; ++i) idx[i] = i;
  sort_rows(idx, tmp, nobs, unit, time);
  for (size_t i = 1; i < nobs; ++i)
    if (unit[idx[i]] == unit[idx[i - 1]] && time[idx[i]] == time[idx[i - 1]]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Arellano-Bond: duplicate period within a unit");
      goto done;
    }
#define TYPE(k) (o->regressor_type_count ? o->regressor_types[k] : DATAMUNGE_STATS_ARELLANO_BOND_STRICTLY_EXOGENOUS)
  for (size_t ub = 0; ub < nobs;) {
    size_t ue = ub + 1;
    while (ue < nobs && unit[idx[ue]] == unit[idx[ub]]) ++ue;
    const size_t* ind = idx + ub;
    const size_t count = ue - ub;
    const size_t begin = P->n;
    for (size_t j = 2; j < count; ++j) {
      const size_t i = ind[j], past = ind[j - 1], earlier = ind[j - 2];
      const int64_t period = time[i];
      if (distance(period, time[past]) != 1 || distance(time[past], time[earlier]) != 1) continue;
      const size_t e = P->n;
      if (!grow((void**)&P->original, &P->cap_eq, e + 1, sizeof(size_t))) {
        st = no_memory();
        goto done;
      }
      /* Parallel arrays share cap_eq: keep each at that capacity. */
      if (!resize((void**)&P->time, P->cap_eq * sizeof(int64_t)) || !resize((void**)&P->response, P->cap_eq * sizeof(LD)) ||
          !resize((void**)&P->istart, P->cap_eq * sizeof(size_t)) ||
          !resize((void**)&P->icount, P->cap_eq * sizeof(size_t))) {
        st = no_memory();
        goto done;
      }
      if (!grow((void**)&P->d0, &P->cap_d0, (e + 1) * (p + 1), sizeof(LD))) {
        st = no_memory();
        goto done;
      }
      LD* d = P->d0 + e * (p + 1);
      const size_t inst_begin = P->ninst;
      P->original[e] = i;
      P->time[e] = period;
      P->response[e] = (LD)response[i] - response[past];
      d[0] = (LD)response[past] - response[earlier];
      for (size_t k = 0; k < p; ++k) {
        d[k + 1] = (LD)PRED(i, k) - PRED(past, k);
        if (TYPE(k) == DATAMUNGE_STATS_ARELLANO_BOND_STRICTLY_EXOGENOUS) TRYA(add_instrument(P, k + 1, 0, 0, d[k + 1]));
      }
      const int64_t key_period = o->collapse ? 0 : period;
      for (size_t h = j; h-- > 0;) {
        const size_t prior = ind[h];
        const uint64_t lag = distance(period, time[prior]);
        if (o->maximum_lag && lag > o->maximum_lag) break;
        if (lag >= o->minimum_outcome_lag) TRYA(add_instrument(P, 0, key_period, lag, response[prior]));
        for (size_t k = 0; k < p; ++k)
          if (TYPE(k) == DATAMUNGE_STATS_ARELLANO_BOND_PREDETERMINED ||
              (TYPE(k) == DATAMUNGE_STATS_ARELLANO_BOND_ENDOGENOUS && lag >= 2))
            TRYA(add_instrument(P, k + 1, key_period, lag, PRED(prior, k)));
      }
      if (P->ninst == inst_begin && !o->time_effects) continue;
      P->istart[e] = inst_begin;
      P->icount[e] = P->ninst - inst_begin;
      ++P->n;
    }
    if (begin != P->n) {
      if (!grow((void**)&P->gbegin, &P->cap_g, P->ngroups + 1, sizeof(size_t)) ||
          !resize((void**)&P->gend, P->cap_g * sizeof(size_t))) {
        st = no_memory();
        goto done;
      }
      P->gbegin[P->ngroups] = begin;
      P->gend[P->ngroups] = P->n;
      ++P->ngroups;
    }
    ub = ue;
  }
#undef TYPE
  if (P->ngroups < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Arellano-Bond: need usable equations from at least two units");
    goto done;
  }
  const size_t n = P->n;
  if (o->time_effects) {
    P->levels = (int64_t*)datamunge_alloc(n * sizeof(int64_t));
    if (!P->levels) {
      st = no_memory();
      goto done;
    }
    for (size_t e = 0; e < n; ++e) {
      /* insertion into the sorted unique list */
      size_t lo = 0, hi = P->nlevels;
      const int64_t t = P->time[e];
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (P->levels[mid] < t) lo = mid + 1;
        else hi = mid;
      }
      if (lo < P->nlevels && P->levels[lo] == t) continue;
      memmove(&P->levels[lo + 1], &P->levels[lo], (P->nlevels - lo) * sizeof(int64_t));
      P->levels[lo] = t;
      ++P->nlevels;
    }
    TRYA(check_storage(n, p + 1 + P->nlevels));
  }
  P->slopes = p + 1 + P->nlevels;
  const size_t S = P->slopes;
  if (o->time_effects) {
    rebuilt = (Inst*)datamunge_alloc((P->ninst + n) * sizeof(Inst));
    if (!rebuilt) {
      st = no_memory();
      goto done;
    }
    size_t w = 0;
    for (size_t e = 0; e < n; ++e) {
      const size_t s0 = P->istart[e], c = P->icount[e];
      memcpy(&rebuilt[w], &P->inst[s0], c * sizeof(Inst));
      P->istart[e] = w;
      w += c;
      /* add_instrument appends to P->inst; place the entry by hand at the rebuilt position. */
      const size_t before = P->ninst;
      TRYA(add_instrument(P, p + 1, P->time[e], 0, 1));
      rebuilt[w++] = P->inst[before];
      P->ninst = before;
      P->icount[e] = c + 1;
    }
    datamunge_free(P->inst);
    P->inst = rebuilt;
    P->ninst = w;
    P->cap_inst = w;
    rebuilt = NULL;
  }
  P->q = P->nkeys;
  const size_t q = P->q;
  if (n <= S) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "Arellano-Bond: too few differenced equations for the requested coefficients");
    goto done;
  }
  TRYA(check_storage(n, S));
  TRYA(check_storage(q, q));
  P->design = zeros(n * S);
  P->design_scale = zeros(S);
  z_scale = zeros(q);
  if (!P->design || !P->design_scale || !z_scale) {
    st = no_memory();
    goto done;
  }
  for (size_t e = 0; e < n; ++e) {
    memcpy(P->design + e * S, P->d0 + e * (p + 1), (p + 1) * sizeof(LD));
    if (o->time_effects) {
      size_t lo = 0, hi = P->nlevels;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (P->levels[mid] < P->time[e]) lo = mid + 1;
        else hi = mid;
      }
      P->design[e * S + p + 1 + lo] = 1;
    }
  }
  LD y_scale = 0;
  for (size_t e = 0; e < n; ++e) {
    y_scale = maxl(y_scale, fabsl(P->response[e]));
    for (size_t j = 0; j < S; ++j) P->design_scale[j] = maxl(P->design_scale[j], fabsl(P->design[e * S + j]));
    for (size_t t = 0; t < P->icount[e]; ++t) {
      const Inst* in = &P->inst[P->istart[e] + t];
      z_scale[in->col] = maxl(z_scale[in->col], fabsl(in->value));
    }
  }
  for (size_t j = 0; j < S; ++j)
    if (P->design_scale[j] == 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Arellano-Bond: a design column has no differenced variation");
      goto done;
    }
  P->response_scale = y_scale > 0 ? y_scale : 1;
  for (size_t e = 0; e < n; ++e) {
    P->response[e] /= P->response_scale;
    for (size_t j = 0; j < S; ++j) P->design[e * S + j] /= P->design_scale[j];
    for (size_t t = 0; t < P->icount[e]; ++t) {
      Inst* in = &P->inst[P->istart[e] + t];
      if (z_scale[in->col] > 0) in->value /= z_scale[in->col];
    }
  }
done:
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(z_scale);
  datamunge_free(rebuilt);
  return st;
}
#undef PRED

/* ------------------------------------------------------------------ GMM */

static void add_sparse_product(LD* M, size_t q, const Inst* a, size_t na, const Inst* b, size_t nb, LD mult) {
  for (size_t s = 0; s < na; ++s)
    for (size_t t = 0; t < nb; ++t) M[a[s].col * q + b[t].col] += mult * (a[s].value * b[t].value);
}

static LD* initial_meat(const Panel* P) {
  const size_t q = P->q;
  LD* M = zeros(q * q);
  if (!M) return NULL;
  for (size_t g = 0; g < P->ngroups; ++g)
    for (size_t i = P->gbegin[g]; i < P->gend[g]; ++i) {
      const Inst* row = P->inst + P->istart[i];
      add_sparse_product(M, q, row, P->icount[i], row, P->icount[i], 2);
      if (i > P->gbegin[g] && distance(P->time[i], P->time[i - 1]) == 1) {
        const Inst* prev = P->inst + P->istart[i - 1];
        add_sparse_product(M, q, row, P->icount[i], prev, P->icount[i - 1], -1);
        add_sparse_product(M, q, prev, P->icount[i - 1], row, P->icount[i], -1);
      }
    }
  return M;
}

/** @brief half (rank x q): square root of the generalized inverse on the positive subspace. */
static datamunge_status weight(const LD* cov, size_t q, LD tolerance, LD** half, size_t* rank) {
  *half = NULL;
  LD* vals = zeros(q);
  LD* vecs = zeros(q * q);
  datamunge_status st = DATAMUNGE_OK;
  if (!vals || !vecs) {
    st = no_memory();
    goto done;
  }
  TRYA(datamunge_linalg_symmetric_eigen_ld(cm(cov, q, q), vals, mm_(vecs, q, q)));
  const LD cutoff = tolerance * maxl(0.0L, vals[0]);
  size_t r = 0;
  while (r < q && !(vals[r] <= cutoff)) ++r;
  *rank = r;
  *half = zeros(r * q);
  if (!*half) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k < r; ++k)
    for (size_t j = 0; j < q; ++j) (*half)[k * q + j] = vecs[j * q + k] / sqrtl(vals[k]);
done:
  datamunge_free(vals);
  datamunge_free(vecs);
  return st;
}

/** @brief One estimation step. */
typedef struct StepFit {
  LD* beta;      /* S */
  LD* gain;      /* S x q */
  LD* bread;     /* S x S */
  LD* residuals; /* n */
  LD* scores;    /* ngroups x q */
} StepFit;

static void step_free(StepFit* f) {
  datamunge_free(f->beta);
  datamunge_free(f->gain);
  datamunge_free(f->bread);
  datamunge_free(f->residuals);
  datamunge_free(f->scores);
  memset(f, 0, sizeof *f);
}

static datamunge_status fit_step(const Panel* P, const LD* half, size_t r, const LD* md, const LD* my, LD tol,
                                 StepFit* fit) {
  const size_t S = P->slopes, q = P->q;
  memset(fit, 0, sizeof *fit);
  if (r < S) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Arellano-Bond: insufficient independent instruments");
  datamunge_status st = DATAMUNGE_OK;
  LD *A = NULL, *U = NULL, *s = NULL, *V = NULL, *inv = NULL, *hy = NULL;
  TRYA(mul(half, r, q, md, S, &A));
  const size_t k = r < S ? r : S;
  U = zeros(r * k);
  s = zeros(k);
  V = zeros(S * k);
  if (!U || !s || !V) {
    st = no_memory();
    goto done;
  }
  datamunge_linalg_SVDInfo info;
  memset(&info, 0, sizeof info);
  TRYA(datamunge_linalg_svd_ld(cm(A, r, S), 0.0L, 60, mm_(U, r, k), s, mm_(V, S, k), &info));
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Arellano-Bond: weighted design factorization failed");
    goto done;
  }
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, r, S, tol) != S) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Arellano-Bond: retained moments do not identify all coefficients");
    goto done;
  }
  inv = zeros(S * r);
  if (!inv) {
    st = no_memory();
    goto done;
  }
  TRYA(datamunge_linalg_SVDDecomposition_pseudo_inverse_ld(cm(U, r, k), s, cm(V, S, k), tol, mm_(inv, S, r)));
  TRYA(mulv(half, r, q, my, &hy));
  fit->beta = zeros(S);
  if (!fit->beta) {
    st = no_memory();
    goto done;
  }
  {
    datamunge_cvec_ld bv = {hy, r, 1};
    datamunge_vec_ld xv = {fit->beta, S, 1};
    TRYA(datamunge_linalg_SVDDecomposition_solve_ld(cm(U, r, k), s, cm(V, S, k), tol, bv, xv));
  }
  TRYA(mul(inv, S, r, half, q, &fit->gain));
  TRYA(mul_bt(inv, S, r, inv, S, &fit->bread));
  fit->residuals = zeros(P->n);
  fit->scores = zeros(P->ngroups * q);
  if (!fit->residuals || !fit->scores) {
    st = no_memory();
    goto done;
  }
  for (size_t g = 0; g < P->ngroups; ++g) {
    LD* score = fit->scores + g * q;
    for (size_t i = P->gbegin[g]; i < P->gend[g]; ++i) {
      fit->residuals[i] = P->response[i] - dot(P->design + i * S, fit->beta, S);
      for (size_t t = 0; t < P->icount[i]; ++t) {
        const Inst* in = &P->inst[P->istart[i] + t];
        score[in->col] += in->value * fit->residuals[i];
      }
    }
  }
done:
  datamunge_free(A);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(inv);
  datamunge_free(hy);
  if (st != DATAMUNGE_OK) step_free(fit);
  return st;
}

static LD* robust_meat(const LD* scores, size_t groups, size_t q) {
  LD* c = zeros(q * q);
  if (!c) return NULL;
  for (size_t g = 0; g < groups; ++g) {
    const LD* sc = scores + g * q;
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j <= i; ++j) c[i * q + j] += sc[i] * sc[j];
  }
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < i; ++j) c[j * q + i] = c[i * q + j];
  return c;
}

/** @brief Windmeijer-corrected second-step covariance (S x S, newly allocated in *out). */
static datamunge_status windmeijer(const Panel* P, const LD* updated, size_t r2, const StepFit* first,
                                   const StepFit* second, const LD* first_cov, const LD* total, LD** out) {
  const size_t S = P->slopes, q = P->q;
  datamunge_status st = DATAMUNGE_OK;
  LD *ut = NULL, *upd_t = NULL, *weighted = NULL, *change = NULL, *dw = NULL, *deriv = NULL, *adj = NULL, *dc = NULL,
     *quad = NULL;
  *out = NULL;
  TRYA(mulv(updated, r2, q, total, &ut));
  TRYA(trans(updated, r2, q, &upd_t));
  TRYA(mulv(upd_t, q, r2, ut, &weighted));
  change = zeros(q * S);
  dw = zeros(S);
  if (!change || !dw) {
    st = no_memory();
    goto done;
  }
  for (size_t g = 0; g < P->ngroups; ++g) {
    const LD* score = first->scores + g * q;
    const LD score_weight = dot(score, weighted, q);
    memset(dw, 0, S * sizeof(LD));
    for (size_t i = P->gbegin[g]; i < P->gend[g]; ++i) {
      const LD* d = P->design + i * S;
      const Inst* row = P->inst + P->istart[i];
      LD iw = 0;
      for (size_t t = 0; t < P->icount[i]; ++t) iw += row[t].value * weighted[row[t].col];
      for (size_t k = 0; k < S; ++k) dw[k] += d[k] * iw;
      for (size_t t = 0; t < P->icount[i]; ++t)
        for (size_t k = 0; k < S; ++k) change[row[t].col * S + k] += row[t].value * d[k] * score_weight;
    }
    for (size_t j = 0; j < q; ++j)
      for (size_t k = 0; k < S; ++k) change[j * S + k] += score[j] * dw[k];
  }
  TRYA(mul(second->gain, S, q, change, S, &deriv));
  TRYA(mul(deriv, S, S, second->bread, S, &adj));
  TRYA(mul(deriv, S, S, first_cov, S, &dc));
  TRYA(mul_bt(dc, S, S, deriv, S, &quad));
  *out = zeros(S * S);
  if (!*out) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < S; ++a)
    for (size_t b = 0; b < S; ++b)
      (*out)[a * S + b] = ((second->bread[a * S + b] + adj[a * S + b]) + adj[b * S + a]) + quad[a * S + b];
done:
  datamunge_free(ut);
  datamunge_free(upd_t);
  datamunge_free(weighted);
  datamunge_free(change);
  datamunge_free(dw);
  datamunge_free(deriv);
  datamunge_free(adj);
  datamunge_free(dc);
  datamunge_free(quad);
  return st;
}

/** @brief Serial moment at one lag. */
typedef struct Moment {
  size_t lag;
  size_t pairs;
  LD* products; /* ngroups */
  LD* ex;       /* S */
} Moment;

static datamunge_status serial_tests(const Panel* P, const StepFit* first, size_t max_lag,
                                     datamunge_stats_ArellanoBondFit* out) {
  if (max_lag == 0) return DATAMUNGE_OK;
  const size_t S = P->slopes, q = P->q, G = P->ngroups;
  datamunge_status st = DATAMUNGE_OK;
  Moment* moments = NULL;
  size_t nm = 0, cap = 0;
  LD *gt = NULL, *sens = NULL;
  for (size_t g = 0; g < G; ++g)
    for (size_t i = P->gbegin[g]; i < P->gend[g]; ++i)
      for (size_t j = i; j-- > P->gbegin[g];) {
        const uint64_t lag = distance(P->time[i], P->time[j]);
        if (lag > max_lag) break;
        size_t lo = 0, hi = nm;
        while (lo < hi) {
          const size_t mid = lo + (hi - lo) / 2;
          if (moments[mid].lag < lag) lo = mid + 1;
          else hi = mid;
        }
        if (!(lo < nm && moments[lo].lag == lag)) {
          if (!grow((void**)&moments, &cap, nm + 1, sizeof(Moment))) {
            st = no_memory();
            goto done;
          }
          memmove(&moments[lo + 1], &moments[lo], (nm - lo) * sizeof(Moment));
          moments[lo].lag = (size_t)lag;
          moments[lo].pairs = 0;
          moments[lo].products = zeros(G);
          moments[lo].ex = zeros(S);
          ++nm;
          if (!moments[lo].products || !moments[lo].ex) {
            st = no_memory();
            goto done;
          }
        }
        Moment* m = &moments[lo];
        ++m->pairs;
        m->products[g] += first->residuals[i] * first->residuals[j];
        for (size_t k = 0; k < S; ++k) m->ex[k] += P->design[i * S + k] * first->residuals[j];
      }
  out->serial_correlation =
      (datamunge_stats_ArellanoBondSerialTest*)datamunge_alloc((nm ? nm : 1) * sizeof(datamunge_stats_ArellanoBondSerialTest));
  if (!out->serial_correlation) {
    st = no_memory();
    goto done;
  }
  TRYA(trans(first->gain, S, q, &gt));
  for (size_t t = 0; t < nm; ++t) {
    const Moment* m = &moments[t];
    datamunge_free(sens);
    sens = NULL;
    TRYA(mulv(gt, q, S, m->ex, &sens));
    LD variance = 0;
    for (size_t g = 0; g < G; ++g) {
      const LD contribution = m->products[g] - dot(sens, first->scores + g * q, q);
      variance += contribution * contribution;
    }
    if (variance > 0) {
      LD total = 0.0L;
      for (size_t g = 0; g < G; ++g) total = total + m->products[g];
      datamunge_stats_ArellanoBondSerialTest* r = &out->serial_correlation[out->serial_count];
      TRYA(output(total / sqrtl(variance), &r->statistic));
      r->lag = m->lag;
      r->pairs = m->pairs;
      TRYA(datamunge_stats_detail_normal_test_p(r->statistic, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r->p_value));
      ++out->serial_count;
    }
  }
done:
  for (size_t t = 0; t < nm; ++t) {
    datamunge_free(moments[t].products);
    datamunge_free(moments[t].ex);
  }
  datamunge_free(moments);
  datamunge_free(gt);
  datamunge_free(sens);
  return st;
}

/* ------------------------------------------------------------------ public */

datamunge_stats_ArellanoBondOptions datamunge_stats_arellano_bond_defaults(void) {
  datamunge_stats_ArellanoBondOptions o = {DATAMUNGE_STATS_ARELLANO_BOND_STEP_ONE, 1, 0, 2, 0, 2, 1e-10, NULL, 0};
  return o;
}

void datamunge_stats_ArellanoBondFit_free(datamunge_stats_ArellanoBondFit* f) {
  if (!f) return;
  datamunge_free(f->coefficients);
  datamunge_free(f->covariance);
  datamunge_free(f->time_levels);
  datamunge_free(f->equation_rows);
  datamunge_free(f->fitted);
  datamunge_free(f->residuals);
  datamunge_free(f->serial_correlation);
  memset(f, 0, sizeof *f);
}

/** @brief Stable merge sort of equation indices by original row. */
static void sort_by_original(size_t* a, size_t* tmp, size_t n, const size_t* orig) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_by_original(a, tmp, h, orig);
  sort_by_original(a + h, tmp, n - h, orig);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = orig[a[j]] < orig[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_stats_fit_arellano_bond(datamunge_cmat_f64 X, const double* response, size_t n,
                                                   const int64_t* unit, size_t unit_count, const int64_t* time,
                                                   size_t time_count, const datamunge_stats_ArellanoBondOptions* o,
                                                   datamunge_stats_ArellanoBondFit* out) {
  memset(out, 0, sizeof *out);
  int bad = n == 0 || n != unit_count || n != time_count || n != X.rows;
  for (size_t i = 0; !bad && i < n; ++i) bad = !isfinite(response[i]);
  for (size_t r = 0; !bad && r < X.rows; ++r)
    for (size_t c = 0; !bad && c < X.cols; ++c)
      bad = !isfinite(X.data[(ptrdiff_t)r * X.row_stride + (ptrdiff_t)c * X.col_stride]);
  if (!bad && o->regressor_type_count && o->regressor_type_count != X.cols) bad = 1;
  for (size_t k = 0; !bad && k < o->regressor_type_count; ++k)
    bad = o->regressor_types[k] < 0 || o->regressor_types[k] > 2;
  if (bad || (o->step != DATAMUNGE_STATS_ARELLANO_BOND_STEP_ONE && o->step != DATAMUNGE_STATS_ARELLANO_BOND_STEP_TWO) ||
      o->minimum_outcome_lag < 2 || (o->maximum_lag && o->maximum_lag < o->minimum_outcome_lag) ||
      !(o->relative_tolerance > 0 && o->relative_tolerance < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Arellano-Bond: invalid inputs or controls");

  Panel P;
  memset(&P, 0, sizeof P);
  StepFit first, second;
  memset(&first, 0, sizeof first);
  memset(&second, 0, sizeof second);
  LD *md = NULL, *my = NULL, *meat0 = NULL, *half = NULL, *meat = NULL, *gm = NULL, *first_cov = NULL, *hm = NULL,
     *m2 = NULL, *h2 = NULL, *updated = NULL, *total = NULL, *wcov = NULL, *wt = NULL;
  size_t *order = NULL, *tmp = NULL;
  datamunge_status st = build_panel(X, response, n, unit, time, o, &P);
  if (st != DATAMUNGE_OK) goto done;
  const size_t S = P.slopes, q = P.q, ne = P.n;
  if (q < S) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Arellano-Bond: too few instrument columns");
    goto done;
  }
  md = zeros(q * S);
  my = zeros(q);
  if (!md || !my) {
    st = no_memory();
    goto done;
  }
  for (size_t e = 0; e < ne; ++e)
    for (size_t t = 0; t < P.icount[e]; ++t) {
      const Inst* in = &P.inst[P.istart[e] + t];
      my[in->col] += in->value * P.response[e];
      for (size_t k = 0; k < S; ++k) md[in->col * S + k] += in->value * P.design[e * S + k];
    }
  const LD tolerance = maxl((LD)o->relative_tolerance, 64.0L * q * LDBL_EPSILON);
  meat0 = initial_meat(&P);
  if (!meat0) {
    st = no_memory();
    goto done;
  }
  size_t r = 0;
  TRYA(weight(meat0, q, tolerance, &half, &r));
  TRYA(fit_step(&P, half, r, md, my, tolerance, &first));
  meat = robust_meat(first.scores, P.ngroups, q);
  if (!meat) {
    st = no_memory();
    goto done;
  }
  TRYA(mul(first.gain, S, q, meat, q, &gm));
  TRYA(mul_bt(gm, S, q, first.gain, S, &first_cov));
  const LD* covariance = first_cov;
  const StepFit* fit = &first;
  out->instrument_rank = r;
  if (o->step == DATAMUNGE_STATS_ARELLANO_BOND_STEP_TWO) {
    TRYA(mul(half, r, q, meat, q, &hm));
    TRYA(mul_bt(hm, r, q, half, r, &m2));
    size_t r2 = 0;
    TRYA(weight(m2, r, tolerance, &h2, &r2));
    if (r2 < r) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "Arellano-Bond: singular second-step weight, reduce the instrument count");
      goto done;
    }
    TRYA(mul(h2, r2, r, half, q, &updated));
    TRYA(fit_step(&P, updated, r2, md, my, tolerance, &second));
    fit = &second;
    out->instrument_rank = r2;
    total = zeros(q);
    if (!total) {
      st = no_memory();
      goto done;
    }
    for (size_t g = 0; g < P.ngroups; ++g)
      for (size_t j = 0; j < q; ++j) total[j] += second.scores[g * q + j];
    TRYA(windmeijer(&P, updated, r2, &first, &second, first_cov, total, &wcov));
    covariance = wcov;
    if (r2 > S) {
      TRYA(mulv(updated, r2, q, total, &wt));
      TRYA(output(dot(wt, wt, r2), &out->hansen_statistic));
      out->hansen_df = r2 - S;
      out->hansen_p_value = datamunge_stats_detail_chi_squared_test_survival(out->hansen_statistic, (double)out->hansen_df);
      out->has_hansen = 1;
    }
  }
  out->units = P.ngroups;
  if (P.nlevels) {
    out->time_levels = (int64_t*)datamunge_alloc(P.nlevels * sizeof(int64_t));
    if (!out->time_levels) {
      st = no_memory();
      goto done;
    }
    memcpy(out->time_levels, P.levels, P.nlevels * sizeof(int64_t));
  }
  out->time_level_count = P.nlevels;
  out->instrument_columns = q;
  TRYA(serial_tests(&P, &first, o->max_serial_order, out));
  out->count = S;
  out->coefficients = (double*)datamunge_calloc(S, sizeof(double));
  out->covariance = (double*)datamunge_calloc(S * S, sizeof(double));
  out->equation_rows = (size_t*)datamunge_alloc(ne * sizeof(size_t));
  out->fitted = (double*)datamunge_alloc(ne * sizeof(double));
  out->residuals = (double*)datamunge_alloc(ne * sizeof(double));
  order = (size_t*)datamunge_alloc(ne * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(ne * sizeof(size_t));
  if (!out->coefficients || !out->covariance || !out->equation_rows || !out->fitted || !out->residuals || !order ||
      !tmp) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < S; ++j) {
    const LD sj = P.response_scale / P.design_scale[j];
    TRYA(output(sj * fit->beta[j], &out->coefficients[j]));
    for (size_t k = 0; k <= j; ++k) {
      const LD sk = P.response_scale / P.design_scale[k];
      double v = 0;
      TRYA(output(sj * sk * midpointl(covariance[j * S + k], covariance[k * S + j]), &v));
      out->covariance[j * S + k] = out->covariance[k * S + j] = v;
    }
  }
  for (size_t e = 0; e < ne; ++e) order[e] = e;
  sort_by_original(order, tmp, ne, P.original);
  for (size_t t = 0; t < ne; ++t) {
    const size_t i = order[t];
    out->equation_rows[t] = P.original[i];
    TRYA(output(P.response_scale * fit->residuals[i], &out->residuals[t]));
    TRYA(output(P.response_scale * (P.response[i] - fit->residuals[i]), &out->fitted[t]));
    out->equation_count = t + 1;
  }
  out->equation_count = ne;
done:
  panel_free(&P);
  step_free(&first);
  step_free(&second);
  LD* bufs[] = {md, my, meat0, half, meat, gm, first_cov, hm, m2, h2, updated, total, wcov, wt};
  for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; ++i) datamunge_free(bufs[i]);
  datamunge_free(order);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) datamunge_stats_ArellanoBondFit_free(out);
  return st;
}
