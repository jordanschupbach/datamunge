/** @file lbfgs.c
 *  @brief L-BFGS two-loop recursion and weak-Wolfe bisection line search (C port of the
 *         former lbfgs.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/lbfgs.h>

#include <math.h>
#include <string.h>

datamunge_optim_LBFGSOptions datamunge_optim_LBFGSOptions_default(void) {
  datamunge_optim_LBFGSOptions o;
  o.max_iterations = 500;
  o.tolerance = 1e-8;
  o.history_size = 10;
  o.armijo_c1 = 1e-4;
  o.wolfe_c2 = 0.9;
  o.max_line_search_trials = 50;
  return o;
}

/** @brief Copies the first @p n gradient entries at @p x (at least @p n required) and returns
 *         the sum of squares of every returned entry, as the C++ norm loop summed them. */
static datamunge_status gradient_sq(const datamunge_optim_DifferentiableFunction* f, const double* x, size_t n,
                                    double* out, double* sq) {
  const double* g = NULL;
  size_t size = 0, j;
  double s = 0.0;
  DATAMUNGE_TRY(datamunge_optim_call_vector(f->gradient, f->self, x, n, "DifferentiableFunction::gradient", &g, &size));
  for (j = 0; j < size; ++j) s += g[j] * g[j];
  if (n) memcpy(out, g, n * sizeof(double));
  *sq = s;
  return DATAMUNGE_OK;
}

/** @brief Curvature-pair history: a ring of up to `limit` (s, y, rho) entries, oldest first.
 *  Storage grows on demand (doubling) until it holds `limit` pairs. */
typedef struct History {
  double* s;     /**< cap rows of n. */
  double* y;     /**< cap rows of n. */
  double* rho;   /**< cap entries. */
  double* alpha; /**< cap entries (two-loop scratch). */
  size_t cap, count, start, n;
} History;

static size_t slot(const History* h, size_t idx) {
  size_t k = h->start + idx;
  return k >= h->count ? k - h->count : k;
}

static datamunge_status history_push(History* h, size_t limit, const double* s, const double* y, double rho) {
  size_t at;
  if (h->count >= limit) { /* evict the oldest pair: its slot becomes the newest */
    at = h->start;
    h->start = h->start + 1 == h->count ? 0 : h->start + 1;
  } else {
    if (h->count == h->cap) {
      size_t cap = h->cap ? 2 * h->cap : 4;
      double *ns, *ny, *nr, *na;
      if (cap > limit) cap = limit;
      if (h->n && cap > (size_t)-1 / sizeof(double) / h->n)
        return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
      ns = (double*)datamunge_realloc(h->s, (cap * h->n + 1) * sizeof(double));
      if (!ns) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
      h->s = ns;
      ny = (double*)datamunge_realloc(h->y, (cap * h->n + 1) * sizeof(double));
      if (!ny) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
      h->y = ny;
      nr = (double*)datamunge_realloc(h->rho, cap * sizeof(double));
      if (!nr) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
      h->rho = nr;
      na = (double*)datamunge_realloc(h->alpha, cap * sizeof(double));
      if (!na) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
      h->alpha = na;
      h->cap = cap;
    }
    at = h->count++; /* start is 0 until the ring is full */
  }
  if (h->n) {
    memcpy(h->s + at * h->n, s, h->n * sizeof(double));
    memcpy(h->y + at * h->n, y, h->n * sizeof(double));
  }
  h->rho[at] = rho;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LBFGS_optimize(const datamunge_optim_LBFGSOptions* options,
                                                const datamunge_optim_DifferentiableFunction* function, double* coordinates,
                                                size_t n, double* value) {
  const datamunge_optim_LBFGSOptions o = *options;
  History h = {NULL, NULL, NULL, NULL, 0, 0, 0, 0};
  double *grad, *q, *r, *direction, *new_coords, *s, *y, *new_grad;
  double result = 0.0, grad_sq = 0.0, new_grad_sq = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t iter, j, idx;
  h.n = n;
  if (n > (size_t)-1 / sizeof(double) / 8 - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
  grad = (double*)datamunge_alloc((8 * n + 1) * sizeof(double));
  if (!grad) return datamunge_error(DATAMUNGE_NO_MEMORY, "LBFGS: out of memory");
  q = grad + n;
  r = q + n;
  direction = r + n;
  new_coords = direction + n;
  s = new_coords + n;
  y = s + n;
  new_grad = y + n;
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  if ((st = gradient_sq(function, coordinates, n, grad, &grad_sq)) != DATAMUNGE_OK) goto done;
  for (j = 0; j < n; ++j) new_grad[j] = 0.0;

  for (iter = 0; iter < o.max_iterations; ++iter) {
    double grad_norm_sq = grad_sq, gamma = 1.0, dir_dot_grad = 0.0, lo = 0.0, hi = INFINITY, t = 1.0;
    double new_value = result, sy;
    size_t m, trial;
    int found = 0, converged;
    if (sqrt(grad_norm_sq) < o.tolerance) break;

    /* Two-loop recursion: direction = -H_k * grad from the stored pairs. */
    if (n) memcpy(q, grad, n * sizeof(double));
    m = h.count;
    for (idx = m; idx-- > 0;) {
      const size_t k = slot(&h, idx);
      const double* sk = h.s + k * n;
      const double* yk = h.y + k * n;
      double dot = 0.0;
      for (j = 0; j < n; ++j) dot += sk[j] * q[j];
      h.alpha[idx] = h.rho[k] * dot;
      for (j = 0; j < n; ++j) q[j] -= h.alpha[idx] * yk[j];
    }
    if (m > 0) {
      const size_t k = slot(&h, m - 1);
      const double* sk = h.s + k * n;
      const double* yk = h.y + k * n;
      double syl = 0.0, yy = 0.0;
      for (j = 0; j < n; ++j) {
        syl += sk[j] * yk[j];
        yy += yk[j] * yk[j];
      }
      if (yy > 0.0) gamma = syl / yy;
    }
    for (j = 0; j < n; ++j) r[j] = gamma * q[j];
    for (idx = 0; idx < m; ++idx) {
      const size_t k = slot(&h, idx);
      const double* sk = h.s + k * n;
      const double* yk = h.y + k * n;
      double dot = 0.0, beta;
      for (j = 0; j < n; ++j) dot += yk[j] * r[j];
      beta = h.rho[k] * dot;
      for (j = 0; j < n; ++j) r[j] += sk[j] * (h.alpha[idx] - beta);
    }
    for (j = 0; j < n; ++j) direction[j] = -r[j];
    for (j = 0; j < n; ++j) dir_dot_grad += direction[j] * grad[j];
    if (dir_dot_grad > 0.0) { /* numerical issue: fall back to steepest descent */
      for (j = 0; j < n; ++j) direction[j] = -grad[j];
      dir_dot_grad = -grad_norm_sq;
    }

    /* Weak-Wolfe line search via bisection of [lo, hi]. */
    for (trial = 0; trial < o.max_line_search_trials; ++trial) {
      double new_dir_dot_grad = 0.0;
      for (j = 0; j < n; ++j) new_coords[j] = coordinates[j] + t * direction[j];
      if ((st = function->evaluate(function->self, new_coords, n, &new_value)) != DATAMUNGE_OK) goto done;
      if (new_value > result + o.armijo_c1 * t * dir_dot_grad) {
        hi = t;
        t = 0.5 * (lo + hi);
        continue;
      }
      if ((st = gradient_sq(function, new_coords, n, new_grad, &new_grad_sq)) != DATAMUNGE_OK) goto done;
      for (j = 0; j < n; ++j) new_dir_dot_grad += direction[j] * new_grad[j];
      if (new_dir_dot_grad < o.wolfe_c2 * dir_dot_grad) {
        lo = t;
        t = isinf(hi) ? 2.0 * lo : 0.5 * (lo + hi);
        continue;
      }
      found = 1;
      break;
    }
    if (!found) {
      if (lo == 0.0) break; /* never found even an Armijo-improving step; give up */
      t = lo;
      for (j = 0; j < n; ++j) new_coords[j] = coordinates[j] + t * direction[j];
      if ((st = function->evaluate(function->self, new_coords, n, &new_value)) != DATAMUNGE_OK) goto done;
      if ((st = gradient_sq(function, new_coords, n, new_grad, &new_grad_sq)) != DATAMUNGE_OK) goto done;
    }

    sy = 0.0;
    for (j = 0; j < n; ++j) {
      s[j] = new_coords[j] - coordinates[j];
      y[j] = new_grad[j] - grad[j];
      sy += s[j] * y[j];
    }
    if (sy > 1e-12 && o.history_size > 0) { /* curvature condition; skip the update otherwise */
      if ((st = history_push(&h, o.history_size, s, y, 1.0 / sy)) != DATAMUNGE_OK) goto done;
    }

    converged = fabs(new_value - result) < o.tolerance;
    if (n) {
      memcpy(coordinates, new_coords, n * sizeof(double));
      memcpy(grad, new_grad, n * sizeof(double));
    }
    grad_sq = new_grad_sq;
    result = new_value;
    if (converged) break;
  }
  *value = result;
done:
  datamunge_free(grad);
  datamunge_free(h.s);
  datamunge_free(h.y);
  datamunge_free(h.rho);
  datamunge_free(h.alpha);
  return st;
}
