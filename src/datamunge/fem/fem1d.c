/** @file fem1d.c
 *  @brief P1 interval assembly, named sources and checked-time backward-Euler solves. */
#include <datamunge/fem/fem1d.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_fem_BoundaryCondition1D BC;

static const double kGaussPoints[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
static const double kGaussWeights[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

/** @brief Tridiagonal system rows (lower[0] and upper[n-1] unused). */
typedef struct fem_system {
  double *lower, *diag, *upper, *rhs;
} fem_system;

static void fem_system_free(fem_system* s) {
  datamunge_free(s->lower);
  datamunge_free(s->diag);
  datamunge_free(s->upper);
  datamunge_free(s->rhs);
  memset(s, 0, sizeof *s);
}

static double* fem_zeros(size_t n) {
  if (n > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_calloc(n ? n : 1, sizeof(double));
}

static datamunge_status fem_system_alloc(fem_system* s, size_t n) {
  s->lower = fem_zeros(n);
  s->diag = fem_zeros(n);
  s->upper = fem_zeros(n);
  s->rhs = fem_zeros(n);
  if (!s->lower || !s->diag || !s->upper || !s->rhs) {
    fem_system_free(s);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "FEM1D: out of memory");
  }
  return DATAMUNGE_OK;
}

static datamunge_status fem_check_coefficients(size_t p_size, size_t q_size, size_t ne) {
  if (p_size == 0 || (p_size != 1 && p_size != ne))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D: p must have size 1 (constant) or mesh.num_elements()");
  if (q_size == 0 || (q_size != 1 && q_size != ne))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D: q must have size 1 (constant) or mesh.num_elements()");
  return DATAMUNGE_OK;
}

/** @brief Adds stiffness, reaction mass and Gauss loads of every element to a zeroed system. */
static datamunge_status fem_assemble(fem_system* sys, const double* nodes, size_t ne, const double* p,
                                     size_t p_size, const double* q, size_t q_size,
                                     datamunge_fem_ScalarField1DFn f, void* self) {
  for (size_t e = 0; e < ne; ++e) {
    const double x_l = nodes[e], x_r = nodes[e + 1];
    const double h = x_r - x_l;
    const double p_e = p_size == 1 ? p[0] : p[e];
    const double q_e = q_size == 1 ? q[0] : q[e];
    const double k_diag = p_e / h;
    const double m_diag = q_e * h / 3.0;
    const double m_off = q_e * h / 6.0;
    sys->diag[e] += k_diag + m_diag;
    sys->diag[e + 1] += k_diag + m_diag;
    sys->upper[e] += -k_diag + m_off;
    sys->lower[e + 1] += -k_diag + m_off;
    const double mid = 0.5 * (x_l + x_r);
    const double half = 0.5 * h;
    double f_left = 0.0, f_right = 0.0;
    for (int g = 0; g < 3; ++g) {
      const double x = mid + half * kGaussPoints[g];
      const double w = kGaussWeights[g] * half;
      double fx = 0.0;
      DATAMUNGE_TRY(f(self, x, &fx));
      f_left += w * fx * (x_r - x) / h;
      f_right += w * fx * (x - x_l) / h;
    }
    sys->rhs[e] += f_left;
    sys->rhs[e + 1] += f_right;
  }
  return DATAMUNGE_OK;
}

/** @brief Adds natural terms, then eliminates Dirichlet rows (n >= 1). */
static void fem_apply_bc(fem_system* sys, size_t n, const BC* left, const BC* right) {
  const size_t last = n - 1;
  if (left->type == DATAMUNGE_FEM_BCTYPE_NEUMANN) {
    sys->rhs[0] += left->value;
  } else if (left->type == DATAMUNGE_FEM_BCTYPE_ROBIN) {
    sys->diag[0] += left->robin_coefficient;
    sys->rhs[0] += left->robin_coefficient * left->value;
  }
  if (right->type == DATAMUNGE_FEM_BCTYPE_NEUMANN) {
    sys->rhs[last] += right->value;
  } else if (right->type == DATAMUNGE_FEM_BCTYPE_ROBIN) {
    sys->diag[last] += right->robin_coefficient;
    sys->rhs[last] += right->robin_coefficient * right->value;
  }
  if (left->type == DATAMUNGE_FEM_BCTYPE_DIRICHLET) {
    if (n > 1) {
      sys->rhs[1] -= sys->lower[1] * left->value;
      sys->lower[1] = 0.0;
    }
    sys->diag[0] = 1.0;
    sys->upper[0] = 0.0;
    sys->rhs[0] = left->value;
  }
  if (right->type == DATAMUNGE_FEM_BCTYPE_DIRICHLET) {
    if (n > 1) {
      sys->rhs[last - 1] -= sys->upper[last - 1] * right->value;
      sys->upper[last - 1] = 0.0;
    }
    sys->diag[last] = 1.0;
    sys->lower[last] = 0.0;
    sys->rhs[last] = right->value;
  }
}

/** @brief Thomas elimination in place (destroys diag and rhs) into @p u. */
static void fem_thomas(fem_system* s, size_t n, double* u) {
  for (size_t i = 1; i < n; ++i) {
    const double m = s->lower[i] / s->diag[i - 1];
    s->diag[i] -= m * s->upper[i - 1];
    s->rhs[i] -= m * s->rhs[i - 1];
  }
  u[n - 1] = s->rhs[n - 1] / s->diag[n - 1];
  for (size_t i = n - 1; i-- > 0;) u[i] = (s->rhs[i] - s->upper[i] * u[i + 1]) / s->diag[i];
}

datamunge_status datamunge_fem_fem1d_solve(const double* nodes, size_t n, const double* p, size_t p_size,
                                           const double* q, size_t q_size, datamunge_fem_ScalarField1DFn f,
                                           void* self, const BC* left, const BC* right, double** u) {
  *u = NULL;
  const size_t ne = n ? n - 1 : 0;
  DATAMUNGE_TRY(fem_check_coefficients(p_size, q_size, ne));
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D: mesh must have at least one node");
  fem_system sys = {NULL, NULL, NULL, NULL};
  DATAMUNGE_TRY(fem_system_alloc(&sys, n));
  datamunge_status s = fem_assemble(&sys, nodes, ne, p, p_size, q, q_size, f, self);
  if (s == DATAMUNGE_OK) {
    fem_apply_bc(&sys, n, left, right);
    double* out = fem_zeros(n);
    if (!out) {
      s = datamunge_error(DATAMUNGE_NO_MEMORY, "FEM1D: out of memory");
    } else {
      fem_thomas(&sys, n, out);
      *u = out;
    }
  }
  fem_system_free(&sys);
  return s;
}

/** @brief Validated backward-Euler step count. */
static datamunge_status fem_time_steps(size_t nodes, double end, double dt, size_t* steps) {
  if (nodes < 2 || !isfinite(end) || !isfinite(dt) || end <= 0 || dt <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D transient needs at least two nodes and positive finite times");
  if (dt < 1 && end > DBL_MAX * dt)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FEM1D transient frame ratio exceeds finite range");
  const double c = ceil(end / dt);
  const double count = 1. < c ? c : 1.;
  /* The C++ frame-row vector bound: PTRDIFF_MAX / sizeof(std::vector<double>) (three pointers). */
  const size_t maximum = (size_t)PTRDIFF_MAX / (3 * sizeof(double*));
  if (!isfinite(count) || count >= (double)maximum)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FEM1D transient frame count exceeds vector capacity");
  *steps = (size_t)count;
  if (*steps + 1 > SIZE_MAX / nodes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FEM1D transient total scalar count exceeds index range");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fem_fem1d_solve_transient(const double* nodes, size_t n, const double* p,
                                                     size_t p_size, const double* q, size_t q_size,
                                                     datamunge_fem_ScalarField1DFn f, void* self, const BC* left,
                                                     const BC* right, const double* u0, size_t u0_size,
                                                     double t_end, double dt, double** times, double** u,
                                                     size_t* frames) {
  *times = NULL;
  *u = NULL;
  *frames = 0;
  const size_t ne = n ? n - 1 : 0;
  DATAMUNGE_TRY(fem_check_coefficients(p_size, q_size, ne));
  if (u0_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D::solve_transient: u0 must have one value per mesh node");
  size_t num_steps = 0;
  DATAMUNGE_TRY(fem_time_steps(n, t_end, dt, &num_steps));
  double* ml = fem_zeros(n);
  double* md = fem_zeros(n);
  double* mu = fem_zeros(n);
  double* mdu = fem_zeros(n);
  double* T = fem_zeros(num_steps + 1);
  double* U = (num_steps + 1) > SIZE_MAX / sizeof(double) / n ? NULL : fem_zeros((num_steps + 1) * n);
  fem_system sys = {NULL, NULL, NULL, NULL};
  datamunge_status s = DATAMUNGE_OK;
  size_t count = 0;
  if (!ml || !md || !mu || !mdu || !T || !U) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "FEM1D: out of memory");
    goto done;
  }
  for (size_t e = 0; e < ne; ++e) {
    const double h = nodes[e + 1] - nodes[e];
    md[e] += h / 3.0;
    md[e + 1] += h / 3.0;
    mu[e] += h / 6.0;
    ml[e + 1] += h / 6.0;
  }
  T[0] = 0.0;
  memcpy(U, u0, n * sizeof(double));
  count = 1;
  for (size_t step = 1; step <= num_steps; ++step) {
    const double index = (double)step;
    double t;
    if (step == num_steps || (dt > 1 && index > DBL_MAX / dt)) {
      t = t_end;
    } else {
      const double a = index * dt;
      t = t_end < a ? t_end : a;
    }
    if (!(t > T[count - 1])) {
      s = datamunge_error(DATAMUNGE_OVERFLOW, "FEM1D transient rounded time cannot advance");
      goto done;
    }
    const double actual_dt = t - T[count - 1];
    const double* prev = U + (count - 1) * n;
    if ((s = fem_system_alloc(&sys, n)) != DATAMUNGE_OK) goto done;
    if ((s = fem_assemble(&sys, nodes, ne, p, p_size, q, q_size, f, self)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) {
      sys.diag[i] += md[i] / actual_dt;
      if (i > 0) sys.lower[i] += ml[i] / actual_dt;
      if (i + 1 < n) sys.upper[i] += mu[i] / actual_dt;
    }
    for (size_t i = 0; i < n; ++i) {
      mdu[i] = 0.0;
      mdu[i] += md[i] * prev[i];
      if (i > 0) mdu[i] += ml[i] * prev[i - 1];
      if (i + 1 < n) mdu[i] += mu[i] * prev[i + 1];
    }
    for (size_t i = 0; i < n; ++i) sys.rhs[i] += mdu[i] / actual_dt;
    fem_apply_bc(&sys, n, left, right);
    fem_thomas(&sys, n, U + count * n);
    fem_system_free(&sys);
    T[count++] = t;
    if (t == t_end) break;
  }
done:
  fem_system_free(&sys);
  datamunge_free(ml);
  datamunge_free(md);
  datamunge_free(mu);
  datamunge_free(mdu);
  if (s != DATAMUNGE_OK) {
    datamunge_free(T);
    datamunge_free(U);
    return s;
  }
  *times = T;
  *u = U;
  *frames = count;
  return DATAMUNGE_OK;
}

enum { FEM_ZERO, FEM_CONSTANT, FEM_LINEAR, FEM_POLYNOMIAL, FEM_SINE };

static int fem_name_is(const char* name, size_t size, const char* lit) {
  return strlen(lit) == size && memcmp(name, lit, size) == 0;
}

datamunge_status datamunge_fem_builtin_source1d(const char* name, size_t name_size, const double* params,
                                                size_t count, datamunge_fem_BuiltinSource1D* out) {
  memset(out, 0, sizeof *out);
#define FEM_PARAM(i, d) ((i) < count ? params[i] : (d))
  if (fem_name_is(name, name_size, "zero")) {
    out->kind = FEM_ZERO;
  } else if (fem_name_is(name, name_size, "constant")) {
    out->kind = FEM_CONSTANT;
    out->a = FEM_PARAM(0, 1.0);
  } else if (fem_name_is(name, name_size, "linear")) {
    out->kind = FEM_LINEAR;
    out->a = FEM_PARAM(0, 1.0);
    out->b = FEM_PARAM(1, 0.0);
  } else if (fem_name_is(name, name_size, "polynomial")) {
    out->kind = FEM_POLYNOMIAL;
    out->coeffs = params;
    out->count = count;
  } else if (fem_name_is(name, name_size, "sine")) {
    out->kind = FEM_SINE;
    out->a = FEM_PARAM(0, 1.0);
    out->b = FEM_PARAM(1, 1.0);
    out->c = FEM_PARAM(2, 0.0);
  } else {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM1D: unknown source '%.*s'",
                           (int)(name_size > 4096 ? 4096 : name_size), name);
  }
#undef FEM_PARAM
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fem_builtin_source1d_evaluate(void* self, double x, double* out) {
  const datamunge_fem_BuiltinSource1D* s = (const datamunge_fem_BuiltinSource1D*)self;
  switch (s->kind) {
    case FEM_CONSTANT: *out = s->a; break;
    case FEM_LINEAR: *out = s->a * x + s->b; break;
    case FEM_POLYNOMIAL: {
      double result = 0.0, power = 1.0;
      for (size_t i = 0; i < s->count; ++i) {
        result += s->coeffs[i] * power;
        power *= x;
      }
      *out = result;
      break;
    }
    case FEM_SINE: *out = s->a * sin(s->b * x + s->c); break;
    default: *out = 0.0; break;
  }
  return DATAMUNGE_OK;
}
