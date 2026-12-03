/** @file fem2d.c
 *  @brief P1 assembly, Dirichlet elimination and CG solve for the 2D Poisson equation (see
 *         fem2d.h). */
#include <datamunge/fem/fem2d.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/solvers.h>
#include <datamunge/linalg/sparse.h>

#include <math.h>
#include <string.h>

/** @brief Per-triangle P1 shape-function gradients (constant over the face) and its area:
 *         b_i = (y_j - y_k) / (2A), c_i = (x_k - x_j) / (2A) for counterclockwise vertices. */
typedef struct TriangleGeometry {
  double b[3]; /**< x-derivatives. */
  double c[3]; /**< y-derivatives. */
  double area; /**< Signed area. */
} TriangleGeometry;

/** @brief The gradients and area of face (p0, p1, p2). */
static TriangleGeometry triangle_geometry(datamunge_geometry_Point2D p0, datamunge_geometry_Point2D p1,
                                          datamunge_geometry_Point2D p2) {
  const double two_area = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
  TriangleGeometry g;
  g.area = 0.5 * two_area;
  g.b[0] = (p1.y - p2.y) / two_area;
  g.b[1] = (p2.y - p0.y) / two_area;
  g.b[2] = (p0.y - p1.y) / two_area;
  g.c[0] = (p2.x - p1.x) / two_area;
  g.c[1] = (p0.x - p2.x) / two_area;
  g.c[2] = (p1.x - p0.x) / two_area;
  return g;
}

/** @brief The CSR matrix the CG operator multiplies by. */
typedef struct CsrOperator {
  datamunge_linalg_SparseCSR_f64 a; /**< System matrix. */
} CsrOperator;

/** @brief y = A x for the CG solver. */
static datamunge_status apply_csr(const double* x, double* y, size_t n, void* userdata) {
  (void)n;
  datamunge_linalg_SparseCSR_spmv_f64(((const CsrOperator*)userdata)->a, x, y);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fem_fem2d_solve(const datamunge_geometry_Point2D* nodes, size_t node_count,
                                           const datamunge_geometry_Triangle* triangles, size_t triangle_count,
                                           double k, datamunge_fem_ScalarField2DFn f, void* self,
                                           const int* dirichlet_nodes, size_t dirichlet_count,
                                           const double* dirichlet_values, size_t value_count, double** u) {
  const size_t n = node_count;
  unsigned char* is_dirichlet = NULL;
  double *dirichlet_value = NULL, *load = NULL, *vals = NULL, *x = NULL, *a_vals = NULL;
  size_t *rows = NULL, *cols = NULL, *a_rows = NULL, *a_cols = NULL, *row_ptr = NULL;
  size_t entries = 0, nnz = 0;
  datamunge_status st = DATAMUNGE_OK;
  *u = NULL;
  if (dirichlet_count != value_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "FEM2D::solve: dirichlet_nodes and dirichlet_values must have the same size");
  is_dirichlet = (unsigned char*)datamunge_calloc(n ? n : 1, 1);
  dirichlet_value = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  if (!is_dirichlet || !dirichlet_value) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "FEM2D::solve: out of memory");
    goto done;
  }
  for (size_t i = 0; i < dirichlet_count; ++i) {
    const int node = dirichlet_nodes[i];
    if (node < 0 || (size_t)node >= n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM2D::solve: dirichlet_nodes contains an out-of-range index");
      goto done;
    }
    is_dirichlet[node] = 1;
    dirichlet_value[node] = dirichlet_values[i];
  }
  if (dirichlet_count >= n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM2D::solve: at least one node must be free (unconstrained)");
    goto done;
  }

  /* Full stiffness triplets and the dense load vector, before boundary elimination. */
  {
    const size_t cap = 9 * triangle_count;
    rows = (size_t*)datamunge_alloc((cap ? cap : 1) * sizeof(size_t));
    cols = (size_t*)datamunge_alloc((cap ? cap : 1) * sizeof(size_t));
    vals = (double*)datamunge_alloc((cap ? cap : 1) * sizeof(double));
    load = (double*)datamunge_calloc(n, sizeof(double));
    if (!rows || !cols || !vals || !load) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "FEM2D::solve: out of memory");
      goto done;
    }
  }
  for (size_t t = 0; t < triangle_count; ++t) {
    const size_t v[3] = {triangles[t].a, triangles[t].b, triangles[t].c};
    const datamunge_geometry_Point2D p0 = nodes[v[0]], p1 = nodes[v[1]], p2 = nodes[v[2]];
    const TriangleGeometry geom = triangle_geometry(p0, p1, p2);
    double f01, f02, f12;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        rows[entries] = v[i];
        cols[entries] = v[j];
        vals[entries] = k * geom.area * (geom.b[i] * geom.b[j] + geom.c[i] * geom.c[j]);
        ++entries;
      }
    /* Edge-midpoint quadrature: F_i += (area / 6) (f at the two midpoints touching vertex i). */
    st = f(self, (p0.x + p1.x) / 2.0, (p0.y + p1.y) / 2.0, &f01);
    if (st != DATAMUNGE_OK) goto done;
    st = f(self, (p0.x + p2.x) / 2.0, (p0.y + p2.y) / 2.0, &f02);
    if (st != DATAMUNGE_OK) goto done;
    st = f(self, (p1.x + p2.x) / 2.0, (p1.y + p2.y) / 2.0, &f12);
    if (st != DATAMUNGE_OK) goto done;
    load[v[0]] += (geom.area / 6.0) * (f01 + f02);
    load[v[1]] += (geom.area / 6.0) * (f01 + f12);
    load[v[2]] += (geom.area / 6.0) * (f02 + f12);
  }

  /* Dirichlet elimination: drop constrained rows, fold constrained columns into the load, then
   * an identity row per constrained node (keeps the reduced system symmetric positive definite). */
  a_rows = (size_t*)datamunge_alloc((entries + n) * sizeof(size_t));
  a_cols = (size_t*)datamunge_alloc((entries + n) * sizeof(size_t));
  a_vals = (double*)datamunge_alloc((entries + n) * sizeof(double));
  row_ptr = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  x = (double*)datamunge_calloc(n, sizeof(double));
  if (!a_rows || !a_cols || !a_vals || !row_ptr || !x) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "FEM2D::solve: out of memory");
    goto done;
  }
  for (size_t idx = 0; idx < entries; ++idx) {
    const size_t r = rows[idx], c = cols[idx];
    if (is_dirichlet[r]) continue;
    if (is_dirichlet[c]) {
      load[r] -= vals[idx] * dirichlet_value[c];
      continue;
    }
    a_rows[nnz] = r;
    a_cols[nnz] = c;
    a_vals[nnz] = vals[idx];
    ++nnz;
  }
  for (size_t i = 0; i < n; ++i)
    if (is_dirichlet[i]) {
      a_rows[nnz] = i;
      a_cols[nnz] = i;
      a_vals[nnz] = 1.0;
      ++nnz;
      load[i] = dirichlet_value[i];
    }
  if (nnz != 0) {
    size_t kept = 0;
    st = datamunge_linalg_coo_compress_f64(a_rows, a_cols, a_vals, nnz, &kept);
    if (st != DATAMUNGE_OK) goto done;
    nnz = kept;
  }
  datamunge_linalg_csr_row_ptr_from_coo(a_rows, nnz, n, row_ptr);
  {
    CsrOperator op;
    datamunge_linalg_SolverOptions opts;
    datamunge_linalg_SolverResult_f64 result;
    op.a.rows = n;
    op.a.cols = n;
    op.a.nnz = nnz;
    op.a.row_ptr = row_ptr;
    op.a.col_idx = a_cols;
    op.a.values = a_vals;
    opts.tol = 1e-8;
    opts.max_iter = 0;
    st = datamunge_linalg_cg_f64(apply_csr, &op, load, n, x, opts, &result);
    if (st != DATAMUNGE_OK) goto done;
  }
  *u = x;
  x = NULL;
done:
  datamunge_free(is_dirichlet);
  datamunge_free(dirichlet_value);
  datamunge_free(load);
  datamunge_free(rows);
  datamunge_free(cols);
  datamunge_free(vals);
  datamunge_free(a_rows);
  datamunge_free(a_cols);
  datamunge_free(a_vals);
  datamunge_free(row_ptr);
  datamunge_free(x);
  return st;
}

/** @brief Built-in source kinds. */
enum { SOURCE_ZERO = 0, SOURCE_CONSTANT = 1, SOURCE_SINE = 2 };

/** @brief params[index], or @p fallback past the end. */
static double param_or_default(const double* params, size_t count, size_t index, double fallback) {
  return index < count ? params[index] : fallback;
}

/** @brief Whether the @p size bytes at @p name equal the NUL-terminated @p literal. */
static int name_is(const char* name, size_t size, const char* literal) {
  return strlen(literal) == size && memcmp(name, literal, size) == 0;
}

datamunge_status datamunge_fem_builtin_source2d(const char* name, size_t name_size, const double* params,
                                                size_t count, datamunge_fem_BuiltinSource2D* out) {
  memset(out, 0, sizeof *out);
  if (name_is(name, name_size, "zero")) {
    out->kind = SOURCE_ZERO;
    return DATAMUNGE_OK;
  }
  if (name_is(name, name_size, "constant")) {
    out->kind = SOURCE_CONSTANT;
    out->a = param_or_default(params, count, 0, 1.0);
    return DATAMUNGE_OK;
  }
  if (name_is(name, name_size, "sine")) {
    out->kind = SOURCE_SINE;
    out->a = param_or_default(params, count, 0, 1.0);
    out->b = param_or_default(params, count, 1, 1.0);
    out->c = param_or_default(params, count, 2, 1.0);
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FEM2D::solve_builtin: unknown source '%.*s'", (int)name_size,
                         name);
}

datamunge_status datamunge_fem_builtin_source2d_evaluate(void* self, double x, double y, double* out) {
  const datamunge_fem_BuiltinSource2D* s = (const datamunge_fem_BuiltinSource2D*)self;
  switch (s->kind) {
    case SOURCE_CONSTANT: *out = s->a; break;
    case SOURCE_SINE: *out = s->a * sin(s->b * x) * sin(s->c * y); break;
    default: *out = 0.0; break;
  }
  return DATAMUNGE_OK;
}
