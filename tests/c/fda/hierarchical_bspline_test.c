/** @file hierarchical_bspline_test.c
 *  @brief C tests for knot refinement, tensor B-splines, tensor fits and HB / THB splines. */
#include <datamunge/base/alloc.h>
#include <datamunge/fda/hierarchical_bspline.h>
#include "../check.h"

static const double LIN[4] = {0.0, 0.0, 1.0, 1.0}; /* linear, 2 functions on [0, 1] */

static datamunge_fda_BSplineBasisView lin(void) {
  datamunge_fda_BSplineBasisView b = {1, LIN, 4, 2};
  return b;
}

/* Patch factory: attaches a constant 1 patch to every second visited cell. */
static datamunge_status factory(void* user, int cell, const double* lo, const double* hi, size_t dims,
                                datamunge_fda_TensorBSplineView* patch, int* has) {
  int* calls = (int*)user;
  (void)cell;
  (void)lo;
  (void)hi;
  (void)dims;
  static datamunge_fda_BSplineBasisView b;
  static const double k0[2] = {0.0, 1.0};
  static const double one = 1.0;
  static const size_t stride = 1;
  b.degree = 0;
  b.knots = k0;
  b.knot_count = 2;
  b.basis_size = 1;
  *has = (*calls)++ % 2 == 0;
  patch->dims = 1;
  patch->bases = &b;
  patch->strides = &stride;
  patch->coefficients = &one;
  patch->coefficient_count = 1;
  return DATAMUNGE_OK;
}

int main(void) {
  /* ── refinement ── */
  datamunge_fda_BSplineBasisView b = lin();
  CHECK(datamunge_fda_bspline_is_clamped(&b));
  const double half = 0.5;
  datamunge_fda_BSplineRefinement r;
  CHECK_OK(datamunge_fda_refine_basis(&b, &half, 1, &r));
  CHECK(r.knot_count == 5 && r.knots[2] == 0.5 && r.rows == 3 && r.cols == 2 && r.nnz == 4);
  CHECK(r.row_ptr[1] == 1 && r.values[0] == 1.0 && r.values[1] == 0.5 && r.values[2] == 0.5 && r.values[3] == 1.0);
  {
    size_t ri[4], k = 0;
    for (size_t i = 0; i < r.rows; ++i)
      for (size_t e = r.row_ptr[i]; e < r.row_ptr[i + 1]; ++e) ri[k++] = i;
    const double c[2] = {2.0, 4.0};
    double out[3];
    CHECK_OK(datamunge_fda_bspline_refinement_apply(3, 2, ri, r.col_idx, r.values, 4, c, 2, out));
    CHECK(out[0] == 2.0 && out[1] == 3.0 && out[2] == 4.0);
    CHECK_STATUS(datamunge_fda_bspline_refinement_apply(3, 2, ri, r.col_idx, r.values, 4, c, 1, out),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  datamunge_fda_BSplineRefinement_clear(&r);
  const double outside = 1.0;
  CHECK_STATUS(datamunge_fda_refine_basis(&b, &outside, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "refine_basis: inserted knots must lie strictly inside the domain");
  const double twice[2] = {0.5, 0.5};
  CHECK_OK(datamunge_fda_refine_basis(&b, twice, 2, &r)); /* multiplicity 2 = degree + 1 is allowed */
  CHECK(r.rows == 4);
  datamunge_fda_BSplineRefinement_clear(&r);
  const double thrice[3] = {0.5, 0.5, 0.5};
  CHECK_STATUS(datamunge_fda_refine_basis(&b, thrice, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "refine_basis: knot multiplicity would exceed degree + 1");
  CHECK_OK(datamunge_fda_dyadic_refine(&b, &r));
  CHECK(r.rows == 3);
  datamunge_fda_BSplineRefinement_clear(&r);
  const double unclamped_k[4] = {0.0, 0.25, 0.75, 1.0};
  datamunge_fda_BSplineBasisView u = {1, unclamped_k, 4, 2};
  CHECK_STATUS(datamunge_fda_dyadic_refine(&u, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dyadic_refine: basis must be clamped (end knots repeated degree + 1 times)");

  /* ── tensor spline f(x, y) = x + y (bilinear) ── */
  datamunge_fda_BSplineBasisView bases[2] = {lin(), lin()};
  const size_t sizes[2] = {2, 2};
  size_t strides[2];
  const double coef[4] = {0.0, 1.0, 1.0, 2.0};
  CHECK_OK(datamunge_fda_tensor_bspline_check(sizes, 2, 4, strides));
  CHECK(strides[0] == 2 && strides[1] == 1);
  CHECK_STATUS(datamunge_fda_tensor_bspline_check(sizes, 2, 3, strides), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_fda_TensorBSplineView t = {2, bases, strides, coef, 4};
  double v = 0.0;
  const double p[2] = {0.25, 0.5};
  CHECK_OK(datamunge_fda_tensor_bspline_evaluate(&t, p, 2, &v));
  CHECK(v == 0.75);
  const double far[2] = {2.0, -1.0};
  CHECK_OK(datamunge_fda_tensor_bspline_evaluate(&t, far, 2, &v));
  CHECK(v == 1.0); /* clamped to (1, 0) */
  const double nan_p[2] = {NAN, 0.0};
  CHECK_STATUS(datamunge_fda_tensor_bspline_evaluate(&t, nan_p, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TensorBSpline::evaluate: values must be finite");
  CHECK_STATUS(datamunge_fda_tensor_bspline_evaluate_scalar(&t, 0.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  {
    const int idx[2] = {1, 1}, bad[2] = {2, 0};
    size_t f = 0;
    CHECK_OK(datamunge_fda_tensor_bspline_flat_index(&t, idx, 2, &f));
    CHECK(f == 3);
    CHECK_STATUS(datamunge_fda_tensor_bspline_flat_index(&t, bad, 2, &f), DATAMUNGE_OUT_OF_RANGE);
    const double ax[2] = {0.0, 1.0}, ay[3] = {0.0, 0.5, 1.0};
    const double* axes[2] = {ax, ay};
    const size_t asz[2] = {2, 3};
    double grid[6];
    CHECK_OK(datamunge_fda_tensor_bspline_evaluate_grid(&t, axes, asz, 2, grid));
    CHECK(grid[0] == 0.0 && grid[1] == 0.5 && grid[5] == 2.0);
    datamunge_fda_TensorBSpline refined;
    CHECK_OK(datamunge_fda_tensor_bspline_dyadic_refine(&t, &refined));
    CHECK(refined.dims == 2 && refined.coefficient_count == 9 && refined.basis_sizes[0] == 3);
    CHECK(refined.coefficients[4] == 1.0); /* value at (0.5, 0.5) */
    datamunge_fda_TensorBSpline_clear(&refined);
  }

  /* ── penalty: D1^T D1 for 4 coefficients ── */
  {
    const int shape[1] = {4};
    const double lam[1] = {2.0};
    size_t n = 0, nnz = 0, *rr = NULL, *cc = NULL;
    double* vv = NULL;
    CHECK_OK(datamunge_fda_tensor_difference_penalty(shape, 1, lam, 1, 1, &n, &rr, &cc, &vv, &nnz));
    CHECK(n == 4 && nnz == 10);
    double diag = 0.0;
    for (size_t i = 0; i < nnz; ++i)
      if (rr[i] == cc[i]) diag += vv[i];
    CHECK(diag == 12.0); /* 2 * (1 + 2 + 2 + 1) */
    datamunge_free(rr);
    datamunge_free(cc);
    datamunge_free(vv);
    const int small[1] = {1};
    CHECK_STATUS(datamunge_fda_tensor_difference_penalty(small, 1, lam, 1, 1, &n, &rr, &cc, &vv, &nnz),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "difference penalty: each penalized axis needs more than order coefficients");
  }

  /* ── fits recover x + y exactly (Cholesky and CG) ── */
  {
    double xy[9][2];
    const double* rows[9];
    double y[9];
    for (int i = 0; i < 9; ++i) {
      xy[i][0] = (i % 3) * 0.5;
      xy[i][1] = (i / 3) * 0.5;
      rows[i] = xy[i];
      y[i] = xy[i][0] + xy[i][1];
    }
    datamunge_fda_PointList pl = {rows, NULL, 9};
    datamunge_fda_SplineSolveOptions o = datamunge_fda_spline_solve_options_default();
    double* c = NULL;
    size_t n = 0;
    CHECK_OK(datamunge_fda_fit_tensor_bspline(bases, 2, pl, y, 9, &o, &c, &n));
    CHECK(n == 4);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(c[i], coef[i], 1e-12);
    datamunge_free(c);
    o.method = DATAMUNGE_FDA_SPLINE_SOLVER_CONJUGATE_GRADIENT;
    const double lam[2] = {0.0, 0.0};
    CHECK_OK(datamunge_fda_fit_tensor_pspline(bases, 2, pl, y, 9, lam, 2, 1, &o, &c, &n));
    for (int i = 0; i < 4; ++i) CHECK_NEAR(c[i], coef[i], 1e-10);
    datamunge_free(c);
    CHECK_STATUS(datamunge_fda_fit_tensor_bspline(bases, 2, pl, y, 8, &o, &c, &n), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "fit_tensor_bspline: points and values must have the same length");
    datamunge_fda_PointList one = {rows, NULL, 1};
    o.method = DATAMUNGE_FDA_SPLINE_SOLVER_CHOLESKY;
    CHECK_STATUS(datamunge_fda_fit_tensor_bspline(bases, 2, one, y, 1, &o, &c, &n), DATAMUNGE_RUNTIME_ERROR);
  }

  /* ── HB ── */
  {
    const double lo[2] = {0.0, 0.0}, hi[2] = {2.0, 2.0};
    datamunge_fda_HierarchicalBSpline* h = NULL;
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_create(lo, 2, lo, 2, &h), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "hierarchical spline: domain bounds must be finite with min < max");
    CHECK_OK(datamunge_fda_HierarchicalBSpline_create(lo, 2, hi, 2, &h));
    CHECK(datamunge_fda_HierarchicalBSpline_dimensions(h) == 2 && datamunge_fda_HierarchicalBSpline_cell_count(h) == 1);
    CHECK_OK(datamunge_fda_HierarchicalBSpline_set_spline(h, 0, &t)); /* root: local u + v */
    int c = -1;
    CHECK_OK(datamunge_fda_HierarchicalBSpline_refine(h, 0, 3, &t, &c)); /* upper-right quadrant */
    CHECK(c == 1);
    const double q[2] = {1.5, 1.5};
    CHECK_OK(datamunge_fda_HierarchicalBSpline_evaluate(h, q, 2, &v));
    CHECK(v == 1.5 + 1.0); /* root (0.75 + 0.75) + child (0.5 + 0.5) */
    int cell = -1;
    CHECK_OK(datamunge_fda_HierarchicalBSpline_locate(h, q, 2, &cell));
    CHECK(cell == 1);
    double cmin[2];
    CHECK_OK(datamunge_fda_HierarchicalBSpline_cell_box(h, 1, cmin, NULL));
    CHECK(cmin[0] == 1.0 && cmin[1] == 1.0);
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_child(h, 0, 4, &c), DATAMUNGE_OUT_OF_RANGE);
    CHECK_STR(datamunge_last_error(), "hierarchical spline: child slot out of range");
    const double out_p[2] = {3.0, 0.0};
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_evaluate(h, out_p, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_fda_TensorBSplineView one_d = {1, bases, strides + 1, coef, 2};
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_set_spline(h, 0, &one_d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "HierarchicalBSpline: patch dimension does not match the hierarchy");
    int calls = 0;
    const double rlo[2] = {0.0, 0.0}, rhi[2] = {0.5, 0.5};
    CHECK_OK(datamunge_fda_HierarchicalBSpline_refine_region(h, rlo, 2, rhi, 2, 2, NULL, NULL));
    CHECK(datamunge_fda_HierarchicalBSpline_cell_count(h) == 4);
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_refine_region(h, rlo, 2, rhi, 2, 3, factory, &calls),
                 DATAMUNGE_INVALID_ARGUMENT); /* the factory's 1-D patch is rejected */
    CHECK(calls == 1);
    datamunge_fda_HierarchicalBSpline* copy = NULL;
    CHECK_OK(datamunge_fda_HierarchicalBSpline_clone(h, &copy));
    double v2 = 0.0;
    CHECK_OK(datamunge_fda_HierarchicalBSpline_evaluate(copy, q, 2, &v2));
    CHECK(v2 == 2.5);
    /* fit_cell on a fresh child: residual of a constant 3 is recovered */
    CHECK_OK(datamunge_fda_HierarchicalBSpline_clear_spline(copy, 1));
    double pts[16][2], ys[16];
    const double* prow[16];
    for (int i = 0; i < 16; ++i) {
      pts[i][0] = 1.0 + (i % 4) / 3.0;
      pts[i][1] = 1.0 + (i / 4) / 3.0;
      prow[i] = pts[i];
      double root = 0.0;
      const double uv[2] = {pts[i][0] / 2.0, pts[i][1] / 2.0};
      datamunge_fda_tensor_bspline_evaluate(&t, uv, 2, &root);
      ys[i] = root + 3.0;
    }
    datamunge_fda_PointList hp = {prow, NULL, 16};
    CHECK_OK(datamunge_fda_HierarchicalBSpline_fit_cell(copy, 1, bases, 2, hp, ys, 16, NULL, 0, 0, NULL));
    CHECK_OK(datamunge_fda_HierarchicalBSpline_evaluate(copy, q, 2, &v2));
    CHECK_NEAR(v2, 1.5 + 3.0, 1e-12);
    CHECK_STATUS(datamunge_fda_HierarchicalBSpline_fit_cell(copy, 1, bases, 2, hp, ys, 16, NULL, 0, 0, NULL),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(),
              "HierarchicalBSpline::fit_cell: cell already has a patch; clear_spline() first to refit");
    datamunge_fda_HierarchicalBSpline_free(copy);
    datamunge_fda_HierarchicalBSpline_free(h);
    datamunge_fda_HierarchicalBSpline_free(NULL);
  }

  /* ── THB over a quadratic 1-D base ── */
  {
    static const double k2[7] = {0, 0, 0, 0.5, 1, 1, 1};
    datamunge_fda_BSplineBasisView q2 = {2, k2, 7, 4};
    const size_t st1 = 1;
    double net0[4] = {0.0, 0.25, 0.75, 1.0}; /* f(x) = x */
    datamunge_fda_TensorBSplineView base = {1, &q2, &st1, net0, 4};
    datamunge_fda_TruncatedHierarchicalBSpline* s = NULL;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_create(&base, &s));
    int c = -1;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_refine(s, 0, 1, &c)); /* refine [0.5, 1] */
    CHECK(c == 1 && datamunge_fda_TruncatedHierarchicalBSpline_level_count(s) == 2);
    const size_t n1 = datamunge_fda_TruncatedHierarchicalBSpline_level_size(s, 1);
    CHECK(n1 == 6);
    double net1[6];
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_refine_net(s, 0, net0, net1));
    double* nets[2] = {net0, net1};
    for (int i = 0; i <= 10; ++i) {
      const double x = i / 10.0;
      CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(s, (const double* const*)nets, 2, &x, 1, &v));
      CHECK_NEAR(v, x, 1e-14);
    }
    /* truncated basis is a partition of unity */
    for (int i = 0; i <= 8; ++i) {
      const double x = i / 8.0;
      double sum = 0.0;
      for (int l = 0; l < 2; ++l) {
        size_t* fl = NULL;
        size_t cnt = 0;
        CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_active_flats(s, l, &fl, &cnt));
        for (size_t a = 0; a < cnt; ++a) {
          int idx = 0;
          datamunge_fda_TruncatedHierarchicalBSpline_unflat(s, l, fl[a], &idx);
          double w = 0.0;
          CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_truncated_basis(s, l, &idx, 1, &x, 1, &w));
          sum += w;
        }
        datamunge_free(fl);
      }
      CHECK_NEAR(sum, 1.0, 1e-14);
    }
    size_t bsz = 0;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_basis_size(s, &bsz));
    CHECK(bsz > 4);
    const int inactive = 3;
    int act = 1;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_is_active(s, 0, &inactive, 1, &act));
    CHECK(act == 0); /* support [0.5, 1] lies in the refined region */
    CHECK_STATUS(datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(s, nets, 2, 0, &inactive, 1, 2.0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(),
              "TruncatedHierarchicalBSpline::set_coefficient: function is not active at this level");
    const int first = 0;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(s, nets, 2, 0, &first, 1, 1.0));
    const double x0 = 0.0;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(s, (const double* const*)nets, 2, &x0, 1, &v));
    CHECK(v == 1.0);
    /* a global fit reproduces f(x) = x^2 (quadratic, so exactly) */
    double xs[30], ys[30];
    const double* rows[30];
    for (int i = 0; i < 30; ++i) {
      xs[i] = i / 29.0;
      ys[i] = xs[i] * xs[i];
      rows[i] = &xs[i];
    }
    datamunge_fda_PointList pl = {rows, NULL, 30};
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_fit(s, nets, 2, pl, ys, 30, NULL, 0, 0, NULL));
    const double xm = 0.8;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(s, (const double* const*)nets, 2, &xm, 1, &v));
    CHECK_NEAR(v, 0.64, 1e-12);
    datamunge_fda_TruncatedHierarchicalBSpline* copy = NULL;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_clone(s, &copy));
    CHECK(datamunge_fda_TruncatedHierarchicalBSpline_cell_count(copy) == 2);
    const double rlo = 0.0, rhi = 0.2;
    CHECK_OK(datamunge_fda_TruncatedHierarchicalBSpline_refine_region(copy, &rlo, 1, &rhi, 1, 3));
    CHECK(datamunge_fda_TruncatedHierarchicalBSpline_level_count(copy) == 4);
    CHECK(datamunge_fda_TruncatedHierarchicalBSpline_level_count(s) == 2);
    CHECK_STATUS(datamunge_fda_TruncatedHierarchicalBSpline_fit_level(s, nets, 2, 5, pl, ys, 30, NULL, 0, 0, NULL),
                 DATAMUNGE_OUT_OF_RANGE);
    CHECK_STR(datamunge_last_error(), "TruncatedHierarchicalBSpline: level out of range");
    CHECK_STATUS(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(s, (const double* const*)nets, 1, &xm, 1, &v),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_fda_TruncatedHierarchicalBSpline_free(copy);
    datamunge_fda_TruncatedHierarchicalBSpline_free(s);

    datamunge_fda_BSplineBasisView ub = {1, unclamped_k, 4, 2};
    datamunge_fda_TensorBSplineView ubase = {1, &ub, &st1, net0, 2};
    CHECK_STATUS(datamunge_fda_TruncatedHierarchicalBSpline_create(&ubase, &s), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(),
              "TruncatedHierarchicalBSpline: basis must be clamped (end knots repeated degree + 1 times)");
  }
  return check_finish();
}
