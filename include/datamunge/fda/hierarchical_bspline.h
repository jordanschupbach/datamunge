/** @file hierarchical_bspline.h
 *  @brief Coefficient-carrying tensor B-splines, knot refinement (Oslo algorithm), tensor P-spline
 *         fits, and adaptive hierarchical (HB) and truncated hierarchical (THB) B-splines.
 *
 *  C++: datamunge/fda/hierarchical_bspline.hpp wraps this API (datamunge::fda::BSplineRefinement,
 *  TensorBSpline, tensor_difference_penalty(), fit_tensor_bspline(), fit_tensor_pspline(),
 *  HierarchicalBSpline, TruncatedHierarchicalBSpline).
 *
 *  Conventions: points and cell corners have one coordinate per dimension; multi-indices are
 *  `int` arrays of one entry per dimension; coefficient nets are row-major (axis 0 slowest).
 *  Hierarchy cells are integer ids: the root is cell 0 and a child slot is a bit mask whose bit
 *  k selects the upper half of axis k (so a cell has 2^d child slots; at most 20 dimensions).
 *
 *  Ownership:
 *  - datamunge_fda_HierarchicalBSpline owns its cell tree and copies of its patches.
 *  - datamunge_fda_TruncatedHierarchicalBSpline owns its cell tree, the per-level bases, the
 *    refinement operators between levels and a memo of truncation tests. The per-level
 *    coefficient nets are owned by the caller and passed to each call that reads or writes
 *    them (`nets[l]` holds datamunge_fda_TruncatedHierarchicalBSpline_level_size(l) doubles);
 *    when a call adds levels, the caller extends its nets with
 *    datamunge_fda_TruncatedHierarchicalBSpline_refine_net().
 *  - Library-allocated outputs are released with datamunge_free() or the named `_clear`/`_free`.
 *
 *  Errors: every fallible function returns a datamunge_status and sets datamunge_last_error()
 *  to the same message as the C++ exception (DATAMUNGE_INVALID_ARGUMENT for
 *  std::invalid_argument, DATAMUNGE_OUT_OF_RANGE for std::out_of_range, DATAMUNGE_RUNTIME_ERROR
 *  for singular or non-converging solves, DATAMUNGE_NO_MEMORY on allocation failure).
 *
 *  Reference: E. Cohen, T. Lyche, R. Riesenfeld (1980), Discrete B-splines and subdivision
 *  techniques (Oslo algorithm); C. Giannelli, B. Juettler, H. Speleers (2012), THB-splines: the
 *  truncated basis for hierarchical splines, CAGD 29(7).
 */
#ifndef DATAMUNGE_FDA_HIERARCHICAL_BSPLINE_H
#define DATAMUNGE_FDA_HIERARCHICAL_BSPLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/fda/bspline.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ── Solver options ──────────────────────────────────────────────────────── */

/** @brief Linear-system method of the spline least-squares fits (C++ SplineSolver). */
typedef enum datamunge_fda_SplineSolver {
  DATAMUNGE_FDA_SPLINE_SOLVER_AUTOMATIC = 0,         /**< Cholesky up to direct_limit unknowns, else CG. */
  DATAMUNGE_FDA_SPLINE_SOLVER_CHOLESKY = 1,          /**< Dense Cholesky of the normal equations. */
  DATAMUNGE_FDA_SPLINE_SOLVER_CONJUGATE_GRADIENT = 2 /**< Jacobi-preconditioned CG on the sparse system. */
} datamunge_fda_SplineSolver;

/** @brief Solver settings shared by the fits (C++ SplineSolveOptions). */
typedef struct datamunge_fda_SplineSolveOptions {
  datamunge_fda_SplineSolver method; /**< Requested solver. */
  size_t direct_limit;               /**< Automatic switches to CG above this many unknowns (2000). */
  double tolerance;                  /**< CG relative residual tolerance (1e-12). */
  size_t max_iterations;             /**< CG iteration cap; 0 means 10 times the unknown count. */
} datamunge_fda_SplineSolveOptions;

/** @brief The default solver settings (Automatic, 2000, 1e-12, 0).
 *  @return The defaults. */
DATAMUNGE_C_API datamunge_fda_SplineSolveOptions datamunge_fda_spline_solve_options_default(void);

/* ── Borrowed inputs ─────────────────────────────────────────────────────── */

/** @brief A borrowed list of points. Point i has `sizes[i]` coordinates at `points[i]`; when
 *         `sizes` is NULL every point has exactly the expected dimension. */
typedef struct datamunge_fda_PointList {
  const double* const* points; /**< Per-point coordinate arrays. */
  const size_t* sizes;         /**< Per-point coordinate counts, or NULL. */
  size_t count;                /**< Number of points. */
} datamunge_fda_PointList;

/** @brief A borrowed coefficient-carrying tensor B-spline. */
typedef struct datamunge_fda_TensorBSplineView {
  size_t dims;                                 /**< Number of axes (>= 1). */
  const datamunge_fda_BSplineBasisView* bases; /**< One validated basis per axis. */
  const size_t* strides;                       /**< Row-major strides (last axis 1). */
  const double* coefficients;                  /**< Row-major coefficient net. */
  size_t coefficient_count;                    /**< Product of the basis sizes. */
} datamunge_fda_TensorBSplineView;

/* ── Owned outputs ───────────────────────────────────────────────────────── */

/** @brief A library-allocated tensor B-spline (release the members with
 *         datamunge_fda_TensorBSpline_clear()). Axis k has degree `degrees[k]` and the
 *         `knot_counts[k]` knots starting at `knots + knot_offsets[k]`. */
typedef struct datamunge_fda_TensorBSpline {
  size_t dims;           /**< Number of axes. */
  size_t* degrees;       /**< Per-axis degree. */
  size_t* knot_counts;   /**< Per-axis knot count. */
  size_t* knot_offsets;  /**< Per-axis offset into knots. */
  size_t* basis_sizes;   /**< Per-axis basis size. */
  double* knots;         /**< All knot vectors, concatenated. */
  double* coefficients;  /**< Row-major coefficient net. */
  size_t coefficient_count; /**< Product of the basis sizes. */
} datamunge_fda_TensorBSpline;

/** @brief Releases the members of @p spline and zeroes it (NULL and zeroed structs are fine).
 *  @param spline The spline. */
DATAMUNGE_C_API void datamunge_fda_TensorBSpline_clear(datamunge_fda_TensorBSpline* spline);

/** @brief A library-allocated knot-refinement result: the refined basis and the
 *         refined-by-coarse operator R in compressed row form (row i: entries
 *         [row_ptr[i], row_ptr[i + 1]) with ascending columns, no zeros). Release with
 *         datamunge_fda_BSplineRefinement_clear(). */
typedef struct datamunge_fda_BSplineRefinement {
  size_t degree;     /**< Degree (unchanged). */
  double* knots;     /**< Refined knots. */
  size_t knot_count; /**< Number of refined knots. */
  size_t rows;       /**< Refined basis size. */
  size_t cols;       /**< Coarse basis size. */
  size_t* row_ptr;   /**< rows + 1 row offsets. */
  size_t* col_idx;   /**< Coarse column of each entry. */
  double* values;    /**< R(i, j) of each entry. */
  size_t nnz;        /**< Number of entries. */
} datamunge_fda_BSplineRefinement;

/** @brief Releases the members of @p refinement and zeroes it.
 *  @param refinement The refinement. */
DATAMUNGE_C_API void datamunge_fda_BSplineRefinement_clear(datamunge_fda_BSplineRefinement* refinement);

/* ── Knot refinement ─────────────────────────────────────────────────────── */

/** @brief Whether @p basis has clamped end knots (each end repeated degree + 1 times).
 *  @param basis The basis.
 *  @return 1 when clamped, else 0. */
DATAMUNGE_C_API int datamunge_fda_bspline_is_clamped(const datamunge_fda_BSplineBasisView* basis);

/** @brief Inserts knots into a clamped basis (Oslo algorithm).
 *  @param basis Clamped basis.
 *  @param inserted Knots to insert, strictly inside the domain, in any order.
 *  @param inserted_count Number of knots to insert.
 *  @param[out] out The refinement (library-allocated members).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("refine_basis: basis must be clamped (end knots
 *          repeated degree + 1 times)", "refine_basis: inserted knots must lie strictly inside the
 *          domain", "refine_basis: knot multiplicity would exceed degree + 1"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_refine_basis(const datamunge_fda_BSplineBasisView* basis,
                                                            const double* inserted, size_t inserted_count,
                                                            datamunge_fda_BSplineRefinement* out);

/** @brief Inserts the midpoint of every nonempty knot span of a clamped basis.
 *  @param basis Clamped basis.
 *  @param[out] out The refinement.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("dyadic_refine: basis must be clamped (end knots
 *          repeated degree + 1 times)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_dyadic_refine(const datamunge_fda_BSplineBasisView* basis,
                                                             datamunge_fda_BSplineRefinement* out);

/** @brief Applies a coarse-to-fine operator stored as COO triplets: out = R c.
 *  @param rows Rows of R (refined size); @p out receives this many values.
 *  @param cols Columns of R (coarse size).
 *  @param row_idx Row of each entry.
 *  @param col_idx Column of each entry.
 *  @param values Value of each entry.
 *  @param nnz Number of entries.
 *  @param coefficients Coarse coefficients.
 *  @param count Number of coarse coefficients (must equal @p cols).
 *  @param[out] out Caller buffer of @p rows values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BSplineRefinement::apply: coefficient count must
 *          equal the coarse basis size"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_bspline_refinement_apply(size_t rows, size_t cols,
                                                                        const size_t* row_idx, const size_t* col_idx,
                                                                        const double* values, size_t nnz,
                                                                        const double* coefficients, size_t count,
                                                                        double* out);

/* ── Tensor B-splines ────────────────────────────────────────────────────── */

/** @brief Validates a coefficient net against per-axis basis sizes and computes its strides.
 *  @param basis_sizes Per-axis basis sizes.
 *  @param dims Number of axes.
 *  @param coefficient_count Number of coefficients supplied.
 *  @param[out] strides Caller buffer of @p dims row-major strides.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TensorBSpline: at least one basis is required",
 *          "TensorBSpline: coefficient net is too large", "TensorBSpline: coefficient count must equal
 *          the product of the basis sizes"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_check(const size_t* basis_sizes, size_t dims,
                                                                    size_t coefficient_count, size_t* strides);

/** @brief Flat (row-major) position of a multi-index.
 *  @param spline The spline.
 *  @param index Multi-index.
 *  @param index_count Entries of @p index (must equal the dimension).
 *  @param[out] flat The flat position.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TensorBSpline: multi-index must have one entry per
 *          dimension"); DATAMUNGE_OUT_OF_RANGE ("TensorBSpline: multi-index component out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_flat_index(const datamunge_fda_TensorBSplineView* spline,
                                                                         const int* index, size_t index_count,
                                                                         size_t* flat);

/** @brief Evaluates the spline at @p point; coordinates are clamped into each basis domain.
 *  @param spline The spline.
 *  @param point Coordinates.
 *  @param point_count Number of coordinates (must equal the dimension).
 *  @param[out] value The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TensorBSpline::evaluate: point dimension mismatch",
 *          "TensorBSpline::evaluate: values must be finite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_evaluate(const datamunge_fda_TensorBSplineView* spline,
                                                                       const double* point, size_t point_count,
                                                                       double* value);

/** @brief Evaluates a one-dimensional spline at @p x.
 *  @param spline The spline.
 *  @param x Abscissa.
 *  @param[out] value The value.
 *  @return As datamunge_fda_tensor_bspline_evaluate(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("TensorBSpline::evaluate: scalar input requires a one-dimensional spline"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_evaluate_scalar(
    const datamunge_fda_TensorBSplineView* spline, double x, double* value);

/** @brief Evaluates the spline on the Cartesian grid axes[0] x ... x axes[d-1], row-major.
 *  @param spline The spline.
 *  @param axes Per-axis sample arrays.
 *  @param axis_sizes Per-axis sample counts.
 *  @param axis_count Number of axes (must equal the dimension).
 *  @param[out] out Caller buffer of prod(axis_sizes) values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TensorBSpline::evaluate_grid: need one axis per
 *          dimension", "TensorBSpline::evaluate_grid: each axis needs at least one value", and the
 *          evaluation errors). */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_evaluate_grid(
    const datamunge_fda_TensorBSplineView* spline, const double* const* axes, const size_t* axis_sizes,
    size_t axis_count, double* out);

/** @brief Dyadically refines every axis, carrying the coefficients exactly.
 *  @param spline The spline (clamped bases).
 *  @param[out] out The refined spline (release with datamunge_fda_TensorBSpline_clear()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TensorBSpline::dyadic_refine: basis must be clamped
 *          (end knots repeated degree + 1 times)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_bspline_dyadic_refine(
    const datamunge_fda_TensorBSplineView* spline, datamunge_fda_TensorBSpline* out);

/* ── Penalties and fits ──────────────────────────────────────────────────── */

/** @brief The tensor difference penalty sum_k lambda_k (I x ... x D_q^T D_q x ... x I) as
 *         uncompressed COO triplets in generation order (row-major over the net, then axis).
 *  @param shape Per-axis coefficient counts (positive).
 *  @param dims Number of axes (>= 1).
 *  @param lambdas Per-axis weights (finite, nonnegative).
 *  @param lambda_count Entries of @p lambdas (must equal @p dims).
 *  @param order Difference order q (>= 0).
 *  @param[out] size Matrix dimension (product of the shape).
 *  @param[out] rows Library-allocated row indices (release with datamunge_free()).
 *  @param[out] cols Library-allocated column indices.
 *  @param[out] values Library-allocated values.
 *  @param[out] nnz Number of triplets.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("tensor_difference_penalty: shape must not be
 *          empty", "...: lambdas must have one entry per dimension", "...: lambdas must be finite and
 *          nonnegative", "...: order must be nonnegative", "...: sizes must be positive", "difference
 *          penalty: each penalized axis needs more than order coefficients"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_tensor_difference_penalty(const int* shape, size_t dims,
                                                                         const double* lambdas, size_t lambda_count,
                                                                         int order, size_t* size, size_t** rows,
                                                                         size_t** cols, double** values, size_t* nnz);

/** @brief Least-squares tensor B-spline fit (normal equations).
 *  @param bases Per-axis bases.
 *  @param dims Number of bases.
 *  @param points Sample points.
 *  @param values Sample values.
 *  @param value_count Number of values (must equal the number of points).
 *  @param options Solver settings (NULL: defaults).
 *  @param[out] coefficients Library-allocated row-major net (release with datamunge_free()).
 *  @param[out] count Number of coefficients.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_tensor_bspline: at least one basis is
 *          required", "...: requires at least one point", "...: points and values must have the same
 *          length", "...: point dimension mismatch", "...: values must be finite", "...: no unknowns to
 *          fit"); DATAMUNGE_RUNTIME_ERROR ("...: normal equations are singular ...", "...: conjugate
 *          gradient did not converge (system may be singular)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_tensor_bspline(const datamunge_fda_BSplineBasisView* bases,
                                                                  size_t dims, datamunge_fda_PointList points,
                                                                  const double* values, size_t value_count,
                                                                  const datamunge_fda_SplineSolveOptions* options,
                                                                  double** coefficients, size_t* count);

/** @brief Penalized (P-spline) tensor fit: minimizes ||B c - y||^2 + c^T P c with P from
 *         datamunge_fda_tensor_difference_penalty().
 *  @param bases Per-axis bases.
 *  @param dims Number of bases.
 *  @param points Sample points.
 *  @param values Sample values.
 *  @param value_count Number of values.
 *  @param lambdas Per-axis smoothing weights.
 *  @param lambda_count Entries of @p lambdas (must equal @p dims).
 *  @param order Difference order (>= 0).
 *  @param options Solver settings (NULL: defaults).
 *  @param[out] coefficients Library-allocated row-major net.
 *  @param[out] count Number of coefficients.
 *  @return As datamunge_fda_fit_tensor_bspline() with prefix "fit_tensor_pspline", plus
 *          DATAMUNGE_INVALID_ARGUMENT ("...: lambdas must have one entry per dimension", "...: lambdas
 *          must be finite and nonnegative", "...: order must be nonnegative", "difference penalty: each
 *          penalized axis needs more than order coefficients"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_tensor_pspline(const datamunge_fda_BSplineBasisView* bases,
                                                                  size_t dims, datamunge_fda_PointList points,
                                                                  const double* values, size_t value_count,
                                                                  const double* lambdas, size_t lambda_count, int order,
                                                                  const datamunge_fda_SplineSolveOptions* options,
                                                                  double** coefficients, size_t* count);

/* ── Orthant cell geometry ───────────────────────────────────────────────── */

/** @brief Box of child @p slot of the cell [lo, hi]: axis k takes the upper half when bit k of
 *         @p slot is set, else the lower half.
 *  @param lo Cell lower corner. @param hi Cell upper corner. @param dims Dimension.
 *  @param slot Child slot. @param[out] child_lo Caller buffer of @p dims values.
 *  @param[out] child_hi Caller buffer of @p dims values. */
DATAMUNGE_C_API void datamunge_fda_orthant_child_box(const double* lo, const double* hi, size_t dims, int slot,
                                                     double* child_lo, double* child_hi);

/** @brief Child slot of the cell [lo, hi] that holds @p point (upper half when x > mid or x == hi).
 *  @param lo Lower corner. @param hi Upper corner. @param dims Dimension. @param point Point.
 *  @return The slot. */
DATAMUNGE_C_API int datamunge_fda_orthant_slot_for(const double* lo, const double* hi, size_t dims,
                                                   const double* point);

/** @brief Whether the closed box [lo, hi] contains @p point (NaN coordinates are outside).
 *  @param lo Lower corner. @param hi Upper corner. @param dims Dimension. @param point Point.
 *  @return 1 or 0. */
DATAMUNGE_C_API int datamunge_fda_orthant_contains(const double* lo, const double* hi, size_t dims,
                                                   const double* point);

/** @brief Whether the open boxes (lo, hi) and (blo, bhi) intersect.
 *  @param lo First lower corner. @param hi First upper corner. @param blo Second lower corner.
 *  @param bhi Second upper corner. @param dims Dimension.
 *  @return 1 or 0. */
DATAMUNGE_C_API int datamunge_fda_orthant_overlaps(const double* lo, const double* hi, const double* blo,
                                                   const double* bhi, size_t dims);

/* ── Hierarchical B-splines (HB) ─────────────────────────────────────────── */

/** @brief Opaque adaptive hierarchical B-spline: a 2^d-ary cell tree whose cells may carry a
 *         tensor patch in cell-local coordinates [0, 1]^d; the value at a point is the sum of the
 *         patches of every cell on its root-to-leaf path. */
typedef struct datamunge_fda_HierarchicalBSpline datamunge_fda_HierarchicalBSpline;

/** @brief Patch factory for datamunge_fda_HierarchicalBSpline_refine_region(): called for each child
 *         cell the refinement visits (after it exists), parents before children.
 *  @param user Caller data.
 *  @param cell The child cell id.
 *  @param cell_min Cell lower corner. @param cell_max Cell upper corner. @param dims Dimension.
 *  @param[out] patch Set to a patch view (valid until the callback is called again or the
 *         refinement returns) when the factory produces one.
 *  @param[out] has_patch Set to 1 when @p patch was set, else 0.
 *  @return DATAMUNGE_OK, or a status that stops the refinement (returned unchanged). */
typedef datamunge_status (*datamunge_fda_PatchFactory)(void* user, int cell, const double* cell_min,
                                                       const double* cell_max, size_t dims,
                                                       datamunge_fda_TensorBSplineView* patch, int* has_patch);

/** @brief Creates a hierarchy of the single root cell [domain_min, domain_max] without patches.
 *  @param domain_min Lower corner. @param min_count Entries of @p domain_min.
 *  @param domain_max Upper corner. @param max_count Entries of @p domain_max.
 *  @param[out] out The new object (release with datamunge_fda_HierarchicalBSpline_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hierarchical spline: domain corners must be
 *          non-empty and equal-sized", "hierarchical spline: at most 20 dimensions are supported",
 *          "hierarchical spline: domain bounds must be finite with min < max"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_create(const double* domain_min, size_t min_count,
                                                                          const double* domain_max, size_t max_count,
                                                                          datamunge_fda_HierarchicalBSpline** out);

/** @brief Deep copy. @param self Source. @param[out] out The copy.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_clone(const datamunge_fda_HierarchicalBSpline* self,
                                                                         datamunge_fda_HierarchicalBSpline** out);

/** @brief Releases @p self (NULL is fine). @param self The object. */
DATAMUNGE_C_API void datamunge_fda_HierarchicalBSpline_free(datamunge_fda_HierarchicalBSpline* self);

/** @brief Dimension d (0 for NULL). @param self The object. @return d. */
DATAMUNGE_C_API size_t datamunge_fda_HierarchicalBSpline_dimensions(const datamunge_fda_HierarchicalBSpline* self);

/** @brief Number of cells (0 for NULL). @param self The object. @return The cell count. */
DATAMUNGE_C_API int datamunge_fda_HierarchicalBSpline_cell_count(const datamunge_fda_HierarchicalBSpline* self);

/** @brief Parent of @p cell (-1 for the root).
 *  @param self The object. @param cell Cell id. @param[out] out The parent.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_parent(const datamunge_fda_HierarchicalBSpline* self,
                                                                          int cell, int* out);

/** @brief Child of @p cell in @p slot (-1 when absent).
 *  @param self The object. @param cell Cell id. @param slot Slot in [0, 2^d). @param[out] out The child.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id",
 *          "hierarchical spline: child slot out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_child(const datamunge_fda_HierarchicalBSpline* self,
                                                                         int cell, int slot, int* out);

/** @brief Depth of @p cell (root 0).
 *  @param self The object. @param cell Cell id. @param[out] out The depth.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_depth(const datamunge_fda_HierarchicalBSpline* self,
                                                                         int cell, int* out);

/** @brief Corners of @p cell.
 *  @param self The object. @param cell Cell id.
 *  @param[out] cell_min Caller buffer of d values (may be NULL).
 *  @param[out] cell_max Caller buffer of d values (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_cell_box(const datamunge_fda_HierarchicalBSpline* self,
                                                                            int cell, double* cell_min,
                                                                            double* cell_max);

/** @brief Deepest existing cell containing @p point (-1 outside the domain).
 *  @param self The object. @param point Point. @param point_count Coordinates.
 *  @param[out] out The cell.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hierarchical spline: point dimension mismatch"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_locate(const datamunge_fda_HierarchicalBSpline* self,
                                                                          const double* point, size_t point_count,
                                                                          int* out);

/** @brief Whether @p cell carries a patch.
 *  @param self The object. @param cell Cell id. @param[out] out 1 or 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_has_spline(
    const datamunge_fda_HierarchicalBSpline* self, int cell, int* out);

/** @brief Borrowed view of the patch of @p cell (valid until the patch is replaced or cleared).
 *  @param self The object. @param cell Cell id. @param[out] out The view.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id");
 *          DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline::spline: cell has no patch"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_spline(const datamunge_fda_HierarchicalBSpline* self,
                                                                          int cell,
                                                                          datamunge_fda_TensorBSplineView* out);

/** @brief Attaches a copy of @p spline to @p cell (replacing any patch).
 *  @param self The object. @param cell Cell id. @param spline Patch in cell-local coordinates.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id");
 *          DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline: patch dimension does not match the
 *          hierarchy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_set_spline(
    datamunge_fda_HierarchicalBSpline* self, int cell, const datamunge_fda_TensorBSplineView* spline);

/** @brief Removes the patch of @p cell (if any).
 *  @param self The object. @param cell Cell id.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_clear_spline(datamunge_fda_HierarchicalBSpline* self,
                                                                                int cell);

/** @brief Creates (or finds) every child of @p cell.
 *  @param self The object. @param cell Cell id.
 *  @param[out] children Caller buffer of 2^d child ids in slot order.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_subdivide(datamunge_fda_HierarchicalBSpline* self,
                                                                             int cell, int* children);

/** @brief Creates (or finds) the child of @p cell in @p slot, optionally attaching a patch.
 *  @param self The object. @param cell Cell id. @param slot Slot.
 *  @param spline Patch for the child, or NULL.
 *  @param[out] child The child id.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id", "hierarchical
 *          spline: child slot out of range"); DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline: patch
 *          dimension does not match the hierarchy", checked before the child is created);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_refine(datamunge_fda_HierarchicalBSpline* self,
                                                                          int cell, int slot,
                                                                          const datamunge_fda_TensorBSplineView* spline,
                                                                          int* child);

/** @brief Subdivides, down to @p depth, every cell whose open box meets the open region box,
 *         calling @p factory (if not NULL) for each visited child.
 *  @param self The object.
 *  @param region_min Region lower corner. @param min_count Entries of @p region_min.
 *  @param region_max Region upper corner. @param max_count Entries of @p region_max.
 *  @param depth Target depth.
 *  @param factory Patch factory, or NULL.
 *  @param user Passed to @p factory.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline::refine_region: region corners
 *          must have one entry per dimension", "HierarchicalBSpline::refine_region: region bounds must be
 *          finite with min < max", "HierarchicalBSpline: patch dimension does not match the hierarchy");
 *          a status returned by @p factory; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_refine_region(
    datamunge_fda_HierarchicalBSpline* self, const double* region_min, size_t min_count, const double* region_max,
    size_t max_count, int depth, datamunge_fda_PatchFactory factory, void* user);

/** @brief Fits the patch of @p cell to the residual of the current spline at the given points
 *         (all inside the cell), plain least squares when @p lambdas is NULL, else penalized.
 *  @param self The object. @param cell Cell id (must not carry a patch yet).
 *  @param bases Patch bases on [0, 1]. @param dims Number of bases.
 *  @param points Sample points. @param values Sample values. @param value_count Number of values.
 *  @param lambdas Per-axis smoothing weights, or NULL for an unpenalized fit.
 *  @param lambda_count Entries of @p lambdas.
 *  @param order Difference order of the penalty.
 *  @param options Solver settings (NULL: defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id");
 *          DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline::fit_cell: cell already has a patch;
 *          clear_spline() first to refit", "...: point lies outside the cell", the point/value checks and
 *          the fit errors, prefixed "HierarchicalBSpline::fit_cell" or
 *          "HierarchicalBSpline::fit_cell_penalized"); DATAMUNGE_RUNTIME_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_fit_cell(
    datamunge_fda_HierarchicalBSpline* self, int cell, const datamunge_fda_BSplineBasisView* bases, size_t dims,
    datamunge_fda_PointList points, const double* values, size_t value_count, const double* lambdas,
    size_t lambda_count, int order, const datamunge_fda_SplineSolveOptions* options);

/** @brief Value at @p point: sum of the patches on its root-to-leaf path.
 *  @param self The object. @param point Point. @param point_count Coordinates. @param[out] value The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline::evaluate: point dimension
 *          mismatch", "HierarchicalBSpline::evaluate: point lies outside the domain"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_evaluate(
    const datamunge_fda_HierarchicalBSpline* self, const double* point, size_t point_count, double* value);

/** @brief Row-major values on a Cartesian grid.
 *  @param self The object. @param axes Per-axis samples. @param axis_sizes Per-axis counts.
 *  @param axis_count Number of axes. @param[out] out Caller buffer of prod(axis_sizes) values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HierarchicalBSpline::evaluate_grid: need one axis per
 *          dimension", "...: each axis needs at least one value", evaluation errors). */
DATAMUNGE_C_API datamunge_status datamunge_fda_HierarchicalBSpline_evaluate_grid(
    const datamunge_fda_HierarchicalBSpline* self, const double* const* axes, const size_t* axis_sizes,
    size_t axis_count, double* out);

/* ── Truncated hierarchical B-splines (THB) ──────────────────────────────── */

/** @brief Opaque truncated hierarchical B-spline structure: nested domains Omega^l given by a cell
 *         tree, level-l bases obtained by l dyadic refinements of the base bases, the refinement
 *         operators between levels, and a memo of the "support inside Omega^l" tests. The memo is
 *         updated by the read-only queries too, so one object must not be used from several
 *         threads at once. Coefficient nets are caller-owned (see the file comment). */
typedef struct datamunge_fda_TruncatedHierarchicalBSpline datamunge_fda_TruncatedHierarchicalBSpline;

/** @brief Creates the structure for a base spline (level 0); its coefficients are not stored.
 *  @param base The base spline (clamped bases).
 *  @param[out] out The new object.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hierarchical spline: at most 20 dimensions are
 *          supported", "TruncatedHierarchicalBSpline: basis must be clamped (end knots repeated degree +
 *          1 times)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_create(
    const datamunge_fda_TensorBSplineView* base, datamunge_fda_TruncatedHierarchicalBSpline** out);

/** @brief Deep copy (including the memo). @param self Source. @param[out] out The copy.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_clone(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, datamunge_fda_TruncatedHierarchicalBSpline** out);

/** @brief Releases @p self (NULL is fine). @param self The object. */
DATAMUNGE_C_API void datamunge_fda_TruncatedHierarchicalBSpline_free(datamunge_fda_TruncatedHierarchicalBSpline* self);

/** @brief Dimension d (0 for NULL). @param self The object. @return d. */
DATAMUNGE_C_API size_t
datamunge_fda_TruncatedHierarchicalBSpline_dimensions(const datamunge_fda_TruncatedHierarchicalBSpline* self);

/** @brief Number of levels (0 for NULL). @param self The object. @return The level count. */
DATAMUNGE_C_API int
datamunge_fda_TruncatedHierarchicalBSpline_level_count(const datamunge_fda_TruncatedHierarchicalBSpline* self);

/** @brief Number of cells (0 for NULL). @param self The object. @return The cell count. */
DATAMUNGE_C_API int
datamunge_fda_TruncatedHierarchicalBSpline_cell_count(const datamunge_fda_TruncatedHierarchicalBSpline* self);

/** @brief Coefficient count of @p level (0 when out of range).
 *  @param self The object. @param level Level. @return The net size. */
DATAMUNGE_C_API size_t datamunge_fda_TruncatedHierarchicalBSpline_level_size(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level);

/** @brief Tensor view of @p level over the caller's net @p net.
 *  @param self The object. @param level Level. @param net The level's net (may be NULL).
 *  @param[out] out The view (bases and strides borrowed from @p self).
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("TruncatedHierarchicalBSpline: level out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_level_view(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const double* net,
    datamunge_fda_TensorBSplineView* out);

/** @brief Net of level @p level + 1 representing the same spline as @p coarse at @p level.
 *  @param self The object. @param level Coarse level (level + 1 must exist).
 *  @param coarse The coarse net. @param[out] fine Caller buffer of level_size(level + 1) values.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("TruncatedHierarchicalBSpline: level out of range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine_net(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const double* coarse, double* fine);

/** @brief Parent of @p cell. @param self The object. @param cell Cell. @param[out] out Parent (-1 for root).
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_parent(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, int* out);

/** @brief Child of @p cell in @p slot (-1 when absent).
 *  @param self The object. @param cell Cell. @param slot Slot. @param[out] out Child.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id",
 *          "hierarchical spline: child slot out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_child(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, int slot, int* out);

/** @brief Depth of @p cell. @param self The object. @param cell Cell. @param[out] out Depth.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_depth(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, int* out);

/** @brief Corners of @p cell. @param self The object. @param cell Cell.
 *  @param[out] cell_min Caller buffer of d values (may be NULL). @param[out] cell_max Likewise.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_cell_box(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, double* cell_min, double* cell_max);

/** @brief Deepest cell containing @p point (-1 outside).
 *  @param self The object. @param point Point. @param point_count Coordinates. @param[out] out Cell.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hierarchical spline: point dimension mismatch"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_locate(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, const double* point, size_t point_count, int* out);

/** @brief Adds the child of @p cell in @p slot (creating level depth + 1 if needed).
 *  @param self The object. @param cell Cell. @param slot Slot. @param[out] child Child id.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id", "hierarchical
 *          spline: child slot out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine(
    datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, int slot, int* child);

/** @brief Adds every child of @p cell.
 *  @param self The object. @param cell Cell. @param[out] children Caller buffer of 2^d ids.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("hierarchical spline: invalid cell id"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_subdivide(
    datamunge_fda_TruncatedHierarchicalBSpline* self, int cell, int* children);

/** @brief Refines every cell meeting the open region box down to @p depth.
 *  @param self The object. @param region_min Lower corner. @param min_count Its entries.
 *  @param region_max Upper corner. @param max_count Its entries. @param depth Target depth.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TruncatedHierarchicalBSpline::refine_region: region
 *          corners must have one entry per dimension", "...: region bounds must be finite with min <
 *          max"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine_region(
    datamunge_fda_TruncatedHierarchicalBSpline* self, const double* region_min, size_t min_count,
    const double* region_max, size_t max_count, int depth);

/** @brief Flat net position of a level multi-index.
 *  @param self The object. @param level Level. @param index Multi-index. @param index_count Entries.
 *  @param[out] flat Position.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("TruncatedHierarchicalBSpline: level out of range",
 *          "TensorBSpline: multi-index component out of range"); DATAMUNGE_INVALID_ARGUMENT
 *          ("TensorBSpline: multi-index must have one entry per dimension"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_flat_index(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const int* index, size_t index_count,
    size_t* flat);

/** @brief Support box [support_min, support_max] of a level basis function.
 *  @param self The object. @param level Level. @param index Multi-index. @param index_count Entries.
 *  @param[out] support_min Caller buffer of d values (may be NULL).
 *  @param[out] support_max Caller buffer of d values (may be NULL).
 *  @return As datamunge_fda_TruncatedHierarchicalBSpline_flat_index(). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_support(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const int* index, size_t index_count,
    double* support_min, double* support_max);

/** @brief Whether a level basis function is active (support inside Omega^level but not inside
 *         Omega^(level+1)).
 *  @param self The object. @param level Level. @param index Multi-index. @param index_count Entries.
 *  @param[out] out 1 or 0.
 *  @return As datamunge_fda_TruncatedHierarchicalBSpline_flat_index(). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_is_active(
    datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const int* index, size_t index_count, int* out);

/** @brief Ascending flat positions of the active functions of @p level.
 *  @param self The object. @param level Level.
 *  @param[out] flats Library-allocated positions (release with datamunge_free(); may be NULL when empty).
 *  @param[out] count Number of positions.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("TruncatedHierarchicalBSpline: level out of range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_active_flats(
    datamunge_fda_TruncatedHierarchicalBSpline* self, int level, size_t** flats, size_t* count);

/** @brief Multi-index of flat position @p flat of @p level.
 *  @param self The object. @param level Level (must exist). @param flat Position (< level_size).
 *  @param[out] index Caller buffer of d entries. */
DATAMUNGE_C_API void datamunge_fda_TruncatedHierarchicalBSpline_unflat(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, int level, size_t flat, int* index);

/** @brief Number of active functions over all levels.
 *  @param self The object. @param[out] out The count.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_basis_size(
    datamunge_fda_TruncatedHierarchicalBSpline* self, size_t* out);

/** @brief Sets an active coefficient and propagates the change to the finer levels (truncation).
 *  @param self The object. @param nets Caller nets, one per level. @param net_count Number of nets
 *  (must be at least the level count). @param level Level. @param index Multi-index.
 *  @param index_count Entries. @param value New finite value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TruncatedHierarchicalBSpline::set_coefficient: values
 *          must be finite", "TruncatedHierarchicalBSpline::set_coefficient: function is not active at this
 *          level", "TruncatedHierarchicalBSpline: coefficient nets do not match the levels"), the index
 *          errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(
    datamunge_fda_TruncatedHierarchicalBSpline* self, double* const* nets, size_t net_count, int level,
    const int* index, size_t index_count, double value);

/** @brief Value of the truncated basis function (level, index) at @p point (0 when inactive).
 *  @param self The object. @param level Level. @param index Multi-index. @param index_count Entries.
 *  @param point Point. @param point_count Coordinates. @param[out] value The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TruncatedHierarchicalBSpline::truncated_basis: point
 *          dimension mismatch", "TruncatedHierarchicalBSpline: point lies outside the domain"), the index
 *          errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_truncated_basis(
    datamunge_fda_TruncatedHierarchicalBSpline* self, int level, const int* index, size_t index_count,
    const double* point, size_t point_count, double* value);

/** @brief Fits the active coefficients of one level to the residual of the current spline
 *         (penalized when @p lambdas is not NULL), then propagates the change.
 *  @param self The object. @param nets Caller nets. @param net_count Number of nets. @param level Level.
 *  @param points Sample points. @param values Sample values. @param value_count Number of values.
 *  @param lambdas Per-axis weights or NULL. @param lambda_count Entries of @p lambdas.
 *  @param order Difference order. @param options Solver settings (NULL: defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE (level); DATAMUNGE_INVALID_ARGUMENT (point/value/lambda
 *          checks, "...: level has no active functions", "...: no point lies in the region refined to
 *          this level", prefixed "TruncatedHierarchicalBSpline::fit_level" or
 *          "TruncatedHierarchicalBSpline::fit_level_penalized"); DATAMUNGE_RUNTIME_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_fit_level(
    datamunge_fda_TruncatedHierarchicalBSpline* self, double* const* nets, size_t net_count, int level,
    datamunge_fda_PointList points, const double* values, size_t value_count, const double* lambdas,
    size_t lambda_count, int order, const datamunge_fda_SplineSolveOptions* options);

/** @brief Global least-squares fit of every active coefficient of every level (penalized when
 *         @p lambdas is not NULL), then re-derives the inactive finer coefficients.
 *  @param self The object. @param nets Caller nets. @param net_count Number of nets.
 *  @param points Sample points. @param values Sample values. @param value_count Number of values.
 *  @param lambdas Per-axis weights or NULL. @param lambda_count Entries of @p lambdas.
 *  @param order Difference order. @param options Solver settings (NULL: defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (prefixed "TruncatedHierarchicalBSpline::fit" or
 *          "TruncatedHierarchicalBSpline::fit_penalized"); DATAMUNGE_RUNTIME_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_fit(
    datamunge_fda_TruncatedHierarchicalBSpline* self, double* const* nets, size_t net_count,
    datamunge_fda_PointList points, const double* values, size_t value_count, const double* lambdas,
    size_t lambda_count, int order, const datamunge_fda_SplineSolveOptions* options);

/** @brief Value at @p point: the level-l spline where l is the depth of the deepest cell holding it.
 *  @param self The object. @param nets Caller nets. @param net_count Number of nets.
 *  @param point Point. @param point_count Coordinates. @param[out] value The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TruncatedHierarchicalBSpline::evaluate: point
 *          dimension mismatch", "...: values must be finite", "...: point lies outside the domain");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_evaluate(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, const double* const* nets, size_t net_count,
    const double* point, size_t point_count, double* value);

/** @brief Row-major values on a Cartesian grid.
 *  @param self The object. @param nets Caller nets. @param net_count Number of nets.
 *  @param axes Per-axis samples. @param axis_sizes Per-axis counts. @param axis_count Number of axes.
 *  @param[out] out Caller buffer of prod(axis_sizes) values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TruncatedHierarchicalBSpline::evaluate_grid: need one
 *          axis per dimension", "...: each axis needs at least one value", evaluation errors). */
DATAMUNGE_C_API datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_evaluate_grid(
    const datamunge_fda_TruncatedHierarchicalBSpline* self, const double* const* nets, size_t net_count,
    const double* const* axes, const size_t* axis_sizes, size_t axis_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_HIERARCHICAL_BSPLINE_H */
