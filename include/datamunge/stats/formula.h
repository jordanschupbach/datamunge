/** @file formula.h
 *  @brief R-style model formulas: parsing ("y ~ x1 * x2 - 1"), term expansion against a frame's
 *         columns, factor coding (treatment / sum contrasts), I(...) expressions, bs() B-spline
 *         terms, and numeric model-matrix construction over borrowed column views.
 *
 *  Supported right-hand side grammar: `+` / `-` to add/remove terms, `.` for "all other columns",
 *  `1` / `0` / `-1` for the intercept, `:` for interactions, `*` for crossing (`a*b` is
 *  `a + b + a:b`), `log`, `log10`, `log2`, `sqrt`, `exp`, `abs` of one column, `poly(x, degree)`,
 *  `bs(x1, ..., x4)` (cubic, six basis functions per axis, tensor product, first basis column
 *  dropped) and `I(expr)` with `+ - * / ^`, unary minus and parentheses.
 *
 *  A frame is passed as a datamunge_stats_FormulaFrame: named borrowed columns
 *  (datamunge_dstruct_ColumnView). Cell access follows the C++ DataFrame: a missing column is
 *  DATAMUNGE_OUT_OF_RANGE ("DataFrame missing column: <name>"), a column of the other kind is
 *  DATAMUNGE_INVALID_ARGUMENT ("DataFrame column has wrong type, expected numeric: <name>" or
 *  "... expected string: <name>"), a row outside the column is DATAMUNGE_OUT_OF_RANGE
 *  ("NullableColumn index out of range"). These errors are raised lazily, when evaluation first
 *  reaches the cell, exactly where the C++ implementation threw.
 *
 *  Library-built results (datamunge_stats_Formula from datamunge_stats_formula_parse(),
 *  datamunge_stats_DesignInfo from datamunge_stats_formula_resolve()) own their memory and are
 *  released with datamunge_stats_Formula_free() / datamunge_stats_DesignInfo_free(). The same
 *  structs filled by the caller with borrowed pointers (and `storage` NULL) serve as inputs.
 *
 *  C++: datamunge/stats/formula.hpp wraps this API (datamunge::stats::Formula, DesignInfo,
 *  ResolvedColumn, ExprNode).
 *
 *  Reference: R Core Team, "formula: Model Formulae" and "model.matrix", R stats package.
 */
#ifndef DATAMUNGE_STATS_FORMULA_H
#define DATAMUNGE_STATS_FORMULA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/dstruct/dataframe.h>
#include <datamunge/fda/bspline.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Factor coding (C++ FactorContrast). */
typedef enum datamunge_stats_FactorContrast {
  DATAMUNGE_STATS_FACTOR_CONTRAST_TREATMENT = 0, /**< First level is the all-zero reference. */
  DATAMUNGE_STATS_FACTOR_CONTRAST_SUM = 1        /**< Last level is -1 in every contrast column. */
} datamunge_stats_FactorContrast;

/** @brief Kind of response a formula is resolved for (C++ ResponseKind). */
typedef enum datamunge_stats_ResponseKind {
  DATAMUNGE_STATS_RESPONSE_NUMERIC = 0,    /**< Numeric response (regression designs). */
  DATAMUNGE_STATS_RESPONSE_CATEGORICAL = 1 /**< String response (classification designs). */
} datamunge_stats_ResponseKind;

/** @brief Node operation of an I(...) expression (C++ ExprOp). */
typedef enum datamunge_stats_ExprOp {
  DATAMUNGE_STATS_EXPR_LITERAL = 0,  /**< A numeric literal. */
  DATAMUNGE_STATS_EXPR_COLUMN = 1,   /**< A numeric column (null cells evaluate to NaN). */
  DATAMUNGE_STATS_EXPR_ADD = 2,      /**< left + right. */
  DATAMUNGE_STATS_EXPR_SUBTRACT = 3, /**< left - right. */
  DATAMUNGE_STATS_EXPR_MULTIPLY = 4, /**< left * right. */
  DATAMUNGE_STATS_EXPR_DIVIDE = 5,   /**< left / right. */
  DATAMUNGE_STATS_EXPR_POWER = 6,    /**< pow(left, right). */
  DATAMUNGE_STATS_EXPR_NEGATE = 7    /**< -left. */
} datamunge_stats_ExprOp;

/** @brief Node of an I(...) arithmetic expression tree (C++ ExprNode). */
typedef struct datamunge_stats_ExprNode {
  datamunge_stats_ExprOp op;                    /**< Operation. */
  double literal;                               /**< Value of a LITERAL node (else 0). */
  datamunge_text column;                        /**< Column of a COLUMN node (else empty). */
  const struct datamunge_stats_ExprNode* left;  /**< Left (or only) operand; NULL for leaves. */
  const struct datamunge_stats_ExprNode* right; /**< Right operand; NULL for leaves and NEGATE. */
} datamunge_stats_ExprNode;

/** @brief Kind of a resolved design column (C++ ResolvedColumnKind). */
typedef enum datamunge_stats_ResolvedColumnKind {
  DATAMUNGE_STATS_COLUMN_NUMERIC = 0,           /**< A numeric column as is. */
  DATAMUNGE_STATS_COLUMN_CATEGORICAL_DUMMY = 1, /**< One contrast column of a string factor. */
  DATAMUNGE_STATS_COLUMN_FUNCTION = 2,          /**< log/log10/log2/sqrt/exp/abs/poly of a column. */
  DATAMUNGE_STATS_COLUMN_BSPLINE = 3,           /**< One tensor-product B-spline basis column. */
  DATAMUNGE_STATS_COLUMN_INTERACTION = 4,       /**< Product of its parts. */
  DATAMUNGE_STATS_COLUMN_EXPRESSION = 5         /**< An I(...) expression. */
} datamunge_stats_ResolvedColumnKind;

/** @brief A tensor-product B-spline fixed at fit time (C++ fda::BSpline), as bspline.h views. */
typedef struct datamunge_stats_FormulaBSpline {
  size_t dims;                                 /**< Number of dimensions (bases). */
  const datamunge_fda_BSplineBasisView* bases; /**< One basis per dimension. */
  const size_t* strides;                       /**< Strides from datamunge_fda_bspline_strides(). */
  size_t basis_size;                           /**< Total tensor-product basis size. */
} datamunge_stats_FormulaBSpline;

/** @brief One design column (C++ ResolvedColumn); fields unused by its kind are empty/zero. */
typedef struct datamunge_stats_ResolvedColumn {
  datamunge_stats_ResolvedColumnKind kind;                  /**< Kind. */
  datamunge_text name;                                      /**< Coefficient / display name. */
  datamunge_text source_column;                             /**< NUMERIC, CATEGORICAL_DUMMY, FUNCTION input. */
  datamunge_text level;                                     /**< CATEGORICAL_DUMMY: the level coded +1. */
  int has_negative_level;                                   /**< CATEGORICAL_DUMMY: sum coding in effect. */
  datamunge_text negative_level;                            /**< Sum coding: the level coded -1. */
  datamunge_text function_name;                             /**< FUNCTION: log, log10, log2, sqrt, exp, abs, poly. */
  int poly_degree;                                          /**< FUNCTION poly: this column's power. */
  const datamunge_text* bspline_columns;                    /**< BSPLINE: input columns. */
  size_t bspline_column_count;                              /**< BSPLINE: number of input columns. */
  const datamunge_stats_FormulaBSpline* bspline;            /**< BSPLINE: the basis. */
  size_t bspline_component;                                 /**< BSPLINE: basis function index. */
  const struct datamunge_stats_ResolvedColumn* interaction_parts; /**< INTERACTION: factors. */
  size_t interaction_part_count;                            /**< INTERACTION: number of factors. */
  const datamunge_stats_ExprNode* expression;               /**< EXPRESSION: the tree. */
} datamunge_stats_ResolvedColumn;

/** @brief A term of the expanded formula and its design columns (C++ TermGroup). */
typedef struct datamunge_stats_TermGroup {
  datamunge_text label;         /**< Term text, e.g. "a:b". */
  const size_t* column_indices; /**< Indices into DesignInfo::columns. */
  size_t column_index_count;    /**< Number of column indices. */
  const datamunge_text* factors; /**< Its ':' factors, sorted bytewise. */
  size_t factor_count;          /**< Number of factors. */
} datamunge_stats_TermGroup;

/** @brief Sorted levels of one categorical source column. */
typedef struct datamunge_stats_CategoricalLevels {
  datamunge_text column;        /**< Source column. */
  const datamunge_text* levels; /**< Levels, sorted bytewise (reference level first). */
  size_t level_count;           /**< Number of levels. */
} datamunge_stats_CategoricalLevels;

/** @brief A resolved design (C++ DesignInfo). */
typedef struct datamunge_stats_DesignInfo {
  datamunge_text response_name;                  /**< Response column. */
  int has_intercept;                             /**< Nonzero when X starts with a column of ones. */
  const datamunge_stats_ResolvedColumn* columns; /**< Design columns (intercept excluded). */
  size_t column_count;                           /**< Number of design columns. */
  const datamunge_text* coefficient_names;       /**< "(Intercept)" (when present) then column names. */
  size_t coefficient_count;                      /**< Number of coefficient names. */
  const datamunge_stats_TermGroup* term_groups;  /**< Expanded terms, in order. */
  size_t term_group_count;                       /**< Number of terms. */
  const datamunge_stats_CategoricalLevels* categorical_levels; /**< Factors, in first-use order. */
  size_t categorical_count;                      /**< Number of factors. */
  void* storage;                                 /**< Library-owned memory; NULL for caller-built views. */
} datamunge_stats_DesignInfo;

/** @brief A parsed formula: response, intercept flag and unresolved terms. */
typedef struct datamunge_stats_Formula {
  datamunge_text text;                  /**< The full formula text (used in messages). */
  datamunge_text response_name;         /**< Trimmed left-hand side. */
  int intercept_requested;              /**< Nonzero unless removed by 0 / -1. */
  const datamunge_text* terms;          /**< ':'-joined factor strings; "." kept literal. */
  size_t term_count;                    /**< Number of terms. */
  const datamunge_text* removed_terms;  /**< Terms subtracted with '-' (also excluded from "."). */
  size_t removed_count;                 /**< Number of removed terms. */
  void* storage;                        /**< Library-owned memory; NULL for caller-built views. */
} datamunge_stats_Formula;

/** @brief Named borrowed columns: the frame a formula is resolved or evaluated against. */
typedef struct datamunge_stats_FormulaFrame {
  size_t nrows;                                /**< Rows evaluated by the matrix builders. */
  size_t ncols;                                /**< Number of columns. */
  const datamunge_text* names;                 /**< Unique column names, in frame order. */
  const datamunge_dstruct_ColumnView* columns; /**< Columns, parallel to @p names. */
  size_t first_row;                            /**< Row number of each view's element 0 (usually 0). */
} datamunge_stats_FormulaFrame;

/** @brief A factor name and its requested coding. */
typedef struct datamunge_stats_FormulaContrast {
  datamunge_text column; /**< Factor (categorical predictor) name. */
  int coding;            /**< A datamunge_stats_FactorContrast value (others are rejected). */
} datamunge_stats_FormulaContrast;

/** @brief Parses formula text.
 *  @param text The formula, e.g. "y ~ x1 * x2 - 1".
 *  @param[out] out The parsed formula (its `text` views @p text, which must outlive it); release
 *         with datamunge_stats_Formula_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Formula: missing '~' in \"<text>\"",
 *          "Formula: missing response variable before '~' in ...", "Formula: empty right-hand
 *          side in ...", "Formula: no terms found in ...", "Formula: model has no terms and no
 *          intercept in ..."); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_formula_parse(datamunge_text text, datamunge_stats_Formula* out);

/** @brief Releases a parsed formula (a NULL pointer or caller-built view is a no-op).
 *  @param formula The formula; reset to empty. */
DATAMUNGE_C_API void datamunge_stats_Formula_free(datamunge_stats_Formula* formula);

/** @brief Resolves a parsed formula against a frame's columns.
 *
 *  Only the cells of factor (string) columns used in a term and of numeric bs() inputs are
 *  read; the `strings` of other string columns may be NULL.
 *  @param formula Parsed formula (library-built or a caller view).
 *  @param data The frame (columns in frame order; `.` expands in this order).
 *  @param response_kind A datamunge_stats_ResponseKind value; the response column must be
 *         numeric / string. Other values skip the check and give no intercept.
 *  @param force_no_intercept Nonzero drops the intercept.
 *  @param contrasts Requested factor codings (unlisted factors use treatment coding), checked
 *         in the given order after resolution; may be NULL when @p contrast_count is 0.
 *  @param contrast_count Number of contrasts.
 *  @param[out] out The design; release with datamunge_stats_DesignInfo_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an unknown/mistyped column, malformed
 *          term, unknown function, factor with fewer than 2 levels or invalid contrast (the C++
 *          messages, e.g. "Formula: unknown column: x"); DATAMUNGE_INVALID_ARGUMENT /
 *          DATAMUNGE_OUT_OF_RANGE ("stod") for an unreadable I(...) literal; bspline.h errors for
 *          bs() terms; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_formula_resolve(const datamunge_stats_Formula* formula,
                                                                 const datamunge_stats_FormulaFrame* data,
                                                                 int response_kind, int force_no_intercept,
                                                                 const datamunge_stats_FormulaContrast* contrasts,
                                                                 size_t contrast_count,
                                                                 datamunge_stats_DesignInfo* out);

/** @brief Releases a library-built design (a NULL pointer or caller-built view is a no-op).
 *  @param info The design; reset to empty. */
DATAMUNGE_C_API void datamunge_stats_DesignInfo_free(datamunge_stats_DesignInfo* info);

/** @brief Parses an I(...) expression.
 *  @param text The expression inside I( ).
 *  @param[out] root The tree root; its nodes and column names are library-owned and released
 *         with datamunge_stats_expr_free(*root).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Formula: unexpected character in I(<text>)
 *          at position <n>", "Formula: unexpected end of I(<text>) expression", "Formula: missing
 *          ')' in I(<text>) expression", "Formula: unexpected character '<c>' in I(<text>)
 *          expression", "stod"); DATAMUNGE_OUT_OF_RANGE ("stod") for a literal out of double
 *          range; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_expr_parse(datamunge_text text, const datamunge_stats_ExprNode** root);

/** @brief Releases a tree returned by datamunge_stats_expr_parse() (NULL is a no-op).
 *  @param root The root returned by the parser. */
DATAMUNGE_C_API void datamunge_stats_expr_free(const datamunge_stats_ExprNode* root);

/** @brief Evaluates an expression at one row (C++ ExprNode::evaluate).
 *  @param node The tree.  @param data The frame.  @param row Row number.
 *  @param[out] out The value (NaN when a column cell is null).
 *  @return DATAMUNGE_OK or a cell-access error (see the file comment). */
DATAMUNGE_C_API datamunge_status datamunge_stats_expr_evaluate(const datamunge_stats_ExprNode* node,
                                                               const datamunge_stats_FormulaFrame* data, size_t row,
                                                               double* out);

/** @brief Evaluates one design column at one row (C++ ResolvedColumn::evaluate).
 *  @param column The column.  @param data The frame.  @param row Row number.
 *  @param[out] out The value when *ok is nonzero.
 *  @param[out] ok 0 when a needed cell is null (or an expression is NaN): drop the row.
 *  @return DATAMUNGE_OK; a cell-access error; DATAMUNGE_DOMAIN_ERROR ("log(x): non-positive value
 *          at row 3", "sqrt(x): negative value at row 3", likewise log10/log2);
 *          DATAMUNGE_RUNTIME_ERROR ("ResolvedColumn::evaluate: unknown function <f>"); bspline.h
 *          errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_resolved_column_evaluate(const datamunge_stats_ResolvedColumn* column,
                                                                          const datamunge_stats_FormulaFrame* data,
                                                                          size_t row, double* out, int* ok);

/** @name Per-row kernels
 *  The steps of datamunge_stats_resolved_column_evaluate() after the cells are read, for callers
 *  that read cells themselves (the C++ ResolvedColumn::evaluate reads them from its DataFrame).
 *  @{ */

/** @brief Value of a binary expression node (ADD, SUBTRACT, MULTIPLY, DIVIDE, POWER) from its
 *         operand values, or of NEGATE from @p l (@p r ignored); 0 for other operations.
 *  @param op Operation.  @param l Left (or only) operand.  @param r Right operand.
 *  @return The value. */
DATAMUNGE_C_API double datamunge_stats_expr_apply(datamunge_stats_ExprOp op, double l, double r);

/** @brief Contrast code of a non-null factor cell (CATEGORICAL_DUMMY): 1 for @p level, -1 for
 *         @p negative_level when @p has_negative_level is nonzero (sum coding), else 0.
 *  @param value The cell.  @param level Level coded +1.
 *  @param has_negative_level Nonzero under sum coding.  @param negative_level Level coded -1.
 *  @return The code. */
DATAMUNGE_C_API double datamunge_stats_formula_dummy_code(datamunge_text value, datamunge_text level,
                                                          int has_negative_level, datamunge_text negative_level);

/** @brief Applies a FUNCTION column's function to a non-null cell value.
 *  @param function_name log, log10, log2, sqrt, exp, abs or poly.
 *  @param poly_degree Power for poly.  @param source_column Column name (for messages).
 *  @param x The cell.  @param row Row number (for messages).
 *  @param[out] out The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_DOMAIN_ERROR ("log(x): non-positive value at row 3",
 *          "sqrt(x): negative value at row 3", likewise log10/log2); DATAMUNGE_RUNTIME_ERROR
 *          ("ResolvedColumn::evaluate: unknown function <f>"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_formula_apply_function(datamunge_text function_name, int poly_degree,
                                                                        datamunge_text source_column, double x,
                                                                        size_t row, double* out);

/** @brief Value of tensor-product basis function @p component at a point with no null
 *         coordinate (BSPLINE): 0 outside its support.
 *  @param bspline The basis (NULL is an error).  @param point The coordinates.
 *  @param dims Number of coordinates.  @param component Basis function index.
 *  @param[out] out The value.
 *  @return DATAMUNGE_OK; DATAMUNGE_LOGIC_ERROR ("ResolvedColumn::evaluate: missing B-spline
 *          basis") for NULL @p bspline; datamunge_fda_bspline_evaluate_point() errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_formula_bspline_value(const datamunge_stats_FormulaBSpline* bspline,
                                                                       const double* point, size_t dims,
                                                                       size_t component, double* out);
/** @} */

/** @brief Builds the numeric model matrix (C++ DesignInfo::build_matrix): rows 0..nrows-1 with
 *         a null predictor (or response) cell are dropped.
 *  Reads `response_name`, `has_intercept`, `columns` and `column_count` of @p info.
 *  @param info The design.  @param data The frame.
 *  @param require_response Nonzero also reads the numeric response into @p y.
 *  @param[out] x Row-major n x p matrix (p = column_count + intercept), library-allocated.
 *  @param[out] y n responses (NULL when @p require_response is 0), library-allocated.
 *  @param[out] rows n kept row numbers, library-allocated.
 *  @param[out] n Number of kept rows. Release the arrays with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DesignInfo::build_matrix: missing response
 *          column: y"); DATAMUNGE_RUNTIME_ERROR ("DesignInfo::build_matrix: no complete rows
 *          remain after dropping missing values"); evaluation errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_DesignInfo_build_matrix(const datamunge_stats_DesignInfo* info,
                                                                         const datamunge_stats_FormulaFrame* data,
                                                                         int require_response, double** x, double** y,
                                                                         size_t** rows, size_t* n);

/** @brief Builds a classification design (C++ DesignInfo::build_classification_matrix): no
 *         intercept, the string response read per row, rows with a null cell dropped.
 *  Reads `response_name`, `columns` and `column_count` of @p info.
 *  @param info The design.  @param data The frame.
 *  @param[out] x Row-major n x column_count matrix, library-allocated.
 *  @param[out] rows n kept row numbers (their response cells are the labels), library-allocated.
 *  @param[out] n Number of kept rows. Release the arrays with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DesignInfo::build_classification_matrix:
 *          missing response column: y"); DATAMUNGE_RUNTIME_ERROR ("DesignInfo::
 *          build_classification_matrix: no complete rows remain after dropping missing values");
 *          evaluation errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_DesignInfo_build_classification_matrix(
    const datamunge_stats_DesignInfo* info, const datamunge_stats_FormulaFrame* data, double** x, size_t** rows,
    size_t* n);

/** @brief Rejects factor levels unseen at fit time (C++ DesignInfo::validate_categorical_levels).
 *  Columns absent from @p data are skipped; null cells are ignored.
 *  @param data The frame.  @param caller Message prefix, e.g. "LM::predict".
 *  @param levels Known levels per factor, checked in this order.  @param count Number of factors.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("<caller>: column 'g' has unseen level 'z' that
 *          was not present when the model was fit"); a cell-access error (numeric column). */
DATAMUNGE_C_API datamunge_status datamunge_stats_formula_validate_levels(const datamunge_stats_FormulaFrame* data,
                                                                         datamunge_text caller,
                                                                         const datamunge_stats_CategoricalLevels* levels,
                                                                         size_t count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FORMULA_H */
