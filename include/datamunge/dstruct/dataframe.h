/** @file dataframe.h
 *  @brief DataFrame kernels over borrowed, null-aware columns: ordering, grouping, joins,
 *         aggregation, summaries and number formatting.
 *
 *  The C++ dm::dstruct::DataFrame keeps its columns as NullableColumn<double> /
 *  NullableColumn<std::string> (their std::vector storage is part of its API) and runs its
 *  verbs on these kernels. A column is passed as a datamunge_dstruct_ColumnView: a numeric
 *  column is a `double` array, a string column an array of datamunge_text, and `valid` is an
 *  optional validity mask (1 = value, 0 = null; NULL means no nulls).
 *
 *  Cell semantics are those of the C++ frame (R/dplyr):
 *  - Equality (grouping, distinct, joins): null equals null (whatever the column kind), NaN
 *    equals NaN, 0.0 equals -0.0, numbers never equal strings.
 *  - Ordering (arrange): nulls last and NaN just before them, in either direction; numbers
 *    by `<`, strings bytewise (as std::string's operator<); stable.
 *  - Groups are numbered in order of first appearance.
 *
 *  C++: datamunge/dstruct/dataframe.hpp.
 */
#ifndef DATAMUNGE_DSTRUCT_DATAFRAME_H
#define DATAMUNGE_DSTRUCT_DATAFRAME_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed column: numeric (`numbers`) or string (`strings`), with optional validity. */
typedef struct datamunge_dstruct_ColumnView {
  int is_string;                  /**< 0 numeric, 1 string. */
  size_t size;                    /**< Rows. */
  const double* numbers;          /**< Numeric values (null slots: any value). */
  const datamunge_text* strings;  /**< String values (null slots: any value). */
  const unsigned char* valid;     /**< Validity mask, or NULL when every slot is valid. */
} datamunge_dstruct_ColumnView;

/** @brief Aggregations of datamunge_dstruct_frame_aggregate (same order as DataFrame::AggFunc). */
typedef enum datamunge_dstruct_AggFunc {
  DATAMUNGE_DSTRUCT_AGG_SUM,        /**< Sum of the non-null values. */
  DATAMUNGE_DSTRUCT_AGG_MEAN,       /**< Mean of the non-null values. */
  DATAMUNGE_DSTRUCT_AGG_MIN,        /**< Smallest non-null value (first by `<`; strings bytewise). */
  DATAMUNGE_DSTRUCT_AGG_MAX,        /**< Largest non-null value (first by `<`; strings bytewise). */
  DATAMUNGE_DSTRUCT_AGG_MEDIAN,     /**< Median; mean of the middle two for even counts. */
  DATAMUNGE_DSTRUCT_AGG_STDDEV,     /**< Sample standard deviation; 0 for one value. */
  DATAMUNGE_DSTRUCT_AGG_COUNT,      /**< Number of rows, nulls included. */
  DATAMUNGE_DSTRUCT_AGG_NDISTINCT   /**< Distinct values; null and NaN count once each. */
} datamunge_dstruct_AggFunc;

/** @brief Join flavours of datamunge_dstruct_frame_join (same order as DataFrame::JoinType). */
typedef enum datamunge_dstruct_JoinType {
  DATAMUNGE_DSTRUCT_JOIN_INNER, /**< Matching pairs. */
  DATAMUNGE_DSTRUCT_JOIN_LEFT,  /**< Matching pairs plus unmatched left rows. */
  DATAMUNGE_DSTRUCT_JOIN_RIGHT, /**< Matching pairs plus unmatched right rows (at the end). */
  DATAMUNGE_DSTRUCT_JOIN_FULL,  /**< Both of the above. */
  DATAMUNGE_DSTRUCT_JOIN_SEMI,  /**< Left rows with a match. */
  DATAMUNGE_DSTRUCT_JOIN_ANTI   /**< Left rows without a match. */
} datamunge_dstruct_JoinType;

/** @brief Count, null count, sum, mean, min and max of a numeric column. */
typedef struct datamunge_dstruct_NumericSummary {
  size_t count;      /**< Non-null values. */
  size_t null_count; /**< Null values. */
  double sum;        /**< Sum of the non-null values. */
  double mean;       /**< Their mean (0 when count == 0). */
  double min;        /**< Smallest (0 when count == 0). */
  double max;        /**< Largest (0 when count == 0). */
} datamunge_dstruct_NumericSummary;

/** @brief Stable row order for a multi-key sort (nulls last per key).
 *  @param keys Key columns, most significant first (each with at least @p nrows rows).
 *  @param ascending Per-key direction (nonzero ascending), or NULL for all ascending.
 *  @param nkeys Number of keys.  @param nrows Rows to sort.
 *  @param order Receives the @p nrows row indices in sorted order.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_frame_order(const datamunge_dstruct_ColumnView* keys,
                                                               const unsigned char* ascending, size_t nkeys,
                                                               size_t nrows, size_t* order);

/** @brief Groups rows by equal key cells, numbering groups by first appearance.
 *  With nkeys == 0 every row is in group 0.
 *  @param keys Key columns.  @param nkeys Number of keys.  @param nrows Rows.
 *  @param group_of_row Receives each row's group id.
 *  @param ngroups Receives the number of groups.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_frame_group(const datamunge_dstruct_ColumnView* keys, size_t nkeys,
                                                               size_t nrows, size_t* group_of_row, size_t* ngroups);

/** @brief Lists each group's rows (ascending) from frame_group's output, CSR style.
 *  @param group_of_row Group id per row.  @param nrows Rows.  @param ngroups Groups.
 *  @param offsets Receives ngroups + 1 offsets into @p rows.
 *  @param rows Receives the @p nrows row indices, grouped. */
DATAMUNGE_C_API void datamunge_dstruct_frame_group_rows(const size_t* group_of_row, size_t nrows, size_t ngroups,
                                                        size_t* offsets, size_t* rows);

/** @brief Row pairs of a key join, in the C++ DataFrame::join order: left rows in order, each
 *  followed by its matches in right-row order; unmatched right rows (Right/Full) at the end.
 *  @param left Left key columns.  @param right Right key columns.  @param nkeys Number of keys.
 *  @param type Join flavour.
 *  @param left_rows Receives an array of left row indices (SIZE_MAX for an unmatched right row).
 *  @param right_rows Receives an array of right row indices (SIZE_MAX when absent; all SIZE_MAX
 *         for Semi and Anti). Free both with datamunge_free().
 *  @param count Receives the number of pairs.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_frame_join(const datamunge_dstruct_ColumnView* left,
                                                              const datamunge_dstruct_ColumnView* right, size_t nkeys,
                                                              datamunge_dstruct_JoinType type, size_t** left_rows,
                                                              size_t** right_rows, size_t* count);

/** @brief Aggregates the given rows of one column.
 *
 *  Numeric columns support every function; string columns Min, Max, Count and NDistinct.
 *  @param column The column.  @param rows Row indices, or NULL for rows 0..nrows-1.
 *  @param nrows Number of rows.  @param func The aggregation.
 *  @param value Receives the numeric result (Count/NDistinct too).
 *  @param index Receives the chosen row for string Min/Max (may be NULL otherwise).
 *  @param has_value Receives 0 when there is no non-null value to aggregate (the result is null).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("DataFrame::summarise: aggregation not
 *          supported for string columns") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_frame_aggregate(const datamunge_dstruct_ColumnView* column,
                                                                   const size_t* rows, size_t nrows,
                                                                   datamunge_dstruct_AggFunc func, double* value,
                                                                   size_t* index, int* has_value);

/** @brief Count, null count, sum, mean, min and max of a numeric column.
 *  @param column A numeric column.  @param out Receives the summary. */
DATAMUNGE_C_API void datamunge_dstruct_frame_describe(const datamunge_dstruct_ColumnView* column,
                                                      datamunge_dstruct_NumericSummary* out);

/** @brief Shortest round-trip text of @p value ("NaN", "Inf", "-Inf" for non-finite values),
 *  choosing fixed or scientific notation like std::to_chars (fixed on a tie).
 *  @param value The number.  @param buffer Receives the NUL-terminated text.
 *  @param size Buffer size (32 is always enough).
 *  @return The text length. */
DATAMUNGE_C_API size_t datamunge_dstruct_frame_format_number(double value, char* buffer, size_t size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_DSTRUCT_DATAFRAME_H */
