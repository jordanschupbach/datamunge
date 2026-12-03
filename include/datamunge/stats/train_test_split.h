/** @file train_test_split.h
 *  @brief Seeded, optionally stratified split of row indices into training and test rows.
 *
 *  Rows (or each stratum's rows, strata numbered by first appearance) are shuffled with a
 *  Fisher-Yates pass over SplitMix64 (library uniform_u64); the first
 *  lround(test_fraction * size) of each group go to the test part. Both parts are returned in
 *  ascending row order.
 *
 *  C++: datamunge/stats/train_test_split.hpp wraps this API (it reads the stratum column out
 *  of the DataFrame and takes the selected rows).
 */
#ifndef DATAMUNGE_STATS_TRAIN_TEST_SPLIT_H
#define DATAMUNGE_STATS_TRAIN_TEST_SPLIT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/dstruct/dataframe.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Splits rows 0..nrows-1 into training and test rows.
 *  @param nrows Number of rows.
 *  @param test_fraction Share of rows (per stratum) for the test part, in (0, 1).
 *  @param seed SplitMix64 seed for the shuffle.
 *  @param stratify Name of the stratum column (used in messages); NULL or empty (size 0) for
 *         an unstratified split.
 *  @param stratify_size Bytes in @p stratify.
 *  @param strata The stratum column when @p stratify is non-empty: NULL means the frame has
 *         no such column, a numeric view means the column is not a string column. Null cells
 *         form one stratum (keyed as the string "\x01NA"). Must have at least @p nrows rows.
 *  @param train Receives the training rows, ascending (room for @p nrows).
 *  @param ntrain Receives the number of training rows.
 *  @param test Receives the test rows, ascending (room for @p nrows).
 *  @param ntest Receives the number of test rows.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("train_test_split: test_fraction must be in
 *          (0, 1)", "train_test_split: no column named '<name>'", "train_test_split: stratify
 *          column '<name>' must be a string column"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_train_test_split(size_t nrows, double test_fraction, uint64_t seed,
                                                                  const char* stratify, size_t stratify_size,
                                                                  const datamunge_dstruct_ColumnView* strata,
                                                                  size_t* train, size_t* ntrain, size_t* test,
                                                                  size_t* ntest);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TRAIN_TEST_SPLIT_H */
