/** @file dataframe_test.c
 *  @brief DataFrame kernels: ordering, grouping, joins, aggregation, describe, number text. */
#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/dataframe.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static datamunge_dstruct_ColumnView numeric(const double* v, const unsigned char* valid, size_t n) {
  datamunge_dstruct_ColumnView c = {0, n, v, NULL, valid};
  return c;
}

static datamunge_dstruct_ColumnView strings(const datamunge_text* v, const unsigned char* valid, size_t n) {
  datamunge_dstruct_ColumnView c = {1, n, NULL, v, valid};
  return c;
}

static int text_is(char* buffer, double value, const char* expected) {
  datamunge_dstruct_frame_format_number(value, buffer, 32);
  return strcmp(buffer, expected) == 0;
}

int main(void) {
  /* x = 3, NA, NaN, 1, -0, 0, 1 */
  const double x[] = {3, 0, NAN, 1, -0.0, 0.0, 1};
  const unsigned char xv[] = {1, 0, 1, 1, 1, 1, 1};
  const datamunge_dstruct_ColumnView col = numeric(x, xv, 7);

  size_t order[7];
  CHECK_OK(datamunge_dstruct_frame_order(&col, NULL, 1, 7, order));
  const size_t asc[] = {4, 5, 3, 6, 0, 2, 1}; /* -0 and 0 tie (stable), NaN then null last */
  CHECK(memcmp(order, asc, sizeof asc) == 0);
  const unsigned char down = 0;
  CHECK_OK(datamunge_dstruct_frame_order(&col, &down, 1, 7, order));
  const size_t desc[] = {0, 3, 6, 4, 5, 2, 1};
  CHECK(memcmp(order, desc, sizeof desc) == 0);

  size_t group_of[7], ngroups = 0;
  CHECK_OK(datamunge_dstruct_frame_group(&col, 1, 7, group_of, &ngroups));
  CHECK(ngroups == 5); /* 3 | NA | NaN | 1 | 0 (-0 joins 0) */
  CHECK(group_of[4] == group_of[5] && group_of[3] == group_of[6] && group_of[2] != group_of[1]);
  size_t offsets[6], rows[7];
  datamunge_dstruct_frame_group_rows(group_of, 7, ngroups, offsets, rows);
  CHECK(offsets[0] == 0 && offsets[5] == 7);
  CHECK(rows[offsets[group_of[3]]] == 3 && rows[offsets[group_of[3]] + 1] == 6);

  double value = 0;
  int has = 0;
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, NULL, 7, DATAMUNGE_DSTRUCT_AGG_NDISTINCT, &value, NULL, &has));
  CHECK(value == 5);
  const size_t some[] = {0, 3, 6, 1};
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, some, 4, DATAMUNGE_DSTRUCT_AGG_MEDIAN, &value, NULL, &has));
  CHECK(has && value == 1);
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, some, 4, DATAMUNGE_DSTRUCT_AGG_MEAN, &value, NULL, &has));
  CHECK(has && fabs(value - 5.0 / 3.0) < 1e-15);
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, some, 4, DATAMUNGE_DSTRUCT_AGG_STDDEV, &value, NULL, &has));
  CHECK(has && fabs(value - sqrt(4.0 / 3.0)) < 1e-15);
  const size_t only_null[] = {1};
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, only_null, 1, DATAMUNGE_DSTRUCT_AGG_SUM, &value, NULL, &has));
  CHECK(!has);
  CHECK_OK(datamunge_dstruct_frame_aggregate(&col, only_null, 1, DATAMUNGE_DSTRUCT_AGG_COUNT, &value, NULL, &has));
  CHECK(has && value == 1);

  const datamunge_text names[] = {{"b", 1}, {"a", 1}, {"", 0}, {"ab", 2}};
  const unsigned char nv[] = {1, 1, 0, 1};
  const datamunge_dstruct_ColumnView s = strings(names, nv, 4);
  size_t index = 0;
  CHECK_OK(datamunge_dstruct_frame_aggregate(&s, NULL, 4, DATAMUNGE_DSTRUCT_AGG_MAX, &value, &index, &has));
  CHECK(has && index == 0);
  CHECK_OK(datamunge_dstruct_frame_aggregate(&s, NULL, 4, DATAMUNGE_DSTRUCT_AGG_MIN, &value, &index, &has));
  CHECK(has && index == 1);
  CHECK_STATUS(datamunge_dstruct_frame_aggregate(&s, NULL, 4, DATAMUNGE_DSTRUCT_AGG_MEAN, &value, &index, &has),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_dstruct_frame_order(&s, NULL, 1, 4, order));
  CHECK(order[0] == 1 && order[1] == 3 && order[2] == 0 && order[3] == 2);

  /* join: left keys 1, NA, 7 against right keys 1, 1, NA, 2 */
  const double lk[] = {1, 0, 7}, rk[] = {1, 1, 0, 2};
  const unsigned char lv[] = {1, 0, 1}, rv[] = {1, 1, 0, 1};
  const datamunge_dstruct_ColumnView left = numeric(lk, lv, 3), right = numeric(rk, rv, 4);
  size_t *lr = NULL, *rr = NULL, count = 0;
  CHECK_OK(datamunge_dstruct_frame_join(&left, &right, 1, DATAMUNGE_DSTRUCT_JOIN_FULL, &lr, &rr, &count));
  CHECK(count == 5);
  CHECK(lr[0] == 0 && rr[0] == 0 && lr[1] == 0 && rr[1] == 1); /* 1 matches both 1s */
  CHECK(lr[2] == 1 && rr[2] == 2);                             /* null matches null */
  CHECK(lr[3] == 2 && rr[3] == SIZE_MAX);                      /* 7 unmatched */
  CHECK(lr[4] == SIZE_MAX && rr[4] == 3);                      /* right 2 unmatched */
  datamunge_free(lr);
  datamunge_free(rr);
  CHECK_OK(datamunge_dstruct_frame_join(&left, &right, 1, DATAMUNGE_DSTRUCT_JOIN_ANTI, &lr, &rr, &count));
  CHECK(count == 1 && lr[0] == 2);
  datamunge_free(lr);
  datamunge_free(rr);
  CHECK_OK(datamunge_dstruct_frame_join(&left, &s, 1, DATAMUNGE_DSTRUCT_JOIN_INNER, &lr, &rr, &count));
  CHECK(count == 1 && lr[0] == 1 && rr[0] == 2); /* numbers never equal strings; nulls do */
  datamunge_free(lr);
  datamunge_free(rr);

  datamunge_dstruct_NumericSummary summary;
  datamunge_dstruct_frame_describe(&left, &summary);
  CHECK(summary.count == 2 && summary.null_count == 1 && summary.sum == 8 && summary.min == 1 && summary.max == 7);

  char buffer[32];
  CHECK(text_is(buffer, 0.1, "0.1"));
  CHECK(text_is(buffer, 100000.0, "1e+05"));
  CHECK(text_is(buffer, 12345.0, "12345"));
  CHECK(text_is(buffer, 0.0001, "1e-04"));
  CHECK(text_is(buffer, -0.0, "-0"));
  CHECK(text_is(buffer, NAN, "NaN"));
  CHECK(text_is(buffer, -INFINITY, "-Inf"));
  CHECK(text_is(buffer, 123456789012345680000.0, "123456789012345683968"));
  return check_finish();
}
