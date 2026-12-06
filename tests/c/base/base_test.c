/** @file base_test.c
 *  @brief The C runtime base: status/last error, allocation, text, views. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>

#include "../check.h"

static int allocations = 0;
static void* counting_allocate(size_t size, void* userdata) {
  ++*(int*)userdata;
  return malloc(size);
}
static void* counting_reallocate(void* p, size_t size, void* userdata) {
  (void)userdata;
  return realloc(p, size);
}
static void counting_release(void* p, void* userdata) {
  --*(int*)userdata;
  free(p);
}

static datamunge_status fails_with(int value) {
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "value %d is out of range", value);
}
static datamunge_status propagates(int value) {
  DATAMUNGE_TRY(fails_with(value));
  return DATAMUNGE_OK;
}

int main(void) {
  /* status names and the last-error message */
  CHECK_STR(datamunge_status_name(DATAMUNGE_OK), "ok");
  CHECK_STR(datamunge_status_name(DATAMUNGE_INVALID_ARGUMENT), "invalid_argument");
  CHECK_STR(datamunge_status_name(DATAMUNGE_UNDERFLOW_ERROR), "underflow_error");
  CHECK_STR(datamunge_status_name((datamunge_status)99), "unknown");
  datamunge_clear_error();
  CHECK_STR(datamunge_last_error(), "");
  CHECK_STATUS(propagates(7), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "value 7 is out of range");
  datamunge_error(DATAMUNGE_RUNTIME_ERROR, "integer %" PRId64, INT64_C(1234567890123));
  CHECK_STR(datamunge_last_error(), "integer 1234567890123");
  CHECK_STATUS(propagates(7), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_error(DATAMUNGE_OK, "ignored"), DATAMUNGE_OK);
  CHECK_STR(datamunge_last_error(), "value 7 is out of range");
  char longer[6000];
  memset(longer, 'x', sizeof longer - 1);
  longer[sizeof longer - 1] = '\0';
  datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", longer);
  CHECK(strlen(datamunge_last_error()) == 4095);

  /* allocation: overflow-checked calloc, realloc(NULL), free(NULL) */
  CHECK(datamunge_calloc(SIZE_MAX / 2, 3) == NULL);
  int* zeros = (int*)datamunge_calloc(16, sizeof(int));
  CHECK(zeros && zeros[0] == 0 && zeros[15] == 0);
  zeros = (int*)datamunge_realloc(zeros, 32 * sizeof(int));
  CHECK(zeros != NULL);
  datamunge_free(zeros);
  datamunge_free(NULL);
  void* fresh = datamunge_realloc(NULL, 8);
  CHECK(fresh != NULL);
  datamunge_free(fresh);

  /* a replacement allocator sees every allocation and release */
  datamunge_allocator counting = {counting_allocate, counting_reallocate, counting_release, &allocations};
  datamunge_set_allocator(&counting);
  char* copy = NULL;
  CHECK_OK(datamunge_text_dup(datamunge_text_n("hello world", 5), &copy));
  CHECK_STR(copy, "hello");
  CHECK(allocations == 1);
  datamunge_free(copy);
  CHECK(allocations == 0);
  datamunge_set_allocator(NULL);

  /* text buffer */
  datamunge_text_buffer b = {0};
  char* empty = NULL;
  CHECK_OK(datamunge_text_take(&b, &empty));
  CHECK_STR(empty, "");
  datamunge_free(empty);
  for (int i = 0; i < 200; ++i) datamunge_text_appendf(&b, "%d,", i);
  datamunge_text_append(&b, datamunge_text_of("end"));
  char* joined = NULL;
  CHECK_OK(datamunge_text_take(&b, &joined));
  CHECK(joined && strncmp(joined, "0,1,2,", 6) == 0);
  CHECK(joined && strcmp(joined + strlen(joined) - 7, "199,end") == 0);
  CHECK(b.data == NULL && b.size == 0);
  datamunge_free(joined);
  datamunge_text_appendf(&b, "discarded");
  datamunge_text_buffer_free(&b);
  CHECK(b.data == NULL);
  CHECK(datamunge_text_of(NULL).size == 0);

  /* views: strides in elements, including a transposed view */
  double grid[6] = {1, 2, 3, 4, 5, 6};
  datamunge_mat_f64 m = datamunge_mat_f64_of(grid, 2, 3);
  CHECK(*datamunge_mat_f64_at(m, 1, 2) == 6);
  datamunge_cmat_f64 t = datamunge_mat_f64_const(m);
  t.rows = 3;
  t.cols = 2;
  t.row_stride = 1;
  t.col_stride = 3;
  CHECK(datamunge_cmat_f64_get(t, 2, 1) == 6 && datamunge_cmat_f64_get(t, 0, 1) == 4);
  datamunge_cvec_f64 reversed = {grid + 5, 6, -1};
  CHECK(datamunge_cvec_f64_get(reversed, 0) == 6 && datamunge_cvec_f64_get(reversed, 5) == 1);
  *datamunge_vec_f64_at(datamunge_vec_f64_of(grid, 6), 0) = 10;
  CHECK(grid[0] == 10);

  return check_finish();
}
