/** @file damerau_levenshtein_test.c
 *  @brief The C Damerau-Levenshtein kernels: distances, OSA contrast, traces, scripts and errors. */
#include <datamunge/algorithms/damerau_levenshtein.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  size_t d = 0;
  CHECK_OK(datamunge_algorithms_damerau_levenshtein_distance(datamunge_text_of("ca"), datamunge_text_of("abc"), &d));
  CHECK(d == 2);
  CHECK_OK(datamunge_algorithms_optimal_string_alignment_distance(datamunge_text_of("ca"), datamunge_text_of("abc"), &d));
  CHECK(d == 3); /* OSA cannot edit inside a transposed pair */
  CHECK_OK(datamunge_algorithms_damerau_levenshtein_distance(datamunge_text_of("kitten"), datamunge_text_of("sitting"), &d));
  CHECK(d == 3);
  CHECK_OK(datamunge_algorithms_damerau_levenshtein_distance(datamunge_text_n(NULL, 0), datamunge_text_of("abc"), &d));
  CHECK(d == 3);

  datamunge_algorithms_DamerauShape shape;
  CHECK_OK(datamunge_algorithms_damerau_shape(2, 3, &shape));
  CHECK(shape.rows == 4 && shape.columns == 5 && shape.cells == 20 && shape.interior_cells == 6 && shape.bound == 5);

  datamunge_algorithms_DamerauTrace t;
  CHECK_OK(datamunge_algorithms_damerau_levenshtein_trace(datamunge_text_of("ca"), datamunge_text_of("abc"), 0, &t));
  CHECK(t.distance == 2 && t.cell_count == 6 && t.work.cells_evaluated == 6 && t.work.selected_transpositions == 1);
  CHECK(t.cells[5].choice == DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE && t.cells[5].value == 2);
  size_t pd = 9;
  CHECK_OK(datamunge_algorithms_damerau_prefix_distance(&t, 1, 1, &pd));
  CHECK(pd == 1);
  CHECK_STATUS(datamunge_algorithms_damerau_prefix_distance(&t, 3, 0, &pd), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Damerau: prefix outside input");

  datamunge_algorithms_ByteEditScript script;
  CHECK_OK(datamunge_algorithms_damerau_edit_script(&t, 0, &script));
  CHECK(script.count == 2 && script.edits[0].kind == DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE);
  char* applied = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algorithms_apply_byte_edits(datamunge_text_of("ca"), script.edits, script.count, &applied, &size));
  CHECK(size == 3);
  CHECK_STR(applied, "abc");
  datamunge_free(applied);
  CHECK_STATUS(datamunge_algorithms_apply_byte_edits(datamunge_text_of("xy"), script.edits, script.count, &applied, &size),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ByteEdit: expected bytes differ");
  datamunge_algorithms_ByteEditScript_free(&script);
  CHECK_STATUS(datamunge_algorithms_damerau_edit_script(&t, 1, &script), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Damerau: complete edit cap exceeded");
  datamunge_algorithms_DamerauTrace_free(&t);

  const datamunge_algorithms_ByteEdit bad = {DATAMUNGE_ALGORITHMS_DAMERAU_INSERT, 5, {NULL, 0}, {"z", 1}};
  CHECK_STATUS(datamunge_algorithms_apply_byte_edits(datamunge_text_of("ab"), &bad, 1, &applied, &size), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "ByteEdit: current position/span outside string");
  const datamunge_algorithms_ByteEdit sub = {DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE, 0, {"a", 1}, {"a", 1}};
  CHECK_STATUS(datamunge_algorithms_apply_byte_edits(datamunge_text_of("ab"), &sub, 1, &applied, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ByteEdit: invalid kind/payload");
  CHECK_STATUS(datamunge_algorithms_damerau_levenshtein_trace(datamunge_text_of("ab"), datamunge_text_of("ab"), 15, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Damerau: complete cell cap exceeded");
  return check_finish();
}
