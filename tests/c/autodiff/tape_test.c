/** @file tape_test.c
 *  @brief Exercise recorded operations, tape ownership and reverse sweep semantics from C. */
#include <datamunge/autodiff/tape.h>

#include "../check.h"

int main(void) {
  datamunge_autodiff_Tape *tape = NULL, *copy = NULL;
  CHECK_OK(datamunge_autodiff_Tape_create(&tape));
  double value = 0;
  CHECK_STATUS(datamunge_autodiff_Tape_value_at(tape, 0, &value), DATAMUNGE_OUT_OF_RANGE);
  datamunge_autodiff_Var x, squared, cube;
  CHECK_OK(datamunge_autodiff_Var_leaf(tape, 2.0, &x));
  CHECK_OK(datamunge_autodiff_Var_mul(x, x, &squared));
  CHECK_OK(datamunge_autodiff_Var_mul(squared, x, &cube));
  CHECK_OK(datamunge_autodiff_Tape_value_at(tape, cube.index, &value));
  CHECK(value == 8.0 && cube.value == 8.0);

  double adjoints[4];
  CHECK_OK(datamunge_autodiff_Tape_backward(tape, cube.index, adjoints, 4));
  CHECK(adjoints[x.index] == 12.0 && adjoints[squared.index] == 2.0);
  CHECK_STATUS(datamunge_autodiff_Tape_backward(tape, cube.index, adjoints, 2), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_autodiff_Tape_clone(tape, &copy));

  size_t unseen = 0;
  CHECK_OK(datamunge_autodiff_Tape_record_unary(tape, 0.0, x.index, NAN, &unseen));
  CHECK(unseen == 3 && datamunge_autodiff_Tape_size(copy) == 3);
  CHECK_OK(datamunge_autodiff_Tape_backward(tape, cube.index, adjoints, 4));
  CHECK(isnan(adjoints[x.index]));
  CHECK_OK(datamunge_autodiff_Tape_backward(copy, cube.index, adjoints, 4));
  CHECK(adjoints[x.index] == 12.0);

  datamunge_autodiff_Var another = {copy, x.index, x.value};
  CHECK_STATUS(datamunge_autodiff_Var_add(x, another, &cube), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_autodiff_Tape_size(tape) == 4 && datamunge_autodiff_Tape_size(copy) == 3);
  CHECK_OK(datamunge_autodiff_Tape_record_unary(copy, 0.0, 999, 1.0, &unseen));
  CHECK_STATUS(datamunge_autodiff_Tape_backward(copy, unseen, adjoints, 4), DATAMUNGE_OUT_OF_RANGE);
  datamunge_autodiff_Tape_free(copy);
  datamunge_autodiff_Tape_free(tape);
  return check_finish();
}
