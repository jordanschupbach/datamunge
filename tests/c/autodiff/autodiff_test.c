/** @file autodiff_test.c
 *  @brief C differentiation drivers, including callback order, shapes and errors. */
#include <datamunge/autodiff/autodiff.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status cubic(void* userdata, datamunge_autodiff_Dual x, datamunge_autodiff_Dual* out) {
  (void)userdata;
  *out = datamunge_autodiff_Dual_pow(x, 3);
  return DATAMUNGE_OK;
}

static datamunge_status product(void* userdata, const datamunge_autodiff_Dual* input, size_t count,
                                datamunge_autodiff_Dual* out) {
  size_t* calls = userdata;
  CHECK(count == 2);
  CHECK(input[0].derivative == (*calls == 0) && input[1].derivative == (*calls == 1));
  ++*calls;
  *out = datamunge_autodiff_Dual_mul(input[0], input[1]);
  return DATAMUNGE_OK;
}

static datamunge_status reverse_product(void* userdata, datamunge_autodiff_Tape* tape,
                                        const datamunge_autodiff_Var* input, size_t count,
                                        datamunge_autodiff_Var* out) {
  (void)userdata;
  CHECK(count == 2 && datamunge_autodiff_Tape_size(tape) == 2);
  return datamunge_autodiff_Var_mul(input[0], input[1], out);
}

static datamunge_status mixed(void* userdata, const datamunge_autodiff_HyperDual* input, size_t count,
                              datamunge_autodiff_HyperDual* out) {
  (void)userdata;
  CHECK(count == 2);
  *out = datamunge_autodiff_HyperDual_mul(datamunge_autodiff_HyperDual_mul(input[0], input[0]), input[1]);
  return DATAMUNGE_OK;
}

static datamunge_status jacobian(void* userdata, const datamunge_autodiff_Dual* input, size_t count,
                                 const double** out, size_t* rows) {
  CHECK(count == 2);
  double* derivatives = userdata;
  derivatives[0] = 2 * input[0].value * input[0].derivative;
  derivatives[1] = datamunge_autodiff_Dual_mul(input[0], input[1]).derivative;
  *out = derivatives;
  *rows = input[0].derivative ? 2 : 1;
  return DATAMUNGE_OK;
}

static datamunge_status abort_gradient(void* userdata, const datamunge_autodiff_Dual* input, size_t count,
                                       datamunge_autodiff_Dual* out) {
  (void)userdata;
  (void)input;
  (void)count;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "evaluation stopped");
}

int main(void) {
  const double x[] = {2, 3};
  double value = 0, grad[2], hessian[4], work[2];
  size_t calls = 0;
  CHECK_OK(datamunge_autodiff_derivative(cubic, NULL, 2, &value));
  CHECK(value == 12);
  CHECK_OK(datamunge_autodiff_gradient_forward(product, &calls, x, 2, grad));
  CHECK(calls == 2 && grad[0] == 3 && grad[1] == 2);
  CHECK_OK(datamunge_autodiff_gradient_reverse(reverse_product, NULL, x, 2, &value, grad));
  CHECK(value == 6 && grad[0] == 3 && grad[1] == 2);
  CHECK_OK(datamunge_autodiff_hessian(mixed, NULL, x, 2, hessian));
  CHECK(hessian[0] == 6 && hessian[1] == 4 && hessian[2] == 4 && hessian[3] == 0);
  double* result = NULL;
  size_t rows = 0;
  CHECK_OK(datamunge_autodiff_jacobian_forward(jacobian, work, x, 2, &result, &rows));
  CHECK(rows == 2 && result[0] == 4 && result[1] == 0 && result[2] == 3 && result[3] == 0);
  datamunge_free(result);
  CHECK_OK(datamunge_autodiff_jacobian_forward(NULL, NULL, NULL, 0, &result, &rows));
  CHECK(rows == 0 && result == NULL);
  CHECK_STATUS(datamunge_autodiff_gradient_forward(abort_gradient, NULL, x, 2, grad), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "evaluation stopped");
  return check_finish();
}
