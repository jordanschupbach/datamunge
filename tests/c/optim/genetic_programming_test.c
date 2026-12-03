/* C tests for datamunge/optim/genetic_programming.h. */
#include <datamunge/optim/genetic_programming.h>

#include <float.h>
#include <math.h>

#include "../check.h"

/* Mean absolute error against y = x^2 + 1 on a few points, counting calls. */
static datamunge_status fit(void* user, size_t inputs, const datamunge_optim_ProgramInstruction* in, size_t count,
                            size_t output, double* loss) {
  ++*(size_t*)user;
  double s = 0;
  for (int k = -2; k <= 2; ++k) {
    const double x = 0.5 * k;
    double y;
    DATAMUNGE_TRY(datamunge_optim_genetic_program_evaluate(inputs, in, count, output, &x, 1, &y));
    s += fabs(y - (x * x + 1));
  }
  *loss = s;
  return DATAMUNGE_OK;
}

static datamunge_status infinite(void* user, size_t inputs, const datamunge_optim_ProgramInstruction* in,
                                 size_t count, size_t output, double* loss) {
  (void)user;
  (void)inputs;
  (void)in;
  (void)count;
  (void)output;
  *loss = INFINITY;
  return DATAMUNGE_OK;
}

int main(void) {
  /* x*x + 1 with a protected division by zero returning the numerator. */
  datamunge_optim_ProgramInstruction p[4] = {{DATAMUNGE_OPTIM_PROGRAM_MULTIPLY, 0, 0, 0},
                                             {DATAMUNGE_OPTIM_PROGRAM_CONSTANT, 7, 9, 1},
                                             {DATAMUNGE_OPTIM_PROGRAM_ADD, 1, 2, 0},
                                             {DATAMUNGE_OPTIM_PROGRAM_SINE, 3, 5, 0}};
  CHECK_OK(datamunge_optim_genetic_program_validate(1, p, 4, 3));
  CHECK(p[1].first == 0 && p[1].second == 0 && p[3].second == 0 && p[3].first == 3);
  const double x = 3;
  double y;
  CHECK_OK(datamunge_optim_genetic_program_evaluate(1, p, 4, 3, &x, 1, &y));
  CHECK(y == 10);
  CHECK_OK(datamunge_optim_genetic_program_evaluate(1, p, 4, 4, &x, 1, &y));
  CHECK_NEAR(y, sin(10.0), 1e-15);
  datamunge_optim_ProgramInstruction d[2] = {{DATAMUNGE_OPTIM_PROGRAM_CONSTANT, 0, 0, 0},
                                             {DATAMUNGE_OPTIM_PROGRAM_DIVIDE, 0, 1, 0}};
  CHECK_OK(datamunge_optim_genetic_program_validate(1, d, 2, 2));
  CHECK_OK(datamunge_optim_genetic_program_evaluate(1, d, 2, 2, &x, 1, &y));
  CHECK(y == 3);
  const double big = DBL_MAX;
  datamunge_optim_ProgramInstruction m[1] = {{DATAMUNGE_OPTIM_PROGRAM_MULTIPLY, 0, 0, 0}};
  CHECK_OK(datamunge_optim_genetic_program_evaluate(1, m, 1, 1, &big, 1, &y));
  CHECK(y == DBL_MAX); /* saturated */

  CHECK_STATUS(datamunge_optim_genetic_program_validate(0, NULL, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid genetic program input or output size");
  datamunge_optim_ProgramInstruction bad[1] = {{DATAMUNGE_OPTIM_PROGRAM_ADD, 0, 1, 0}};
  CHECK_STATUS(datamunge_optim_genetic_program_validate(1, bad, 1, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid genetic program instruction");
  bad[0].operation = 9;
  CHECK_STATUS(datamunge_optim_genetic_program_validate(1, bad, 1, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Unknown program operation");
  const double nan_input = NAN;
  CHECK_STATUS(datamunge_optim_genetic_program_evaluate(1, p, 4, 3, &nan_input, 1, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid genetic program input values");
  CHECK_STATUS(datamunge_optim_genetic_program_evaluate(1, NULL, 0, 1, &x, 1, &y), DATAMUNGE_OUT_OF_RANGE);

  for (int method = 0; method <= DATAMUNGE_OPTIM_PROGRAM_SEARCH_GENE_EXPRESSION; ++method) {
    datamunge_optim_ProgramSearchOptions o = datamunge_optim_ProgramSearchOptions_default();
    CHECK(o.evaluations == 1000 && o.seed == 42 && o.size == 6 && o.population == 32);
    o.method = method;
    o.evaluations = 333;
    size_t calls = 0, calls2 = 0;
    datamunge_optim_ProgramSearchResult r, r2;
    CHECK_OK(datamunge_optim_genetic_programming_search(fit, &calls, &o, &r));
    CHECK(calls == 333 && r.evaluations == 333 && r.inputs == 1);
    CHECK(r.value <= 7.5); /* never worse than the zero constant scored first */
    double check;
    CHECK_OK(fit(&calls, r.inputs, r.instructions, r.instruction_count, r.output, &check));
    CHECK(check == r.value);
    CHECK_OK(datamunge_optim_genetic_programming_search(fit, &calls2, &o, &r2));
    CHECK(r2.value == r.value && r2.instruction_count == r.instruction_count && r2.output == r.output);
    datamunge_optim_ProgramSearchResult_free(&r);
    datamunge_optim_ProgramSearchResult_free(&r2);
    CHECK(r.instructions == NULL);
  }
  datamunge_optim_ProgramSearchOptions o = datamunge_optim_ProgramSearchOptions_default();
  datamunge_optim_ProgramSearchResult r;
  CHECK_STATUS(datamunge_optim_genetic_programming_search(NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid genetic programming options or objective");
  o.size = 13;
  CHECK_STATUS(datamunge_optim_genetic_programming_search(fit, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.size = 6;
  CHECK_STATUS(datamunge_optim_genetic_programming_search(infinite, NULL, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Genetic program objective must be finite");
  CHECK(r.instructions == NULL && r.evaluations == 0);
  return check_finish();
}
