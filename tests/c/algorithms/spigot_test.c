/** @file spigot_test.c
 *  @brief C tests for the factorial-base e spigot. */
#include <datamunge/algorithms/spigot.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_SpigotOptions o = datamunge_algorithms_SpigotOptions_default();
  CHECK(o.max_digits == 4096 && o.max_column_updates == 20000000 && o.max_history_values == 1000000);
  datamunge_algorithms_SpigotRun r;
  CHECK_OK(datamunge_algorithms_spigot_e_run(5, &o, false, &r));
  CHECK_STR(r.digits, "2.71828");
  CHECK(r.digits_size == 7 && r.columns == 25 && r.column_updates == 5 * 24 && r.certified);
  CHECK(r.frequencies[2] == 2 && r.frequencies[8] == 2 && r.frequencies[7] == 1 && r.frequencies[1] == 1);
  CHECK(r.history == NULL && r.history_count == 0);
  datamunge_algorithms_SpigotRun_free(&r);
  CHECK(r.digits == NULL);

  CHECK_OK(datamunge_algorithms_spigot_e_run(30, &o, false, &r));
  CHECK_STR(r.digits, "2.718281828459045235360287471352");
  datamunge_algorithms_SpigotRun_free(&r);

  CHECK_OK(datamunge_algorithms_spigot_e_run(0, &o, true, &r));
  CHECK_STR(r.digits, "2.");
  CHECK(r.certified && r.history_count == 0 && r.column_updates == 0);
  datamunge_algorithms_SpigotRun_free(&r);

  CHECK_OK(datamunge_algorithms_spigot_e_run(3, &o, true, &r));
  CHECK(r.history_count == 3 && r.history[0].digit == 7 && r.history[2].index == 2 && r.history[2].digit == 8);
  /* remainders stay below their column base */
  int below = 1;
  for (size_t j = 0; j < r.history_count; ++j)
    for (size_t i = 2; i <= r.columns; ++i) {
      int v = r.history_remainders[j * (r.columns + 1) + i];
      if (v < 0 || v >= (int)i) below = 0;
    }
  CHECK(below);
  datamunge_algorithms_SpigotRun_free(&r);
  datamunge_algorithms_SpigotRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_spigot_e_run(-1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spigot: negative digits");
  CHECK_STATUS(datamunge_algorithms_spigot_e_run(4097, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spigot: digits");
  datamunge_algorithms_SpigotOptions p = {0, 10, 0};
  CHECK_STATUS(datamunge_algorithms_spigot_e_run(1, &p, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spigot: work policy");
  datamunge_algorithms_SpigotOptions h = {0, 0, 10};
  CHECK_STATUS(datamunge_algorithms_spigot_e_run(1, &h, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "spigot: history");
  CHECK_OK(datamunge_algorithms_spigot_e_run(1, &h, false, &r));
  datamunge_algorithms_SpigotRun_free(&r);
  return check_finish();
}
