/** @file penguins_test.c
 *  @brief Check the original order, measured values and missing cells. */
#include <datamunge/datasets/penguins.h>
#include "../check.h"

int main(void) {
  const datamunge_datasets_PenguinData data = datamunge_datasets_penguins_data();
  CHECK(data.rows == 344);
  if (data.rows == 344) {
    CHECK_STR(data.species[0], "Adelie");
    CHECK_STR(data.island[0], "Torgersen");
    CHECK(data.bill_length[0] == 39.1);
    CHECK(data.bill_depth[0] == 18.7);
    CHECK(data.flipper_length[0] == 181);
    CHECK(data.body_mass[0] == 3750);
    CHECK_STR(data.sex[0], "male");
    CHECK(data.year[0] == 2007);
    CHECK(isnan(data.bill_length[3]) && isnan(data.bill_depth[3]));
    CHECK(isnan(data.flipper_length[3]) && isnan(data.body_mass[3]));
    CHECK(data.sex[3] == NULL);
    CHECK_STR(data.species[343], "Chinstrap");
    CHECK_STR(data.island[343], "Dream");
  }
  const double* measurements[] = {data.bill_length, data.bill_depth, data.flipper_length, data.body_mass};
  size_t missing[4] = {0}, missing_sex = 0;
  for (size_t row = 0; row < data.rows; ++row) {
    CHECK(data.species[row] && data.island[row]);
    CHECK(data.year[row] >= 2007 && data.year[row] <= 2009);
    missing_sex += data.sex[row] == NULL;
    for (size_t col = 0; col < 4; ++col) missing[col] += isnan(measurements[col][row]) != 0;
  }
  for (size_t col = 0; col < 4; ++col) CHECK(missing[col] == 2);
  CHECK(missing_sex == 11);
  return check_finish();
}
