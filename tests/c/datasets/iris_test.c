#include <datamunge/datasets/iris.h>

#include "../check.h"

int main(void) {
  const datamunge_datasets_IrisData iris = datamunge_datasets_iris_data();
  CHECK(iris.rows == 150);
  CHECK(iris.sepal_length[0] == 5.1 && iris.sepal_width[0] == 3.5);
  CHECK(iris.petal_length[50] == 4.7 && iris.petal_width[149] == 1.8);
  size_t count[4] = {0};
  double length   = 0;
  for (size_t i = 0; i < iris.rows; ++i) {
    const datamunge_datasets_IrisSpecies species = datamunge_datasets_iris_species(i);
    ++count[species];
    length += iris.sepal_length[i];
  }
  CHECK(count[0] == 50 && count[1] == 50 && count[2] == 50 && !count[3]);
  CHECK(fabs(length - 876.5) < 1e-10);
  CHECK(datamunge_datasets_iris_species(49) == DATAMUNGE_DATASETS_IRIS_SETOSA);
  CHECK(datamunge_datasets_iris_species(50) == DATAMUNGE_DATASETS_IRIS_VERSICOLOR);
  CHECK(datamunge_datasets_iris_species(100) == DATAMUNGE_DATASETS_IRIS_VIRGINICA);
  CHECK(datamunge_datasets_iris_species(150) == DATAMUNGE_DATASETS_IRIS_UNKNOWN);
  const datamunge_text name =
      datamunge_datasets_iris_species_name(DATAMUNGE_DATASETS_IRIS_VERSICOLOR);
  CHECK(name.size == 10 && memcmp(name.data, "versicolor", name.size) == 0);
  CHECK(datamunge_datasets_iris_species_name(DATAMUNGE_DATASETS_IRIS_UNKNOWN).size == 0);
  return check_finish();
}
