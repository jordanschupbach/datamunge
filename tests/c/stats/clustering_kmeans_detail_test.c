/* C tests for the private src/datamunge/stats/clustering_kmeans_detail.h. */
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../../../src/datamunge/stats/clustering_kmeans_detail.h"
#include "../check.h"

int main(void) {
  /* Rows (1, 10), (3, 14), (0, 6): differences from row 0 up to 4 in magnitude. */
  const double X[6] = {1, 10, 3, 14, 0, 6};
  long double v[6], scale = -1;
  datamunge_stats_detail_scale_clustering_data(X, 3, 2, v, &scale);
  CHECK(scale == 4.0L);
  CHECK(v[0] == 0.0L && v[1] == 0.0L && v[2] == 0.5L && v[3] == 1.0L && v[4] == -0.25L && v[5] == -1.0L);

  /* Identical rows: zero scale leaves zero differences. */
  {
    const double same[4] = {2, 2, 2, 2};
    long double w[4];
    datamunge_stats_detail_scale_clustering_data(same, 2, 2, w, &scale);
    CHECK(scale == 0.0L && w[0] == 0.0L && w[3] == 0.0L);
  }
  /* An infinite coordinate: rescaled by the largest |coordinate|. */
  {
    const double inf[2] = {1, INFINITY};
    long double w[2];
    datamunge_stats_detail_scale_clustering_data(inf, 2, 1, w, &scale);
    CHECK(isinf(scale));
  }

  /* Two well separated groups get two labels. */
  {
    const double P[12] = {0, 0, 0.1, 0, 0, 0.1, 10, 10, 10.1, 10, 10, 10.1};
    long double w[12];
    size_t* labels = NULL;
    size_t count = 0;
    datamunge_stats_KMeansOptions o = datamunge_stats_kmeans_defaults();
    datamunge_stats_detail_scale_clustering_data(P, 6, 2, w, &scale);
    CHECK_OK(datamunge_stats_detail_matrix_kmeans(w, 6, 2, scale, 2, o, &labels, &count));
    CHECK(count == 6);
    if (count == 6) {
      CHECK(labels[0] == labels[1] && labels[1] == labels[2]);
      CHECK(labels[3] == labels[4] && labels[4] == labels[5]);
      CHECK(labels[0] != labels[3]);
    }
    datamunge_free(labels);
    CHECK_STATUS(datamunge_stats_detail_matrix_kmeans(w, 6, 2, scale, 0, o, &labels, &count),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_detail_matrix_kmeans(w, 6, 0, scale, 2, o, &labels, &count),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  return check_finish();
}
