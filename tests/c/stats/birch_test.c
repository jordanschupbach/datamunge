/* C tests for stats/birch (CF-tree insertion, snapshots, Ward clustering and prediction). */
#include <datamunge/stats/birch.h>

#include "../check.h"

#include <stdint.h>

int main(void) {
  datamunge_stats_BirchOptions     o = datamunge_stats_BirchOptions_default();
  datamunge_stats_Birch *          t = NULL, *snap = NULL;
  datamunge_stats_BirchSummaries   s;
  datamunge_stats_BirchTreeEntries e;
  datamunge_stats_BirchPartition   p;
  const double x[3] = {0, 0.1, 4}, wide[6] = {0, 4, 8, 0.05, 4.05, 8.05}, bad[1] = {1.0 / 0.0};
  size_t       labels[2];

  CHECK(o.threshold == 0.5 && o.branching_factor == 50);
  o.branching_factor = 1;
  CHECK_STATUS(datamunge_stats_Birch_create(1, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BIRCH: invalid feature width, radius threshold or branching factor");
  o.branching_factor = 50;
  CHECK_OK(datamunge_stats_Birch_create(1, &o, &t));
  CHECK(datamunge_stats_Birch_height(t) == 0 && datamunge_stats_Birch_observations(t) == 0);

  /* 0 and 0.1 share a leaf feature (radius 0.05); 4 starts a new one. */
  CHECK_OK(datamunge_stats_Birch_partial_fit(t, datamunge_cmat_f64_of(x, 3, 1)));
  CHECK(datamunge_stats_Birch_observations(t) == 3 && datamunge_stats_Birch_height(t) == 1);
  CHECK_OK(datamunge_stats_Birch_leaf_summaries(t, &s));
  CHECK(s.size == 2 && s.counts[0] == 2 && s.counts[1] == 1);
  CHECK_NEAR(s.centroids[0], 0.05, 1e-15);
  CHECK_NEAR((double)s.radii[0], 0.05, 1e-15);
  datamunge_stats_BirchSummaries_free(&s);

  /* Snapshots are independent; a rejected batch leaves the tree unchanged. */
  CHECK_OK(datamunge_stats_Birch_clone(t, &snap));
  CHECK_OK(datamunge_stats_Birch_partial_fit(snap, datamunge_cmat_f64_of(x, 1, 1)));
  CHECK(datamunge_stats_Birch_observations(snap) == 4 && datamunge_stats_Birch_observations(t) == 3);
  CHECK_STATUS(datamunge_stats_Birch_partial_fit(t, datamunge_cmat_f64_of(bad, 1, 1)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BIRCH: invalid input data shape or values");
  CHECK_STATUS(datamunge_stats_Birch_partial_fit(t, datamunge_cmat_f64_of(wide, 3, 2)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_stats_Birch_observations(t) == 3);
  datamunge_stats_Birch_free(snap);

  /* Ward into one cluster pools everything; into two separates 4. */
  CHECK_OK(datamunge_stats_Birch_cluster_leaves(t, 1, &p));
  CHECK(p.clusters.size == 1 && p.clusters.counts[0] == 3);
  datamunge_stats_BirchPartition_free(&p);
  CHECK_OK(datamunge_stats_Birch_cluster_leaves(t, 2, &p));
  CHECK(p.leaf_labels[0] == 0 && p.leaf_labels[1] == 1);
  {
    const double* centroids[2] = {p.leaves.centroids, p.leaves.centroids + 1};
    const size_t  sizes[2]     = {1, 1};
    const double  q[2]         = {3.5, -1};
    CHECK_OK(datamunge_stats_birch_predict(centroids, sizes, 2, p.leaf_labels, 2, 2, datamunge_cmat_f64_of(q, 2, 1),
                                           labels));
    CHECK(labels[0] == 1 && labels[1] == 0);
    CHECK_STATUS(datamunge_stats_birch_predict(centroids, sizes, 2, p.leaf_labels, 2, 1,
                                               datamunge_cmat_f64_of(q, 2, 1), labels),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "BIRCH: invalid partition centroid or label");
  }
  datamunge_stats_BirchPartition_free(&p);
  CHECK_STATUS(datamunge_stats_Birch_cluster_leaves(t, 3, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BIRCH: cluster count is outside the leaf count");
  datamunge_stats_Birch_free(t);

  /* Branching factor 2 forces a split: height 2, five entries (documented example). */
  o.threshold        = 0.2;
  o.branching_factor = 2;
  CHECK_OK(datamunge_stats_Birch_create(1, &o, &t));
  CHECK_OK(datamunge_stats_Birch_partial_fit(t, datamunge_cmat_f64_of(wide, 3, 1)));
  CHECK(datamunge_stats_Birch_height(t) == 2);
  CHECK_OK(datamunge_stats_Birch_tree_entries(t, &e));
  CHECK(e.features.size == 5);
  CHECK(e.entries[0].depth == 0 && e.entries[0].parent == SIZE_MAX && !e.entries[0].leaf);
  CHECK(e.entries[1].depth == 1 && e.entries[1].parent == 0 && e.entries[1].leaf_index == 0);
  datamunge_stats_BirchTreeEntries_free(&e);
  datamunge_stats_Birch_free(t);
  return check_finish();
}
