/** @file cuthill_mckee_test.c
 *  @brief The C Cuthill-McKee ordering: path relabelling, traces, metrics, coordinates, bands, errors. */
#include <datamunge/algorithms/cuthill_mckee.h>

#include "../check.h"

int main(void) {
  /* Path 2-0-3-1 with a loop and a duplicate: CM from vertex 2 (degree 1, smaller id than 1). */
  size_t off[] = {0, 3, 4, 5, 8};
  int ent[] = {2, 3, 0, 3, 0, 1, 0, 3};
  datamunge_algorithms_SparsePattern g = {4, off, ent};
  int order[4];
  CHECK_OK(datamunge_algorithms_cuthill_mckee(&g, false, order));
  CHECK(order[0] == 1 && order[1] == 3 && order[2] == 0 && order[3] == 2);
  CHECK_OK(datamunge_algorithms_cuthill_mckee(&g, true, order));
  CHECK(order[0] == 2 && order[3] == 1);

  datamunge_algorithms_CuthillMcKeeTrace t;
  CHECK_OK(datamunge_algorithms_cuthill_mckee_trace(&g, false, 0, 0, &t));
  CHECK(t.root_count == 1 && t.roots[0] == 1 && t.adjacency_scans == 6 && t.neighbor_enqueues == 3);
  CHECK(t.level[2] == 3 && t.parent[2] == 0 && t.parent[1] == 1 && t.degree[0] == 2);
  CHECK(t.steps[0].vertex == 1 && t.steps[0].count == 1 && t.enqueued[t.steps[0].first] == 3);
  CHECK(t.position[1] == 0 && t.position[2] == 3);
  datamunge_algorithms_CuthillMcKeeTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_cuthill_mckee_trace(&g, false, 3, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CM: complete trace cap exceeded");

  /* The identity order of the path 2-0-3-1 has bandwidth 3; the CM order has bandwidth 1. */
  const int identity[] = {0, 1, 2, 3};
  datamunge_algorithms_SymmetricPatternMetrics m;
  CHECK_OK(datamunge_algorithms_symmetric_pattern_metrics(&g, identity, 4, &m));
  CHECK(m.bandwidth == 3 && m.edges == 3 && m.lower_profile == 5 && m.upper_profile == 5);
  datamunge_algorithms_SymmetricPatternMetrics_free(&m);
  CHECK_OK(datamunge_algorithms_cuthill_mckee(&g, false, order));
  CHECK_OK(datamunge_algorithms_symmetric_pattern_metrics(&g, order, 4, &m));
  CHECK(m.bandwidth == 1 && m.lower_profile == 3);
  datamunge_algorithms_SymmetricPatternMetrics_free(&m);

  datamunge_algorithms_SparsePattern p;
  CHECK_OK(datamunge_algorithms_permute_symmetric_pattern(&g, order, 4, &p));
  CHECK(p.offsets[1] == 1 && p.entries[0] == 1 && p.offsets[4] == 6);
  datamunge_algorithms_SparsePattern_free(&p);

  datamunge_algorithms_SymmetricPatternCoordinates c;
  CHECK_OK(datamunge_algorithms_symmetric_pattern_coordinates(&g, order, 4, true, &c));
  CHECK(c.size == 10 && c.row[0] == 0 && c.column[0] == 0 && c.column[1] == 1);
  datamunge_algorithms_SymmetricPatternCoordinates_free(&c);

  int pos[4];
  const int bad_order[] = {0, 0, 1, 2};
  CHECK_STATUS(datamunge_algorithms_inverse_ordering(bad_order, 4, pos), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CM: invalid permutation");
  CHECK_STATUS(datamunge_algorithms_symmetric_pattern_metrics(&g, identity, 3, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CM: order size mismatch");
  ent[0] = 4;
  CHECK_STATUS(datamunge_algorithms_cuthill_mckee(&g, false, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CM: invalid endpoint");
  ent[0] = 1;
  CHECK_STATUS(datamunge_algorithms_cuthill_mckee(&g, false, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CM: asymmetric pattern");

  CHECK_OK(datamunge_algorithms_symmetric_band_pattern(5, 2, 0, &p));
  CHECK(p.offsets[5] == 14 && p.offsets[1] == 2 && p.entries[0] == 1 && p.entries[1] == 2);
  datamunge_algorithms_SparsePattern_free(&p);
  CHECK_STATUS(datamunge_algorithms_symmetric_band_pattern(5, 2, 13, &p), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CM: complete pattern cap exceeded");
  return check_finish();
}
