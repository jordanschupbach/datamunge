/** @file terrain_search_test.c
 *  @brief The C terrain searches: step costs, heuristics, A*, best-first, beam, beam-stack,
 *         Dijkstra, edges and table conversion. */
#include <datamunge/algorithms/terrain_search.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* 3 x 3 grid with a hill in the middle. */
  const double elev[9] = {0, 0, 0, 0, 5, 0, 0, 0, 0};
  datamunge_algorithms_TerrainGrid g = {3, 3, elev, 9, 1.0, 1.0};
  double c = 0;
  CHECK_OK(datamunge_algorithms_terrain_step_cost(&g, 0, 1, &c));
  CHECK(c == 1.0);
  CHECK_OK(datamunge_algorithms_terrain_step_cost(&g, 0, 4, &c));
  CHECK(c == sqrt(2.0) + 5.0);
  CHECK_STATUS(datamunge_algorithms_terrain_step_cost(&g, 0, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "terrain_step_cost: cells are not neighbours");
  CHECK_STATUS(datamunge_algorithms_terrain_step_cost(&g, 0, 9, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "terrain search: to out of range");
  CHECK_OK(datamunge_algorithms_terrain_heuristic(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, &c));
  CHECK_NEAR(c, 2 * sqrt(2.0), 1e-15);

  datamunge_algorithms_TerrainPath p;
  CHECK_OK(datamunge_algorithms_terrain_a_star(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, 1.0, 1, &p));
  CHECK(p.found && p.path[0] == 0 && p.path[p.path_size - 1] == 8);
  CHECK_NEAR(p.cost, 2 + sqrt(2.0), 1e-12); /* around the hill: two straight steps and one diagonal */
  CHECK(p.ascent == 0 && p.expansion_count >= p.path_size);
  datamunge_algorithms_TerrainPath_free(&p);
  CHECK_STATUS(datamunge_algorithms_terrain_a_star(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, 0.5, 1, &p),
               DATAMUNGE_INVALID_ARGUMENT);

  double to_go[9], from[9];
  CHECK_OK(datamunge_algorithms_terrain_cost_to_go(&g, 8, to_go));
  CHECK_OK(datamunge_algorithms_terrain_cost_from(&g, 0, from));
  CHECK_NEAR(to_go[0], 2 + sqrt(2.0), 1e-12);
  CHECK_NEAR(from[8], 2 + sqrt(2.0), 1e-12);
  CHECK(to_go[8] == 0 && from[0] == 0);

  const double zero[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_terrain_best_first(&g, 0, 8, zero, 9, 1.0, &p));
  CHECK(p.found);
  CHECK_NEAR(p.cost, 2 + sqrt(2.0), 1e-12);
  datamunge_algorithms_TerrainPath_free(&p);
  CHECK_STATUS(datamunge_algorithms_terrain_best_first(&g, 0, 8, zero, 8, 1.0, &p), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_TerrainBeamResult b;
  CHECK_OK(datamunge_algorithms_terrain_beam_search(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, 8,
                                                    DATAMUNGE_ALGORITHMS_BEAM_COST_PLUS_HEURISTIC, 0, &b));
  CHECK(b.best.found && b.layers >= 2 && b.incumbent_count >= 1);
  CHECK_NEAR(b.best.cost, 2 + sqrt(2.0), 1e-12);
  datamunge_algorithms_TerrainBeamResult_free(&b);
  CHECK_STATUS(datamunge_algorithms_terrain_beam_search(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, 0,
                                                        DATAMUNGE_ALGORITHMS_BEAM_HEURISTIC, 0, &b),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_TerrainBeamStackResult s;
  CHECK_OK(datamunge_algorithms_terrain_beam_stack_search(&g, 0, 8, DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE, 1, INFINITY,
                                                          0, 0, &s));
  CHECK(s.best.found && s.exhausted);
  CHECK_NEAR(s.best.cost, 2 + sqrt(2.0), 1e-12); /* beam-stack is complete: optimal even at width 1 */
  datamunge_algorithms_TerrainBeamStackResult_free(&s);

  datamunge_algorithms_TerrainEdge* e = NULL;
  size_t ne = 0;
  CHECK_OK(datamunge_algorithms_terrain_edges(&g, &e, &ne));
  CHECK(ne == 40); /* 4 corners * 3 + 4 edges * 5 + centre * 8 */
  datamunge_free(e);
  CHECK_OK(datamunge_algorithms_terrain_energy_edges(&g, 1.0, &e, &ne));
  CHECK(ne == 40);
  for (size_t i = 0; i < ne; ++i)
    if (e[i].from == 4 && e[i].to == 5) CHECK(e[i].cost == 1.0 - 5.0);
  datamunge_free(e);

  const double xs[] = {1, 0, 1, 0}, ys[] = {0, 0, 1, 1}, zs[] = {3, 1, 4, 2};
  size_t rows = 0, cols = 0, cells[4];
  double cs = 0, out[4];
  CHECK_OK(datamunge_algorithms_terrain_frame_axes(xs, NULL, ys, NULL, 4, &rows, &cols, &cs, cells));
  CHECK(rows == 2 && cols == 2 && cs == 1.0 && cells[0] == 2 && cells[3] == 1);
  CHECK_OK(datamunge_algorithms_terrain_frame_fill(cells, zs, NULL, 4, out));
  CHECK(out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
  const double ys2[] = {0, 0, 2, 2};
  CHECK_STATUS(datamunge_algorithms_terrain_frame_axes(xs, NULL, ys2, NULL, 4, &rows, &cols, &cs, cells),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "terrain_from_frame: x and y spacing must be equal");
  return check_finish();
}
