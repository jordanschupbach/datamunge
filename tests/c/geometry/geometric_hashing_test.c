/** @file geometric_hashing_test.c
 *  @brief C tests for datamunge/geometry/geometric_hashing.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/geometric_hashing.h>

int main(void) {
  const datamunge_geometry_Point2D model[5] = {{0, 0}, {2, 0}, {0, 1}, {1.5, 1.7}, {-0.6, 0.4}};
  datamunge_geometry_GeoHashTable table;
  datamunge_geometry_GeoHashWork work;
  datamunge_geometry_GeoHashEvents ev;
  CHECK_OK(datamunge_geometry_build_geometric_hash(model, 5, 0.1, 0, &table, &work, &ev));
  CHECK(work.frame_attempts == 60 && work.degenerate_frames == 0 && work.insertions == 60);
  CHECK(table.bin_count > 0 && table.offsets[table.bin_count] == 60 && table.quant == 0.1);
  CHECK(ev.count == 120 && ev.events[0].kind == DATAMUNGE_GEOMETRY_GEO_HASH_BUILD_FRAME);
  CHECK(ev.events[1].kind == DATAMUNGE_GEOMETRY_GEO_HASH_INSERT && ev.events[1].count == 1);
  datamunge_geometry_GeoHashEvents_free(&ev);
  CHECK(ev.events == NULL);

  const datamunge_geometry_Point2D tr = {3, -1};
  datamunge_geometry_Point2D* scene = NULL;
  CHECK_OK(datamunge_geometry_geometric_transform(model, 5, 2.0, 0.5, tr, &scene));
  datamunge_geometry_GeoMatch m;
  CHECK_OK(datamunge_geometry_recognize(&table, model, 5, scene, 5, 1e-6, 2, 0, &m, &work, NULL));
  CHECK(m.found && m.votes == 3 && m.inliers == 5);
  CHECK_NEAR(m.scale, 2.0, 1e-12);
  CHECK_NEAR(m.angle, 0.5, 1e-12);
  CHECK_NEAR(m.translation.x, 3.0, 1e-12);
  CHECK_NEAR(m.translation.y, -1.0, 1e-12);
  CHECK(work.recoveries == 1 && work.model_points_checked == 5);
  CHECK_OK(datamunge_geometry_recognize(&table, model, 5, scene, 5, 1e-6, 2, 0, &m, &work, &ev));
  CHECK(ev.count > 0 && ev.events[ev.count - 1].kind == DATAMUNGE_GEOMETRY_GEO_HASH_DISTANCE);
  datamunge_geometry_GeoHashEvents_free(&ev);
  CHECK_STATUS(datamunge_geometry_recognize(&table, model, 5, scene, 5, 1e-6, 2, 10, &m, &work, &ev),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "geometric hashing: complete event quota/capacity");
  CHECK(ev.events == NULL && m.model_i == -1);
  CHECK_OK(datamunge_geometry_recognize(&table, model, 5, scene, 5, 1e-6, 4, 0, &m, &work, NULL));
  CHECK(!m.found && m.votes == 3);
  CHECK_STATUS(datamunge_geometry_recognize(&table, model, 5, scene, 5, -1, 2, 0, &m, &work, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "geometric hashing: finite nonnegative squared tolerance and positive votes required");
  CHECK_STATUS(datamunge_geometry_recognize(&table, model, 3, scene, 5, 1e-6, 2, 0, &m, &work, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric hashing: invalid table model basis");
  datamunge_free(scene);
  datamunge_geometry_GeoHashTable_free(&table);
  CHECK(table.keys == NULL);
  datamunge_geometry_GeoHashTable_free(NULL);

  datamunge_geometry_GeoHashFrame f;
  const datamunge_geometry_Point2D p = {1, 1}, b0 = {0, 0}, b1 = {2, 0};
  CHECK_OK(datamunge_geometry_geometric_hash_frame(p, b0, b1, &f));
  CHECK(f.valid && f.u == 0.5 && f.v == 0.5 && f.length_squared == 4.0);
  CHECK_OK(datamunge_geometry_geometric_hash_frame(p, b0, b0, &f));
  CHECK(!f.valid && f.u == 0.0);
  datamunge_geometry_GeoHashBin b;
  CHECK_OK(datamunge_geometry_geometric_hash_bin(-0.05, 0.25, 0.1, &b));
  CHECK(b.u == -1 && b.v == 2 && b.key == (((uint64_t)0xffffffffu << 32) | 2u));
  CHECK_STATUS(datamunge_geometry_geometric_hash_bin(1e300, 0, 0.1, &b), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "geometric hashing: signed bin capacity");
  CHECK_STATUS(datamunge_geometry_geometric_hash_bin(NAN, 0, 0.1, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_build_geometric_hash(model, 5, 0.0, 0, &table, &work, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric hashing: positive finite quant required");
  CHECK_STATUS(datamunge_geometry_geometric_transform(model, 5, 0.0, 0.0, tr, &scene), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric hashing: positive finite scale and finite angle required");
  return check_finish();
}
