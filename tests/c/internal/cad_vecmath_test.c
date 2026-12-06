#include "../check.h"
#include "../../../src/datamunge/cad/detail/vecmath.h"

static void check_vector(datamunge_cad_Vector3 v, float x, float y, float z) {
  CHECK_NEAR(v.x, x, 1e-6);
  CHECK_NEAR(v.y, y, 1e-6);
  CHECK_NEAR(v.z, z, 1e-6);
}

int main(void) {
  const datamunge_cad_Vector3 a = {3, 4, 0};
  const datamunge_cad_Vector3 b = {-1, 2, 3};
  check_vector(datamunge_cad_Vector3Add(a, b), 2, 6, 3);
  check_vector(datamunge_cad_Vector3Subtract(a, b), 4, 2, -3);
  check_vector(datamunge_cad_Vector3Scale(a, 2), 6, 8, 0);
  CHECK(datamunge_cad_Vector3DotProduct(a, b) == 5);
  check_vector(datamunge_cad_Vector3CrossProduct(a, b), 12, -9, 10);
  CHECK(datamunge_cad_Vector3Length(a) == 5);
  check_vector(datamunge_cad_Vector3Normalize(a), 0.6f, 0.8f, 0);
  const datamunge_cad_Vector3 zero = {-0.0f, 0, -0.0f};
  const datamunge_cad_Vector3 unchanged = datamunge_cad_Vector3Normalize(zero);
  CHECK(signbit(unchanged.x) && !signbit(unchanged.y) && signbit(unchanged.z));
  CHECK(datamunge_cad_Vector3Distance(a, b) == sqrtf(29));
  check_vector(datamunge_cad_Vector3Min(a, b), -1, 2, 0);
  check_vector(datamunge_cad_Vector3Max(a, b), 3, 4, 3);
  CHECK(datamunge_cad_Lerp(2, 6, 1.5f) == 8);
  CHECK_NEAR(180.0f * DATAMUNGE_CAD_DEG2RAD, DATAMUNGE_CAD_PI, 1e-6);
  CHECK_NEAR(DATAMUNGE_CAD_PI * DATAMUNGE_CAD_RAD2DEG, 180.0f, 1e-5);
  const datamunge_cad_Vector3 x_axis = {1, 0, 0};
  const datamunge_cad_Vector3 z_axis = {0, 0, 2};
  const float quarter_turn = DATAMUNGE_CAD_PI * 0.5f;
  check_vector(datamunge_cad_Vector3RotateByAxisAngle(x_axis, z_axis, quarter_turn), 0, 1, 0);

  const datamunge_cad_Vector2 p = {5, 8}, q = {2, 4};
  const datamunge_cad_Vector2 d = datamunge_cad_Vector2Subtract(p, q);
  CHECK(d.x == 3 && d.y == 4);
  CHECK(datamunge_cad_Vector2DotProduct(p, q) == 42);
  CHECK(datamunge_cad_Vector2Distance(p, q) == 5);

  const datamunge_cad_Matrix i = datamunge_cad_MatrixIdentity();
  check_vector(datamunge_cad_Vector3Transform(a, i), 3, 4, 0);
  const datamunge_cad_Matrix scale = datamunge_cad_MatrixScale(2, 3, 4);
  const datamunge_cad_Matrix move = datamunge_cad_MatrixTranslate(7, -5, 6);
  const datamunge_cad_Matrix transform = datamunge_cad_MatrixMultiply(scale, move);
  const datamunge_cad_Vector3 placed = datamunge_cad_Vector3Transform(b, transform);
  check_vector(placed, 5, 1, 18);
  check_vector(datamunge_cad_Vector3TransformDirection(b, transform), -2, 6, 12);
  check_vector(datamunge_cad_Vector3Transform(placed, datamunge_cad_MatrixInvert(transform)), -1, 2, 3);
  const datamunge_cad_Matrix singular = datamunge_cad_MatrixInvert(datamunge_cad_MatrixScale(0, 1, 1));
  check_vector(datamunge_cad_Vector3Transform(a, singular), 0, 0, 0);
  const datamunge_cad_Vector3 euler = {0, 0, quarter_turn};
  check_vector(datamunge_cad_Vector3Transform(x_axis, datamunge_cad_MatrixRotateXYZ(euler)), 0, -1, 0);

  const datamunge_cad_Matrix perspective = datamunge_cad_MatrixPerspective(quarter_turn, 2, 1, 3);
  CHECK_NEAR(perspective.m0, 0.5f, 1e-6);
  CHECK_NEAR(perspective.m5, 1, 1e-6);
  CHECK(perspective.m10 == -2 && perspective.m11 == -1 && perspective.m14 == -3 && perspective.m15 == 0);
  const datamunge_cad_Matrix ortho = datamunge_cad_MatrixOrtho(0, 4, 0, 8, 1, 5);
  const datamunge_cad_Vector3 corner = {4, 8, -5};
  check_vector(datamunge_cad_Vector3Transform(corner, ortho), 1, 1, 1);
  const datamunge_cad_Vector3 eye = {0, 0, 4}, up = {0, 1, 0};
  const datamunge_cad_Matrix view = datamunge_cad_MatrixLookAt(eye, zero, up);
  check_vector(datamunge_cad_Vector3Transform(eye, view), 0, 0, 0);
  check_vector(datamunge_cad_Vector3Transform(zero, view), 0, 0, -4);

  const datamunge_cad_Color c = {13, 22, 44, 170};
  const datamunge_cad_Color half = datamunge_cad_Fade(c, 0.5f);
  CHECK(half.r == c.r && half.g == c.g && half.b == c.b && half.a == 127);
  CHECK(datamunge_cad_Fade(c, -1).a == 0);
  CHECK(datamunge_cad_ColorAlpha(c, 3).a == 255);
  CHECK(datamunge_cad_Fade(c, NAN).a == 0);
  return check_finish();
}
