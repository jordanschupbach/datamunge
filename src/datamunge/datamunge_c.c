/** @file datamunge_c.c
 *  @brief The template's demonstration C API (datamunge_c.h), in C. The C++ functions of the
 *         same names in datamunge.cpp call these. */
#include <datamunge/datamunge_c.h>

#include <stdio.h>

void datamunge_hello(void) {
  fputs("Hello datamunge\n", stdout);
  fflush(stdout);
}

void datamunge_make_dvector(double a, double b, double c, double* out3) {
  out3[0] = a;
  out3[1] = b;
  out3[2] = c;
}

double datamunge_sum_dvector(const double* values, size_t len) {
  double sum = 0.0;
  for (size_t i = 0; i < len; i++) sum += values[i];
  return sum;
}

datamunge_dpair datamunge_make_dpair(double a, double b) {
  datamunge_dpair p;
  p.first = a;
  p.second = b;
  return p;
}

double datamunge_sum_dpair(datamunge_dpair values) {
  return values.first + values.second;
}

double datamunge_call_double_cb(double x, datamunge_double_cb cb, void* userdata) {
  return cb ? cb(x, userdata) : x;
}

void datamunge_map_dvector_cb(const double* values, size_t len, double* out, datamunge_double_cb cb, void* userdata) {
  if (!values || !out) return;
  for (size_t i = 0; i < len; i++) out[i] = cb ? cb(values[i], userdata) : values[i];
}
