/** @file geohash.c
 *  @brief Shared bisection kernel for encoding, tracing and decoding.
 */
#include <datamunge/algorithms/geohash.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GeohashBounds gh_bounds;
typedef datamunge_algorithms_GeohashBit gh_bit;

static const char gh_alphabet[] = "0123456789bcdefghjkmnpqrstuvwxyz";

/** @brief Sizes of the C++ trace records (for vector::max_size()). */
#define GH_CXX_BIT_SIZE 72
#define GH_CXX_EMISSION_SIZE 56

static datamunge_status gh_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "geohash: out of memory"); }

static gh_bounds gh_world(void) {
  gh_bounds b = {-90, 90, -180, 180};
  return b;
}

static datamunge_status gh_coordinates(double lat, double lon) {
  if (!isfinite(lat) || !isfinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "geohash: finite coordinates in latitude/longitude ranges required");
  return DATAMUNGE_OK;
}

static datamunge_status gh_count(int precision) {
  if (precision < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geohash: negative analysis precision");
  return DATAMUNGE_OK;
}

static datamunge_status gh_multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geohash: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status gh_increment(size_t* v) {
  if (*v == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geohash: work overflow");
  ++*v;
  return DATAMUNGE_OK;
}

static int gh_symbol(char c) {
  for (int i = 0; i < 32; ++i)
    if (gh_alphabet[i] == c) return i;
  return -1;
}

static datamunge_status gh_key_input(datamunge_text key) {
  for (size_t i = 0; i < key.size; ++i)
    if (gh_symbol(key.data[i]) < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geohash: invalid alphabet byte");
  return DATAMUNGE_OK;
}

static gh_bit gh_update(gh_bounds* bounds, bool longitude, double midpoint, bool upper) {
  double* lo = longitude ? &bounds->lon_lo : &bounds->lat_lo;
  double* hi = longitude ? &bounds->lon_hi : &bounds->lat_hi;
  gh_bit bit;
  memset(&bit, 0, sizeof bit);
  bit.longitude = longitude;
  bit.lower_before = *lo;
  bit.upper_before = *hi;
  bit.midpoint = midpoint;
  bit.upper = upper;
  if (upper) *lo = midpoint;
  else
    *hi = midpoint;
  bit.lower_after = *lo;
  bit.upper_after = *hi;
  return bit;
}

static datamunge_status gh_encode(double lat, double lon, int precision, datamunge_algorithms_GeohashTrace* trace,
                                  datamunge_algorithms_GeohashRun* result) {
  datamunge_algorithms_GeohashRun out;
  memset(&out, 0, sizeof out);
  out.bounds = gh_world();
  out.hash = (char*)datamunge_alloc((size_t)precision + 1);
  if (!out.hash) return gh_oom();
  out.hash[0] = '\0';
  datamunge_status st = DATAMUNGE_OK;
  bool longitude = true;
  int bit = 0, ch = 0;
  while ((int)out.length < precision) {
    const double lo = longitude ? out.bounds.lon_lo : out.bounds.lat_lo;
    const double hi = longitude ? out.bounds.lon_hi : out.bounds.lat_hi;
    const double midpoint = (lo + hi) / 2.0;
    const bool upper = (longitude ? lon : lat) >= midpoint;
    ch = upper ? (ch << 1) | 1 : (ch << 1);
    gh_bit actual = gh_update(&out.bounds, longitude, midpoint, upper);
    if ((st = gh_increment(&out.work.bisections)) != DATAMUNGE_OK) break;
    if ((st = gh_increment(longitude ? &out.work.longitude_steps : &out.work.latitude_steps)) != DATAMUNGE_OK) break;
    actual.step = out.work.bisections;
    actual.symbol_value = ch;
    actual.bit_in_symbol = bit;
    if (actual.lower_before == actual.lower_after && actual.upper_before == actual.upper_after) {
      if ((st = gh_increment(&out.work.unchanged_intervals)) != DATAMUNGE_OK) break;
      if (!out.first_unchanged_bit) out.first_unchanged_bit = actual.step;
    }
    if (actual.lower_after == actual.upper_after) {
      if ((st = gh_increment(&out.work.collapsed_intervals)) != DATAMUNGE_OK) break;
      if (!out.first_collapsed_bit) out.first_collapsed_bit = actual.step;
    }
    if (trace) {
      trace->bits[trace->bit_count++] = actual;
      ++trace->captured_records;
    }
    longitude = !longitude;
    if (++bit == 5) {
      out.hash[out.length++] = gh_alphabet[ch];
      out.hash[out.length] = '\0';
      if ((st = gh_increment(&out.work.emissions)) != DATAMUNGE_OK) break;
      if (trace) {
        datamunge_algorithms_GeohashEmission* e = &trace->emissions[trace->emission_count++];
        e->bit_step = out.work.bisections;
        e->characters = out.length;
        e->symbol_value = ch;
        e->symbol = out.hash[out.length - 1];
        e->bounds = out.bounds;
        ++trace->captured_records;
      }
      bit = 0;
      ch = 0;
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GeohashRun_free(&out);
    return st;
  }
  *result = out;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GeohashRun_free(datamunge_algorithms_GeohashRun* run) {
  if (!run) return;
  datamunge_free(run->hash);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_GeohashTrace_free(datamunge_algorithms_GeohashTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_GeohashRun_free(&trace->run);
  datamunge_free(trace->bits);
  datamunge_free(trace->emissions);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_geohash_encode(double lat, double lon, int precision,
                                                     datamunge_algorithms_GeohashRun* out) {
  DATAMUNGE_TRY(gh_coordinates(lat, lon));
  return gh_encode(lat, lon, precision < 0 ? 0 : precision, NULL, out);
}

datamunge_status datamunge_algorithms_geohash_encode_run(double lat, double lon, int precision,
                                                         datamunge_algorithms_GeohashRun* out) {
  DATAMUNGE_TRY(gh_coordinates(lat, lon));
  DATAMUNGE_TRY(gh_count(precision));
  return gh_encode(lat, lon, precision, NULL, out);
}

datamunge_status datamunge_algorithms_geohash_trace_records(int precision, size_t* out) {
  DATAMUNGE_TRY(gh_count(precision));
  size_t records = 0;
  DATAMUNGE_TRY(gh_multiply((size_t)precision, 6, &records));
  if (records == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geohash: initial record overflow");
  *out = records + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_geohash_encode_trace(double lat, double lon, int precision, size_t max_records,
                                                           datamunge_algorithms_GeohashTrace* out) {
  DATAMUNGE_TRY(gh_coordinates(lat, lon));
  DATAMUNGE_TRY(gh_count(precision));
  size_t records = 0, bits = 0;
  DATAMUNGE_TRY(datamunge_algorithms_geohash_trace_records(precision, &records));
  if (max_records && records > max_records) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geohash: whole record cap");
  DATAMUNGE_TRY(gh_multiply((size_t)precision, 5, &bits));
  if (bits > (size_t)PTRDIFF_MAX / GH_CXX_BIT_SIZE || (size_t)precision > (size_t)PTRDIFF_MAX / GH_CXX_EMISSION_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geohash: trace vector capacity");
  datamunge_algorithms_GeohashTrace t;
  memset(&t, 0, sizeof t);
  t.latitude = lat;
  t.longitude = lon;
  t.initial_bounds = gh_world();
  t.captured_records = 1;
  t.bits = (gh_bit*)datamunge_alloc((bits ? bits : 1) * sizeof(gh_bit));
  t.emissions = (datamunge_algorithms_GeohashEmission*)datamunge_alloc(
      ((size_t)precision ? (size_t)precision : 1) * sizeof(datamunge_algorithms_GeohashEmission));
  datamunge_status st = (!t.bits || !t.emissions) ? gh_oom() : gh_encode(lat, lon, precision, &t, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GeohashTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_geohash_decode(datamunge_text hash, datamunge_algorithms_GeohashCell* result) {
  DATAMUNGE_TRY(gh_key_input(hash));
  size_t total = 0;
  DATAMUNGE_TRY(gh_multiply(hash.size, 5, &total));
  datamunge_algorithms_GeohashCell out;
  memset(&out, 0, sizeof out);
  out.bounds = gh_world();
  bool longitude = true;
  for (size_t i = 0; i < hash.size; ++i) {
    const int value = gh_symbol(hash.data[i]);
    for (int position = 4; position >= 0; --position) {
      const double lo = longitude ? out.bounds.lon_lo : out.bounds.lat_lo;
      const double hi = longitude ? out.bounds.lon_hi : out.bounds.lat_hi;
      const gh_bit actual = gh_update(&out.bounds, longitude, (lo + hi) / 2.0, ((value >> position) & 1) != 0);
      if ((actual.lower_after == actual.lower_before && actual.upper_after == actual.upper_before) ||
          actual.lower_after == actual.upper_after)
        out.limited = true;
      if (longitude) ++out.longitude_bits;
      else
        ++out.latitude_bits;
      longitude = !longitude;
    }
  }
  out.latitude = (out.bounds.lat_lo + out.bounds.lat_hi) / 2.0;
  out.longitude = (out.bounds.lon_lo + out.bounds.lon_hi) / 2.0;
  out.latitude_span = out.bounds.lat_hi - out.bounds.lat_lo;
  out.longitude_span = out.bounds.lon_hi - out.bounds.lon_lo;
  *result = out;
  return DATAMUNGE_OK;
}

static double gh_span(double initial, size_t bits) {
  if (bits > (size_t)INT_MAX) return 0;
  return ldexp(initial, -(int)bits);
}

datamunge_status datamunge_algorithms_geohash_resolution(int precision, datamunge_algorithms_GeohashResolution* result) {
  DATAMUNGE_TRY(gh_count(precision));
  size_t total = 0;
  DATAMUNGE_TRY(gh_multiply((size_t)precision, 5, &total));
  datamunge_algorithms_GeohashResolution out;
  out.latitude_bits = total / 2;
  out.longitude_bits = total / 2 + total % 2;
  out.latitude_degrees = gh_span(180, out.latitude_bits);
  out.longitude_degrees = gh_span(360, out.longitude_bits);
  out.spans_positive = out.latitude_degrees > 0 && out.longitude_degrees > 0;
  *result = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_geohash_common_prefix(datamunge_text a, datamunge_text b, size_t* out) {
  DATAMUNGE_TRY(gh_key_input(a));
  DATAMUNGE_TRY(gh_key_input(b));
  const size_t m = a.size < b.size ? a.size : b.size;
  size_t n = 0;
  while (n < m && a.data[n] == b.data[n]) ++n;
  *out = n;
  return DATAMUNGE_OK;
}
