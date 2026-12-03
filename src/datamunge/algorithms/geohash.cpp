/// @file geohash.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/geohash.h).
#include <datamunge/algorithms/geohash.h>
#include <datamunge/algorithms/geohash.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

GeohashBounds convert(const datamunge_algorithms_GeohashBounds& x) { return {x.lat_lo, x.lat_hi, x.lon_lo, x.lon_hi}; }

GeohashRun convert(const datamunge_algorithms_GeohashRun& r) {
    GeohashRun out;
    out.hash.assign(r.hash, r.length);
    out.bounds                   = convert(r.bounds);
    out.work.bisections          = r.work.bisections;
    out.work.longitude_steps     = r.work.longitude_steps;
    out.work.latitude_steps      = r.work.latitude_steps;
    out.work.emissions           = r.work.emissions;
    out.work.unchanged_intervals = r.work.unchanged_intervals;
    out.work.collapsed_intervals = r.work.collapsed_intervals;
    out.first_unchanged_bit      = r.first_unchanged_bit;
    out.first_collapsed_bit      = r.first_collapsed_bit;
    return out;
}

struct RunOwner {
    datamunge_algorithms_GeohashRun r{};
    ~RunOwner() { datamunge_algorithms_GeohashRun_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_GeohashTrace t{};
    ~TraceOwner() { datamunge_algorithms_GeohashTrace_free(&t); }
};
} // namespace

std::string geohash_encode(double lat, double lon, int precision) {
    RunOwner o;
    b::check(datamunge_algorithms_geohash_encode(lat, lon, precision, &o.r));
    return std::string(o.r.hash, o.r.length);
}

GeohashRun geohash_encode_run(double lat, double lon, int precision) {
    RunOwner o;
    b::check(datamunge_algorithms_geohash_encode_run(lat, lon, precision, &o.r));
    return convert(o.r);
}

std::size_t geohash_trace_records(int precision) {
    std::size_t out = 0;
    b::check(datamunge_algorithms_geohash_trace_records(precision, &out));
    return out;
}

GeohashTrace geohash_encode_trace(double lat, double lon, int precision, std::size_t max_records) {
    TraceOwner o;
    b::check(datamunge_algorithms_geohash_encode_trace(lat, lon, precision, max_records, &o.t));
    const auto&  t = o.t;
    GeohashTrace out;
    out.latitude       = t.latitude;
    out.longitude      = t.longitude;
    out.initial_bounds = convert(t.initial_bounds);
    out.run            = convert(t.run);
    out.bits.reserve(t.bit_count);
    for (std::size_t i = 0; i < t.bit_count; ++i) {
        const auto& x = t.bits[i];
        GeohashBit  y;
        y.step          = x.step;
        y.longitude     = x.longitude;
        y.lower_before  = x.lower_before;
        y.upper_before  = x.upper_before;
        y.midpoint      = x.midpoint;
        y.upper         = x.upper;
        y.lower_after   = x.lower_after;
        y.upper_after   = x.upper_after;
        y.symbol_value  = x.symbol_value;
        y.bit_in_symbol = x.bit_in_symbol;
        out.bits.push_back(y);
    }
    out.emissions.reserve(t.emission_count);
    for (std::size_t i = 0; i < t.emission_count; ++i) {
        const auto& e = t.emissions[i];
        out.emissions.push_back({e.bit_step, e.characters, e.symbol_value, e.symbol, convert(e.bounds)});
    }
    out.captured_records = t.captured_records;
    return out;
}

GeohashCell geohash_decode(std::string_view hash) {
    datamunge_algorithms_GeohashCell c{};
    b::check(datamunge_algorithms_geohash_decode(b::text(hash), &c));
    GeohashCell out;
    out.bounds         = convert(c.bounds);
    out.latitude       = c.latitude;
    out.longitude      = c.longitude;
    out.latitude_span  = c.latitude_span;
    out.longitude_span = c.longitude_span;
    out.latitude_bits  = c.latitude_bits;
    out.longitude_bits = c.longitude_bits;
    out.limited        = c.limited;
    return out;
}

GeohashResolution geohash_resolution(int precision) {
    datamunge_algorithms_GeohashResolution r{};
    b::check(datamunge_algorithms_geohash_resolution(precision, &r));
    return {r.longitude_bits, r.latitude_bits, r.longitude_degrees, r.latitude_degrees, r.spans_positive};
}

std::size_t geohash_common_prefix(std::string_view a, std::string_view c) {
    std::size_t out = 0;
    b::check(datamunge_algorithms_geohash_common_prefix(b::text(a), b::text(c), &out));
    return out;
}
} // namespace datamunge::algorithms
