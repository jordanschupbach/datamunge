/// @file booth_multiplication.cpp
/// @brief C++ API over the C Booth recoding (datamunge/algorithms/booth_multiplication.h).
#include <datamunge/algorithms/booth_multiplication.h>
#include <datamunge/algorithms/booth_multiplication.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C result.
/// @param r The C result.
/// @return The C++ result.
BoothResult convert(const datamunge_algorithms_BoothResult& r) {return {r.product,r.additions,r.subtractions};}
} // namespace
BoothResult booth_multiply(std::int32_t multiplicand,std::int32_t multiplier) {
  return convert(datamunge_algorithms_booth_multiply(multiplicand,multiplier));
}
BoothTrace booth_multiply_trace(std::int32_t multiplicand,std::int32_t multiplier) {
  datamunge_algorithms_BoothTrace t;
  datamunge_algorithms_booth_multiply_trace(multiplicand,multiplier,&t);
  BoothTrace trace;trace.multiplicand=t.multiplicand;trace.multiplier=t.multiplier;trace.result=convert(t.result);
  trace.steps.reserve(DATAMUNGE_ALGORITHMS_BOOTH_STEPS);
  for (const auto& s:t.steps)
    trace.steps.push_back(BoothStep{s.bit_index,s.current,s.previous,s.digit,s.scaled_multiplicand,s.contribution,s.accumulator});
  return trace;
}
} // namespace datamunge::algorithms
