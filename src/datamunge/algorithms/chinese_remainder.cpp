/// @file chinese_remainder.cpp
/// @brief C++ API over the C generalized CRT (datamunge/algorithms/chinese_remainder.h).
#include "int128_bridge.hpp"

#include <datamunge/algorithms/chinese_remainder.h>
#include <datamunge/algorithms/chinese_remainder.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C solution.
/// @param s C solution.
/// @return C++ solution.
CrtSolution convert(const datamunge_algorithms_CrtSolution& s) {return {s.solvable,s.remainder,s.modulus};}
/// @brief Converts C++ options.
/// @param o C++ options.
/// @return C options.
datamunge_algorithms_CrtOptions convert(const CrtOptions& o) {return {o.max_merges,o.max_euclidean_steps};}
} // namespace
std::int64_t crt_normalize(std::int64_t value,std::int64_t modulus) {
  std::int64_t out=0;base::check(datamunge_algorithms_crt_normalize(value,modulus,&out));return out;
}
bool crt_residue_satisfies(std::int64_t candidate,const std::vector<std::int64_t>& remainders,
                          const std::vector<std::int64_t>& moduli) {
  bool out=false;
  base::check(datamunge_algorithms_crt_residue_satisfies(candidate,remainders.data(),remainders.size(),moduli.data(),
                                                          moduli.size(),&out));
  return out;
}
CrtSolution chinese_remainder(const std::vector<std::int64_t>& remainders,const std::vector<std::int64_t>& moduli) {
  return chinese_remainder_with_options(remainders,moduli,{});
}
CrtSolution chinese_remainder_with_options(const std::vector<std::int64_t>& remainders,
    const std::vector<std::int64_t>& moduli,CrtOptions options) {
  datamunge_algorithms_CrtSolution out{};
  base::check(datamunge_algorithms_chinese_remainder(remainders.data(),remainders.size(),moduli.data(),moduli.size(),
                                                     convert(options),&out));
  return convert(out);
}
CrtTrace chinese_remainder_trace(const std::vector<std::int64_t>& remainders,
    const std::vector<std::int64_t>& moduli,CrtOptions options) {
  struct Owner {
    datamunge_algorithms_CrtTrace t{};
    ~Owner() {datamunge_algorithms_CrtTrace_free(&t);}
  } owner;
  base::check(datamunge_algorithms_chinese_remainder_trace(remainders.data(),remainders.size(),moduli.data(),
                                                           moduli.size(),convert(options),&owner.t));
  const auto& t=owner.t;
  CrtTrace out;
  out.status=static_cast<CrtStatus>(t.status);
  if(t.has_solution)out.solution=convert(t.solution);
  out.prefix=convert(t.prefix);
  out.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i) {
    const auto& s=t.steps[i];CrtMerge m;
    m.index=s.index;m.before=convert(s.before);m.input_remainder=s.input_remainder;m.input_modulus=s.input_modulus;
    m.normalized_remainder=s.normalized_remainder;m.gcd=s.gcd;m.bezout_first=wide_bridge::to_signed(s.bezout_first);m.bezout_second=wide_bridge::to_signed(s.bezout_second);
    m.difference=s.difference;m.reduced_modulus=s.reduced_modulus;m.correction_product=wide_bridge::to_signed(s.correction_product);
    m.multiplier=s.multiplier;m.candidate_remainder=wide_bridge::to_signed(s.candidate_remainder);m.candidate_modulus=wide_bridge::to_signed(s.candidate_modulus);
    m.status=static_cast<CrtStatus>(s.status);m.euclidean_steps=s.euclidean_steps;
    out.steps.push_back(m);
  }
  const auto& w=t.work;
  out.work={w.validated_moduli,w.attempted_merges,w.completed_merges,w.euclidean_steps,w.correction_products,
            w.period_products,w.residue_products};
  return out;
}
} // namespace datamunge::algorithms
