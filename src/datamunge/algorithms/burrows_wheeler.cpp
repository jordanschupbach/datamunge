/// @file burrows_wheeler.cpp
/// @brief C++ API over the C Burrows-Wheeler kernels (datamunge/algorithms/burrows_wheeler.h).
#include <datamunge/algorithms/burrows_wheeler.h>
#include <datamunge/algorithms/burrows_wheeler.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C result (not released).
/// @param r The C result.
/// @return The C++ result.
BWTResult convert(const datamunge_algorithms_BWTResult& r){return {std::string(r.transformed?r.transformed:"",r.size),r.index};}
/// @brief Converts a C mapping (not released).
/// @param m The C mapping.
/// @return The C++ mapping.
BWTLFMapping convert(const datamunge_algorithms_BWTLFMapping& m){
  BWTLFMapping out;
  for(std::size_t c=0;c<256;++c){out.counts[c]=m.counts[c];out.starts[c]=m.starts[c];}
  if(m.first_column)out.first_column.assign(m.first_column,m.size);
  if(m.occurrence_rank)out.occurrence_rank.assign(m.occurrence_rank,m.occurrence_rank+m.size);
  if(m.lf)out.lf.assign(m.lf,m.lf+m.size);
  return out;
}
} // namespace
BWTResult bwt_transform(const std::string& s){
  datamunge_algorithms_BWTResult r{};base::check(datamunge_algorithms_bwt_transform(base::text(s),&r));
  struct Owner{datamunge_algorithms_BWTResult* p;~Owner(){datamunge_algorithms_BWTResult_free(p);}} owner{&r};
  return convert(r);
}
BWTForwardTrace bwt_transform_trace(const std::string& s,BWTForwardOptions options){
  datamunge_algorithms_BWTForwardTrace t{};
  base::check(datamunge_algorithms_bwt_transform_trace(base::text(s),{options.max_byte_comparisons},&t));
  struct Owner{datamunge_algorithms_BWTForwardTrace* p;~Owner(){datamunge_algorithms_BWTForwardTrace_free(p);}} owner{&t};
  BWTForwardTrace out;out.input.assign(t.input,t.input_size);out.result=convert(t.result);
  if(t.rotation_starts)out.rotation_starts.assign(t.rotation_starts,t.rotation_starts+t.result.size);
  out.rotation_comparisons=t.rotation_comparisons;out.byte_comparisons=t.byte_comparisons;out.equal_rotation_comparisons=t.equal_rotation_comparisons;
  return out;
}
BWTLFMapping bwt_lf_mapping(const std::string& last){
  datamunge_algorithms_BWTLFMapping m{};base::check(datamunge_algorithms_bwt_lf_mapping(base::text(last),&m));
  struct Owner{datamunge_algorithms_BWTLFMapping* p;~Owner(){datamunge_algorithms_BWTLFMapping_free(p);}} owner{&m};
  return convert(m);
}
std::string bwt_inverse(const BWTResult& r){
  char* out=nullptr;std::size_t n=0;
  base::check(datamunge_algorithms_bwt_inverse(base::text(r.transformed),r.index,&out,&n));
  struct Owner{char* p;~Owner(){datamunge_free(p);}} owner{out};
  return std::string(out,n);
}
BWTInverseTrace bwt_inverse_trace(const BWTResult& r){
  datamunge_algorithms_BWTInverseTrace t{};
  base::check(datamunge_algorithms_bwt_inverse_trace(base::text(r.transformed),r.index,&t));
  struct Owner{datamunge_algorithms_BWTInverseTrace* p;~Owner(){datamunge_algorithms_BWTInverseTrace_free(p);}} owner{&t};
  BWTInverseTrace out;out.input=convert(t.input);out.mapping=convert(t.mapping);out.output.assign(t.output,t.output_size);
  out.steps.reserve(t.step_count);
  for(std::size_t i=0;i<t.step_count;++i)out.steps.push_back({t.steps[i].row,t.steps[i].next_row,t.steps[i].output_index,t.steps[i].value});
  return out;
}
} // namespace datamunge::algorithms
