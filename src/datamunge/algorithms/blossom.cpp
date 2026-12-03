/// @file blossom.cpp
/// @brief C++ API over the C blossom matching (datamunge/algorithms/blossom.h).
#include <datamunge/algorithms/blossom.h>
#include <datamunge/algorithms/blossom.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Flattens endpoint pairs into the C layout (u0, v0, u1, v1, ...).
/// @param edges Endpoint pairs.
/// @return The flat endpoints.
std::vector<std::size_t> flatten(const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
  std::vector<std::size_t> flat;flat.reserve(2*edges.size());
  for (const auto& [u,v]:edges) {flat.push_back(u);flat.push_back(v);}
  return flat;
}
/// @brief Copies a C matching.
/// @param r The C matching.
/// @return The C++ matching.
GeneralMatchingResult convert(const datamunge_algorithms_GeneralMatchingResult& r) {
  GeneralMatchingResult out;out.size=r.size;
  out.mate.assign(r.mate,r.mate+r.vertex_count);
  return out;
}
/// @brief Owns a C matching for the duration of the conversion.
struct ResultOwner {
  datamunge_algorithms_GeneralMatchingResult r{};
  ~ResultOwner() {datamunge_algorithms_GeneralMatchingResult_free(&r);}
};
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_GeneralMatchingTrace t{};
  ~TraceOwner() {datamunge_algorithms_GeneralMatchingTrace_free(&t);}
};
} // namespace

GeneralMatchingResult blossom_maximum_matching(std::size_t vertex_count,
    const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
  const auto flat=flatten(edges);
  ResultOwner owner;
  base::check(datamunge_algorithms_blossom_maximum_matching(vertex_count,flat.data(),edges.size(),&owner.r));
  return convert(owner.r);
}

GeneralMatchingTrace blossom_maximum_matching_trace(std::size_t vertex_count,
    const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
  const auto flat=flatten(edges);
  TraceOwner owner;
  base::check(datamunge_algorithms_blossom_maximum_matching_trace(vertex_count,flat.data(),edges.size(),&owner.t));
  const auto& t=owner.t;
  GeneralMatchingTrace out;
  out.result=convert(t.result);
  out.contractions.reserve(t.contraction_count);
  for (std::size_t i=0;i<t.contraction_count;++i) {
    const auto& c=t.contractions[i];
    out.contractions.push_back({c.search_index,c.root,c.base,c.first,c.second,
        std::vector<std::size_t>(c.members,c.members+c.member_count)});
  }
  out.augmentations.reserve(t.augmentation_count);
  for (std::size_t i=0;i<t.augmentation_count;++i) {
    const auto& a=t.augmentations[i];
    out.augmentations.push_back({a.search_index,std::vector<std::size_t>(a.path,a.path+a.path_count),convert(a.matching)});
  }
  out.searches=t.searches;out.edge_scans=t.edge_scans;
  return out;
}
} // namespace datamunge::algorithms
