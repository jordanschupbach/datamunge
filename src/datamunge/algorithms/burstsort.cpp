/// @file burstsort.cpp
/// @brief C++ API over the C burstsort kernels (datamunge/algorithms/burstsort.h).
#include <datamunge/algorithms/burstsort.h>
#include <datamunge/algorithms/burstsort.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Text views of the strings.
/// @param a Strings.
/// @return Views.
std::vector<datamunge_text> views(const std::vector<std::string>& a){
  std::vector<datamunge_text> out;out.reserve(a.size());for(const auto& s:a)out.push_back(base::text(s));return out;
}
/// @brief Sorts @p a in place via the C kernel; @p a is unchanged on failure.
/// @param a Strings.
/// @param options Options.
void sort_strings(std::vector<std::string>& a,BurstSortOptions options){
  const auto v=views(a);std::vector<std::size_t> order(a.size());
  base::check(datamunge_algorithms_burstsort(v.data(),v.size(),{options.bucket_capacity,options.max_nodes},order.data()));
  std::vector<std::string> output;output.reserve(a.size());for(auto id:order)output.push_back(a[id]);
  a.swap(output);
}
} // namespace
void burstsort(std::vector<std::string>& a){
  if(a.size()<2)return;
  sort_strings(a,{});
}
void burstsort_with_options(std::vector<std::string>& a,BurstSortOptions options){
  if(!options.bucket_capacity)base::check(datamunge_algorithms_burstsort(nullptr,0,{0,options.max_nodes},nullptr));
  if(a.size()<2)return;
  sort_strings(a,options);
}
BurstSortTrace burstsort_trace(const std::vector<std::string>& input,BurstSortOptions options){
  const auto v=views(input);datamunge_algorithms_BurstSortTrace t{};
  base::check(datamunge_algorithms_burstsort_trace(v.data(),v.size(),{options.bucket_capacity,options.max_nodes},&t));
  struct Owner{datamunge_algorithms_BurstSortTrace* p;~Owner(){datamunge_algorithms_BurstSortTrace_free(p);}} owner{&t};
  BurstSortTrace out;out.input=input;out.shortcut=t.shortcut;out.bucket_capacity=t.bucket_capacity;
  out.output_input_indices.assign(t.output_input_indices,t.output_input_indices+t.count);
  if(t.shortcut)out.output=input;
  else{out.output.reserve(input.size());for(auto id:out.output_input_indices)out.output.push_back(input[id]);}
  out.nodes.reserve(t.node_count);
  for(std::size_t i=0;i<t.node_count;++i){const auto& n=t.nodes[i];
    out.nodes.push_back({n.parent,n.incoming_byte,n.depth,n.strings,std::vector<std::size_t>(t.terminal_indices+n.terminal_begin,t.terminal_indices+n.terminal_begin+n.terminal_count)});}
  out.slots.reserve(t.slot_count);
  for(std::size_t i=0;i<t.slot_count;++i){const auto& s=t.slots[i];BurstSortSlot x;
    x.node=s.node;x.value=s.value;x.child=s.child;x.strings=s.strings;x.sort_comparisons=s.sort_comparisons;
    if(s.indices_count){x.input_indices.assign(t.slot_input_indices+s.indices_begin,t.slot_input_indices+s.indices_begin+s.indices_count);
      x.sorted_indices.assign(t.slot_sorted_indices+s.indices_begin,t.slot_sorted_indices+s.indices_begin+s.indices_count);}
    out.slots.push_back(std::move(x));}
  out.bursts.reserve(t.burst_count);
  for(std::size_t i=0;i<t.burst_count;++i){const auto& b=t.bursts[i];out.bursts.push_back({b.node,b.value,b.child,b.child_depth,b.strings,b.trigger_input_index});}
  out.insertion_visits=t.insertion_visits;out.byte_routes=t.byte_routes;out.redistributed_strings=t.redistributed_strings;
  out.leaf_comparisons=t.leaf_comparisons;out.collection_slot_scans=t.collection_slot_scans;out.max_depth=t.max_depth;
  return out;
}
std::string burstsort_prefix(const BurstSortTrace& trace,std::size_t node){
  std::vector<datamunge_algorithms_BurstSortNode> nodes;nodes.reserve(trace.nodes.size());
  for(const auto& n:trace.nodes)nodes.push_back({n.parent,n.incoming_byte,n.depth,n.strings,0,0});
  char* p=nullptr;std::size_t size=0;
  base::check(datamunge_algorithms_burstsort_prefix(nodes.data(),nodes.size(),node,&p,&size));
  struct Owner{char* q;~Owner(){datamunge_free(q);}} owner{p};
  return std::string(p,size);
}
} // namespace datamunge::algorithms
