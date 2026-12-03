/// @file branch_and_bound.cpp
/// @brief C++ API over the C knapsack branch and bound (datamunge/algorithms/branch_and_bound.h).
#include <datamunge/algorithms/branch_and_bound.h>
#include <datamunge/algorithms/branch_and_bound.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies a C result.
/// @param r The C result.
/// @return The C++ result.
KnapsackResult convert(const datamunge_algorithms_KnapsackResult& r) {
    KnapsackResult out;out.value=r.value;out.nodes_explored=r.nodes_explored;
    out.chosen.assign(r.chosen,r.chosen+r.chosen_count);
    return out;
}
/// @brief Copies a C bound.
/// @param b The C bound.
/// @return The C++ bound.
KnapsackBound convert(const datamunge_algorithms_KnapsackBound& b) {
    return {b.whole_value,b.fractional_numerator,b.fractional_denominator,b.fractional_item,b.integer_upper,b.relaxation_value};
}
/// @brief Owns a C result for the duration of the conversion.
struct ResultOwner {
    datamunge_algorithms_KnapsackResult r{};
    ~ResultOwner() {datamunge_algorithms_KnapsackResult_free(&r);}
};
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
    datamunge_algorithms_KnapsackTrace t{};
    ~TraceOwner() {datamunge_algorithms_KnapsackTrace_free(&t);}
};
/// @brief Owns C instances for the duration of the conversion.
struct InstancesOwner {
    datamunge_algorithms_KnapsackInstance* p{nullptr};
    std::size_t n{0};
    ~InstancesOwner() {datamunge_algorithms_knapsack_instances_free(p,n);}
};
} // namespace
KnapsackResult knapsack_branch_and_bound(const std::vector<int>& values,const std::vector<int>& weights,int capacity) {
    ResultOwner owner;
    base::check(datamunge_algorithms_knapsack_branch_and_bound(values.data(),values.size(),weights.data(),weights.size(),
                                                               capacity,&owner.r));
    return convert(owner.r);
}
KnapsackTrace knapsack_branch_and_bound_trace(const std::vector<int>& values,const std::vector<int>& weights,int capacity) {
    TraceOwner owner;
    base::check(datamunge_algorithms_knapsack_branch_and_bound_trace(values.data(),values.size(),weights.data(),
                                                                     weights.size(),capacity,&owner.t));
    const auto& t=owner.t;
    KnapsackTrace out;
    out.result=convert(t.result);out.original_size=t.original_size;
    out.item_order.assign(t.item_order,t.item_order+t.item_order_count);
    out.nodes.reserve(t.node_count);
    for (std::size_t i=0;i<t.node_count;++i) {
        const auto& n=t.nodes[i];
        out.nodes.push_back({n.parent,n.item_index,n.took_item,n.level,n.weight,n.value,convert(n.bound),
                             n.incumbent_before,n.incumbent_after,static_cast<KnapsackNodeState>(n.state)});
    }
    out.bound_prunes=t.bound_prunes;out.infeasible_takes=t.infeasible_takes;out.leaves=t.leaves;
    return out;
}
std::vector<KnapsackInstance> knapsack_random_instances(const std::vector<std::size_t>& sizes,
    int capacity_per_item,std::uint32_t seed,int max_value,int max_weight) {
    InstancesOwner owner;
    base::check(datamunge_algorithms_knapsack_random_instances(sizes.data(),sizes.size(),capacity_per_item,seed,
                                                               max_value,max_weight,&owner.p));
    owner.n=sizes.size();
    std::vector<KnapsackInstance> out;out.reserve(sizes.size());
    for (std::size_t i=0;i<owner.n;++i) {
        const auto& c=owner.p[i];
        KnapsackInstance instance;
        instance.values.assign(c.values,c.values+c.size);
        instance.weights.assign(c.weights,c.weights+c.size);
        instance.capacity=c.capacity;
        out.push_back(std::move(instance));
    }
    return out;
}
} // namespace datamunge::algorithms
