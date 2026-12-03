/// @file clarke_wright.cpp
/// @brief C++ API over the C Clarke-Wright savings heuristic (datamunge/algorithms/clarke_wright.h).
#include <datamunge/algorithms/clarke_wright.h>
#include <datamunge/algorithms/clarke_wright.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Flattens points to (x0, y0, x1, y1, ...).
/// @param points Points.
/// @return Flat coordinates.
std::vector<double> flatten(const std::vector<std::pair<double,double>>& points) {
  std::vector<double> xy;xy.reserve(2*points.size());
  for(const auto& [x,y]:points){xy.push_back(x);xy.push_back(y);}
  return xy;
}
/// @brief Converts options.
/// @param o C++ options.
/// @return C options.
datamunge_algorithms_ClarkeWrightOptions convert(const ClarkeWrightOptions& o) {
  return {o.max_savings_pairs,o.max_endpoint_visits,o.max_decisions};
}
/// @brief Copies C routes.
/// @param r C routes.
/// @return C++ routes.
VehicleRoutes convert(const datamunge_algorithms_VehicleRoutes& r) {
  VehicleRoutes out;out.routes.reserve(r.route_count);
  for(std::size_t i=0;i<r.route_count;++i)out.routes.emplace_back(r.vertices+r.offsets[i],r.vertices+r.offsets[i+1]);
  out.total_distance=r.total_distance;
  return out;
}
} // namespace
VehicleRoutes clarke_wright_savings(const std::vector<std::pair<double,double>>& points,const std::vector<double>& demand,double capacity,std::size_t depot) {
  return clarke_wright_savings_with_options(points,demand,capacity,depot,{});
}
VehicleRoutes clarke_wright_savings_with_options(const std::vector<std::pair<double,double>>& points,const std::vector<double>& demand,double capacity,std::size_t depot,ClarkeWrightOptions options) {
  const auto xy=flatten(points);
  struct Owner {
    datamunge_algorithms_VehicleRoutes r{};
    ~Owner() {datamunge_algorithms_VehicleRoutes_free(&r);}
  } owner;
  base::check(datamunge_algorithms_clarke_wright_savings(xy.data(),points.size(),demand.data(),demand.size(),capacity,depot,
                                                         convert(options),&owner.r));
  return convert(owner.r);
}
ClarkeWrightTrace clarke_wright_trace(const std::vector<std::pair<double,double>>& points,const std::vector<double>& demand,double capacity,std::size_t depot,ClarkeWrightOptions options) {
  const auto xy=flatten(points);
  struct Owner {
    datamunge_algorithms_ClarkeWrightTrace t{};
    ~Owner() {datamunge_algorithms_ClarkeWrightTrace_free(&t);}
  } owner;
  base::check(datamunge_algorithms_clarke_wright_trace(xy.data(),points.size(),demand.data(),demand.size(),capacity,depot,
                                                       convert(options),&owner.t));
  const auto& t=owner.t;
  ClarkeWrightTrace out;
  out.result=convert(t.result);
  out.steps.reserve(t.step_count);
  for(std::size_t k=0;k<t.step_count;++k) {
    const auto& s=t.steps[k];ClarkeWrightStep step;
    step.i=s.i;step.j=s.j;step.saving=s.saving;
    if(s.has_route_i)step.route_i=s.route_i;
    if(s.has_route_j)step.route_j=s.route_j;
    step.load_i=s.load_i;step.load_j=s.load_j;step.reversed_i=s.reversed_i;step.reversed_j=s.reversed_j;
    step.decision=static_cast<ClarkeWrightDecision>(s.decision);
    if(s.merged_customers)step.merged_customers.assign(s.merged_customers,s.merged_customers+s.merged_count);
    out.steps.push_back(std::move(step));
  }
  if(t.route_loads)out.route_loads.assign(t.route_loads,t.route_loads+t.result.route_count);
  out.initial_star_distance=t.initial_star_distance;out.accepted_savings=t.accepted_savings;
  out.measured_distance=t.measured_distance;out.accounting_residual=t.accounting_residual;
  const auto& w=t.work;
  out.work={w.validated_points,w.savings_pairs,w.distance_evaluations,w.sort_comparisons,w.endpoint_slot_visits,
            w.decisions,w.merges,w.route_reversals,w.appended_customers,w.output_edges};
  return out;
}
VehicleRouteEvaluation evaluate_vehicle_routes(const std::vector<std::pair<double,double>>& points,const std::vector<double>& demand,double capacity,const std::vector<std::vector<std::size_t>>& routes,std::size_t depot) {
  const auto xy=flatten(points);
  std::vector<std::size_t> vertices,offsets{0};offsets.reserve(routes.size()+1);
  for(const auto& route:routes){vertices.insert(vertices.end(),route.begin(),route.end());offsets.push_back(vertices.size());}
  struct Owner {
    datamunge_algorithms_VehicleRouteEvaluation e{};
    ~Owner() {datamunge_algorithms_VehicleRouteEvaluation_free(&e);}
  } owner;
  base::check(datamunge_algorithms_evaluate_vehicle_routes(xy.data(),points.size(),demand.data(),demand.size(),capacity,
                                                           vertices.data(),offsets.data(),routes.size(),depot,&owner.e));
  const auto& e=owner.e;
  VehicleRouteEvaluation out;
  out.feasible=e.feasible;out.malformed_routes=e.malformed_routes;out.interior_depot_visits=e.interior_depot_visits;
  out.missing_customers=e.missing_customers;out.repeated_visits=e.repeated_visits;out.overloaded_routes=e.overloaded_routes;
  out.route_loads.assign(e.route_loads,e.route_loads+e.route_count);out.total_distance=e.total_distance;
  return out;
}
} // namespace datamunge::algorithms
