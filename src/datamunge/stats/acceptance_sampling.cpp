/// @file acceptance_sampling.cpp
/// @brief OC functions, plan search and rectifying-inspection measures for attribute sampling
///        (wrappers over the C API in acceptance_sampling.h).
#include <datamunge/stats/acceptance_sampling.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/acceptance_sampling.h>

namespace datamunge::stats {

namespace {
datamunge_stats_SamplingOptions to_c(const SamplingOptions& o) {
    return {static_cast<datamunge_stats_SamplingModel>(o.model), o.lot_size, o.max_sample};
}
datamunge_stats_AttributePlan to_c(const AttributePlan& p) { return {p.n, p.c}; }
} // namespace

double acceptance_probability(const AttributePlan& plan, double p, const SamplingOptions& options) {
    const auto o = to_c(options);
    double out = 0.0;
    base::check(datamunge_stats_acceptance_probability(to_c(plan), p, &o, &out));
    return out;
}

AttributePlan find_attribute_plan(double aql, double producer_risk, double rql, double consumer_risk,
                                  const SamplingOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_AttributePlan out{};
    base::check(datamunge_stats_find_attribute_plan(aql, producer_risk, rql, consumer_risk, &o, &out));
    return {out.n, out.c};
}

RectifyingPerformance rectifying_performance(const AttributePlan& plan, double p, std::size_t lot_size,
                                             SamplingOptions options) {
    datamunge_stats_RectifyingPerformance out{};
    base::check(datamunge_stats_rectifying_performance(to_c(plan), p, lot_size, to_c(options), &out));
    return {out.acceptance, out.aoq, out.ati};
}

Aoql average_outgoing_quality_limit(const AttributePlan& plan, std::size_t lot_size, SamplingOptions options) {
    datamunge_stats_Aoql out{};
    base::check(datamunge_stats_average_outgoing_quality_limit(to_c(plan), lot_size, to_c(options), &out));
    return {out.aoql, out.quality};
}

DoublePerformance double_plan_performance(const DoublePlan& plan, double p, std::size_t lot_size,
                                          const SamplingOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_DoublePerformance out{};
    base::check(datamunge_stats_double_plan_performance({plan.n1, plan.c1, plan.r1, plan.n2, plan.c2}, p, lot_size,
                                                        &o, &out));
    return {out.acceptance, out.accept_first, out.second_sample, out.asn, out.aoq, out.ati};
}

} // namespace datamunge::stats
