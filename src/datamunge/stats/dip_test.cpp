/// @file dip_test.cpp
/// @brief Hartigan's dip and its uniform calibration (wrappers over the C API in dip_test.h).

#include <datamunge/stats/dip_test.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/dip_test.h>

namespace datamunge::stats {

DipStatistic dip_statistic(const std::vector<double>& x) {
    datamunge_stats_DipStatistic out{};
    base::check(datamunge_stats_dip_statistic(x.data(), x.size(), &out));
    return {out.statistic, out.modal_lower, out.modal_upper};
}

DipTestResult dip_test(const std::vector<double>& x, const DipTestOptions& options) {
    const datamunge_stats_DipTestOptions o{options.replicates, options.seed};
    datamunge_stats_DipTestResult out{};
    base::check(datamunge_stats_dip_test(x.data(), x.size(), &o, &out));
    DipTestResult r;
    r.dip = {out.dip.statistic, out.dip.modal_lower, out.dip.modal_upper};
    r.p_value = out.p_value;
    r.replicates = out.replicates;
    return r;
}

} // namespace datamunge::stats
