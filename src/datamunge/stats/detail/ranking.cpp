#include <datamunge/stats/detail/ranking.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/ranking.h>

namespace datamunge::stats::detail {

std::vector<double> rank_with_ties(const std::vector<double>& x) {
    std::vector<double> ranks(x.size());
    base::check(datamunge_stats_rank_with_ties(x.data(), x.size(), ranks.data()));
    return ranks;
}

double tie_correction_sum(const std::vector<double>& x) {
    double out = 0.0;
    base::check(datamunge_stats_tie_correction_sum(x.data(), x.size(), &out));
    return out;
}

} // namespace datamunge::stats::detail
