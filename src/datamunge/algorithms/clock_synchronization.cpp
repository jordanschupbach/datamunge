/// @file clock_synchronization.cpp
/// @brief C++ API over the C Berkeley synchronization kernels (datamunge/algorithms/clock_synchronization.h).

#include <datamunge/algorithms/clock_synchronization.h>
#include <datamunge/algorithms/clock_synchronization.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

BerkeleyResult berkeley_sync_window(const std::vector<double>& readings, double window) {
    BerkeleyResult r;
    if (readings.empty()) return r;
    r.included.assign(readings.size(), 0);
    r.adjustments.resize(readings.size());
    base::check(datamunge_algorithms_berkeley_sync_window(readings.data(), readings.size(), window, &r.synchronized_time,
                                                          r.adjustments.data(), r.included.data()));
    return r;
}

double crystal_drift_ppm(double temperature_c, double turnover_c, double coefficient) {
    return datamunge_algorithms_crystal_drift_ppm(temperature_c, turnover_c, coefficient);
}

BerkeleyNetworkTrace simulate_berkeley_network(const std::vector<std::vector<double>>& drift_ppm,
                                               const BerkeleyNetworkOptions&            o) {
    std::vector<const double*> rows;
    std::vector<std::size_t>   lengths;
    rows.reserve(drift_ppm.size());
    lengths.reserve(drift_ppm.size());
    for (const auto& row : drift_ppm) {
        rows.push_back(row.data());
        lengths.push_back(row.size());
    }
    const datamunge_algorithms_BerkeleyNetworkOptions c{o.round_interval, o.min_delay, o.max_delay, o.window,
                                                        o.master,         o.synchronize, o.seed};
    datamunge_algorithms_BerkeleyNetworkTrace ct{};
    base::check(datamunge_algorithms_simulate_berkeley_network(rows.data(), lengths.data(), rows.size(), &c, &ct));
    struct Owner {
        datamunge_algorithms_BerkeleyNetworkTrace* p;
        ~Owner() { datamunge_algorithms_BerkeleyNetworkTrace_free(p); }
    } owner{&ct};
    const std::size_t n = ct.nodes, rounds = ct.rounds;
    BerkeleyNetworkTrace t;
    t.time_days.assign(ct.time_days, ct.time_days + rounds);
    t.skew_before.assign(ct.skew_before, ct.skew_before + rounds);
    t.skew_after.assign(ct.skew_after, ct.skew_after + rounds);
    t.rejected.assign(ct.rejected, ct.rejected + rounds);
    t.before.resize(n);
    t.after.resize(n);
    t.included.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        t.before[i].assign(ct.before + i * rounds, ct.before + (i + 1) * rounds);
        t.after[i].assign(ct.after + i * rounds, ct.after + (i + 1) * rounds);
        t.included[i].assign(ct.included + i * rounds, ct.included + (i + 1) * rounds);
    }
    return t;
}

}  // namespace datamunge::algorithms
