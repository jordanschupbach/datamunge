/// @file multistate.cpp
/// @brief Multi-state survival (wrapper over multistate.h).

#include <datamunge/stats/multistate.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/multistate.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ types.
namespace {

using Matrix = linalg::DenseMatrix<double>;

/// @brief Dense matrix copied from a row-major C array.
Matrix matrix(const double* data, std::size_t rows, std::size_t cols) {
    Matrix m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

/// @brief Row-major copy of the per-time increments.
std::vector<double> flatten(const std::vector<Matrix>& increments, std::size_t states) {
    std::vector<double> flat;
    flat.reserve(increments.size() * states * states);
    for (const auto& m : increments)
        flat.insert(flat.end(), m.data().begin(), m.data().end());
    return flat;
}

/// @brief Takes ownership of a C estimate.
AalenJohansenEstimate convert(datamunge_stats_AalenJohansenEstimate& c) {
    struct Release {
        datamunge_stats_AalenJohansenEstimate* e;
        ~Release() { datamunge_stats_AalenJohansenEstimate_clear(e); }
    } release{&c};
    const std::size_t K = c.states, T = c.time_count;
    AalenJohansenEstimate e;
    e.states = K;
    e.initial.assign(c.initial, c.initial + K);
    e.times.assign(c.times, c.times + T);
    e.probabilities = matrix(c.probabilities, T, K);
    e.standard_errors = matrix(c.standard_errors, T, K);
    e.at_risk = matrix(c.at_risk, T, K);
    e.increments.reserve(T);
    for (std::size_t k = 0; k < T; ++k)
        e.increments.push_back(matrix(c.increments + k * K * K, K, K));
    return e;
}

} // namespace

std::vector<double> AalenJohansenEstimate::state_probabilities(double time) const {
    std::vector<double> p(initial.size());
    datamunge_stats_aalen_johansen_state_probabilities(initial.size(), initial.data(), times.data(), times.size(),
                                                       probabilities.data().data(), time, p.data());
    return p;
}

linalg::DenseMatrix<double> AalenJohansenEstimate::transition_matrix(double s, double t) const {
    Matrix P(states, states);
    const std::vector<double> flat = flatten(increments, states);
    base::check(datamunge_stats_aalen_johansen_transition_matrix(states, times.data(), times.size(), flat.data(), s, t,
                                                                 P.data().data()));
    return P;
}

AalenJohansenEstimate aalen_johansen(const std::vector<MultiStateRecord>& records, std::size_t states) {
    std::vector<datamunge_stats_MultiStateRecord> c(records.size());
    for (std::size_t i = 0; i < records.size(); ++i)
        c[i] = {records[i].start, records[i].stop, records[i].from, records[i].to, records[i].id};
    datamunge_stats_AalenJohansenEstimate e{};
    base::check(datamunge_stats_aalen_johansen(c.data(), c.size(), states, &e));
    return convert(e);
}

AalenJohansenEstimate cumulative_incidence(const std::vector<CompetingRiskObservation>& observations) {
    std::vector<datamunge_stats_CompetingRiskObservation> c(observations.size());
    for (std::size_t i = 0; i < observations.size(); ++i)
        c[i] = {observations[i].time, observations[i].cause};
    datamunge_stats_AalenJohansenEstimate e{};
    base::check(datamunge_stats_cumulative_incidence(c.data(), c.size(), &e));
    return convert(e);
}

std::vector<GrayTest> gray_test(const std::vector<CompetingRiskObservation>& observations, const std::vector<int>& groups,
                                const GrayTestOptions& options) {
    std::vector<datamunge_stats_CompetingRiskObservation> c(observations.size());
    for (std::size_t i = 0; i < observations.size(); ++i)
        c[i] = {observations[i].time, observations[i].cause};
    datamunge_stats_GrayTests t{};
    base::check(datamunge_stats_gray_test(c.data(), c.size(), groups.data(), groups.size(), options.rho,
                                          options.strata.data(), options.strata.size(), &t));
    struct Release {
        datamunge_stats_GrayTests* t;
        ~Release() { datamunge_stats_GrayTests_clear(t); }
    } release{&t};
    const std::size_t df = t.df;
    std::vector<GrayTest> out;
    out.reserve(t.count);
    for (std::size_t k = 0; k < t.count; ++k)
        out.push_back({t.causes[k], std::vector<double>(t.scores + k * df, t.scores + (k + 1) * df),
                       matrix(t.variances + k * df * df, df, df), t.statistics[k], df, t.p_values[k]});
    return out;
}

} // namespace datamunge::stats
