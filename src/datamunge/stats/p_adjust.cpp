#include <datamunge/stats/p_adjust.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/p_adjust.h>

#include <stdexcept>
#include <string>

namespace datamunge::stats {

std::vector<double> p_adjust(const std::vector<double>& p, PAdjustMethod method) {
    std::vector<double> out(p.size());
    base::check(datamunge_stats_p_adjust(p.data(), p.size(), static_cast<datamunge_stats_PAdjustMethod>(method),
                                         out.data()));
    return out;
}

PAdjustMethod p_adjust_method(std::string_view name) {
    datamunge_stats_PAdjustMethod out{};
    base::check(datamunge_stats_p_adjust_method(base::text(name), &out));
    return static_cast<PAdjustMethod>(out);
}

std::vector<double> p_adjust(const std::vector<double>& p, std::string_view method) {
    return p_adjust(p, p_adjust_method(method));
}

namespace {

/// @brief Row pointers of a resample matrix whose rows all have length @p m (checked here; the
///        C API checks that there is at least one row).
std::vector<const double*> resample_rows(const std::vector<std::vector<double>>& resampled_p, std::size_t m,
                                         const char* caller) {
    std::vector<const double*> rows;
    rows.reserve(resampled_p.size());
    for (const auto& row : resampled_p) {
        if (row.size() != m)
            throw std::invalid_argument(std::string(caller) + ": every resample row must have length equal to sorted_p");
        rows.push_back(row.data());
    }
    return rows;
}

} // namespace

std::vector<double> westfall_young_adjust(const std::vector<std::vector<double>>& resampled_p,
                                           const std::vector<double>& sorted_p) {
    const std::size_t m = sorted_p.size();
    if (m == 0) return {};
    const auto rows = resample_rows(resampled_p, m, "westfall_young_adjust");
    std::vector<double> adj(m);
    base::check(datamunge_stats_westfall_young_adjust(rows.data(), rows.size(), sorted_p.data(), m, adj.data()));
    return adj;
}

std::vector<double> romano_wolf_adjust(const std::vector<std::vector<double>>& resampled_p,
                                        const std::vector<double>& sorted_p) {
    const std::size_t m = sorted_p.size();
    if (m == 0) return {};
    const auto rows = resample_rows(resampled_p, m, "romano_wolf_adjust");
    std::vector<double> adj(m);
    base::check(datamunge_stats_romano_wolf_adjust(rows.data(), rows.size(), sorted_p.data(), m, adj.data()));
    return adj;
}

} // namespace datamunge::stats
