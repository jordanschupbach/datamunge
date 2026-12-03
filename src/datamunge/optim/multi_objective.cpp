#include <datamunge/optim/multi_objective.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/multi_objective.h>

#include <cstdint>

namespace datamunge::optim {

bool dominates(const std::vector<double>& a, const std::vector<double>& b) {
    return datamunge_optim_dominates(a.data(), b.data(), a.size()) != 0;
}

double hypervolume(const std::vector<std::vector<double>>& objectives, const std::vector<double>& reference) {
    std::vector<const double*> rows;
    std::vector<std::size_t> sizes;
    rows.reserve(objectives.size());
    sizes.reserve(objectives.size());
    for (const auto& y : objectives) {
        rows.push_back(y.data());
        sizes.push_back(y.size());
    }
    double out = 0.0;
    base::check(datamunge_optim_hypervolume(rows.data(), sizes.data(), rows.size(), reference.data(), reference.size(),
                                            &out));
    return out;
}

double hypervolume(const std::vector<ParetoPoint>& points, const std::vector<double>& reference) {
    std::vector<std::vector<double>> y;
    for (const auto& p : points) y.push_back(p.objectives);
    return hypervolume(y, reference);
}

std::vector<ParetoPoint> non_dominated_front(const std::vector<ParetoPoint>& points) {
    std::vector<const double*> rows;
    std::vector<std::size_t> sizes;
    rows.reserve(points.size());
    sizes.reserve(points.size());
    for (const auto& p : points) {
        rows.push_back(p.objectives.data());
        sizes.push_back(p.objectives.size());
    }
    std::vector<std::size_t> indices(points.size());
    std::size_t count = 0;
    datamunge_optim_non_dominated_front(rows.data(), sizes.data(), rows.size(), indices.data(), &count);
    std::vector<ParetoPoint> front;
    front.reserve(count);
    for (std::size_t k = 0; k < count; ++k) front.push_back(points[indices[k]]);
    return front;
}

namespace detail {

namespace {
/// @brief Raw words of the caller's std::mt19937_64 for the C samplers (its stream is unchanged).
datamunge_status mt19937_64_next(void* engine, std::uint64_t* out) {
    *out = (*static_cast<std::mt19937_64*>(engine))();
    return DATAMUNGE_OK;
}
} // namespace

void sbx_crossover(const std::vector<double>& p1, const std::vector<double>& p2, std::vector<double>& c1,
                   std::vector<double>& c2, const std::vector<double>& lower, const std::vector<double>& upper,
                   double crossover_rate, double eta_c, std::mt19937_64& rng) {
    const std::size_t n = p1.size();
    c1 = p1;
    c2 = p2;
    datamunge_random_Source source = datamunge_random_source(mt19937_64_next, &rng);
    base::check(datamunge_optim_sbx_crossover(c1.data(), c2.data(), c1.data(), c2.data(), n, lower.data(),
                                              upper.data(), crossover_rate, eta_c, &source));
}

void polynomial_mutation(std::vector<double>& x, const std::vector<double>& lower, const std::vector<double>& upper,
                         double mutation_rate, double eta_m, std::mt19937_64& rng) {
    datamunge_random_Source source = datamunge_random_source(mt19937_64_next, &rng);
    base::check(datamunge_optim_polynomial_mutation(x.data(), x.size(), lower.data(), upper.data(), mutation_rate,
                                                    eta_m, &source));
}

} // namespace detail

} // namespace datamunge::optim
