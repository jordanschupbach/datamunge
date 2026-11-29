#include <datamunge/optim/multi_objective.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace datamunge::optim {

bool dominates(const std::vector<double>& a, const std::vector<double>& b) {
    // Minimization: `a` dominates `b` iff a is <= b in every objective and < b in at least one.
    bool strictly_better_somewhere = false;
    const std::size_t m = a.size();
    for (std::size_t k = 0; k < m; ++k) {
        if (a[k] > b[k]) return false;
        if (a[k] < b[k]) strictly_better_somewhere = true;
    }
    return strictly_better_somewhere;
}

namespace {
/// Area dominated by 2-D points (already strictly inside the reference box).
double hypervolume_2d(std::vector<std::array<double, 2>> p, double r0, double r1) {
    std::sort(p.begin(), p.end());
    double area = 0, floor = r1;
    for (const auto& q : p)
        if (q[1] < floor) area += (r0 - q[0]) * (floor - q[1]), floor = q[1];
    return area;
}
} // namespace

double hypervolume(const std::vector<std::vector<double>>& objectives, const std::vector<double>& reference) {
    const std::size_t m = reference.size();
    if (m != 2 && m != 3) throw std::invalid_argument("hypervolume: exact hypervolume supports 2 or 3 objectives");
    for (double r : reference)
        if (!std::isfinite(r)) throw std::invalid_argument("hypervolume: non-finite reference");
    std::vector<std::vector<double>> inside;
    for (const auto& y : objectives) {
        if (y.size() != m) throw std::invalid_argument("hypervolume: objective length differs from the reference");
        bool in = true;
        for (std::size_t k = 0; k < m; ++k) {
            if (!std::isfinite(y[k])) throw std::invalid_argument("hypervolume: non-finite objective");
            in = in && y[k] < reference[k];
        }
        if (in) inside.push_back(y);
    }
    if (m == 2) {
        std::vector<std::array<double, 2>> p;
        for (const auto& y : inside) p.push_back({y[0], y[1]});
        return hypervolume_2d(std::move(p), reference[0], reference[1]);
    }
    // Sweep along the third objective: between consecutive levels the dominated slice is the 2-D
    // hypervolume of every point at or below the lower level.
    std::sort(inside.begin(), inside.end(), [](const auto& a, const auto& b) { return a[2] < b[2]; });
    double volume = 0;
    std::vector<std::array<double, 2>> slice;
    for (std::size_t i = 0; i < inside.size(); ++i) {
        slice.push_back({inside[i][0], inside[i][1]});
        const double next = i + 1 < inside.size() ? inside[i + 1][2] : reference[2];
        if (next > inside[i][2]) volume += hypervolume_2d(slice, reference[0], reference[1]) * (next - inside[i][2]);
    }
    return volume;
}

double hypervolume(const std::vector<ParetoPoint>& points, const std::vector<double>& reference) {
    std::vector<std::vector<double>> y;
    for (const auto& p : points) y.push_back(p.objectives);
    return hypervolume(y, reference);
}

std::vector<ParetoPoint> non_dominated_front(const std::vector<ParetoPoint>& points) {
    std::vector<ParetoPoint> front;
    for (std::size_t i = 0; i < points.size(); ++i) {
        bool dominated = false;
        for (std::size_t j = 0; j < points.size(); ++j) {
            if (i != j && dominates(points[j].objectives, points[i].objectives)) {
                dominated = true;
                break;
            }
        }
        if (!dominated) front.push_back(points[i]);
    }
    return front;
}

namespace detail {

namespace {
constexpr double kEps = 1e-14;
double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
} // namespace

void sbx_crossover(const std::vector<double>& p1, const std::vector<double>& p2, std::vector<double>& c1,
                   std::vector<double>& c2, const std::vector<double>& lower, const std::vector<double>& upper,
                   double crossover_rate, double eta_c, std::mt19937_64& rng) {
    const std::size_t n = p1.size();
    c1 = p1;
    c2 = p2;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (u(rng) > crossover_rate) return; // parents pass through unchanged

    const double exp1 = 1.0 / (eta_c + 1.0);
    for (std::size_t j = 0; j < n; ++j) {
        if (u(rng) > 0.5) continue;                    // per-variable crossover probability
        if (std::fabs(p1[j] - p2[j]) <= kEps) continue; // identical genes: nothing to spread
        const double lo = lower[j], hi = upper[j];
        const double y1 = std::min(p1[j], p2[j]);
        const double y2 = std::max(p1[j], p2[j]);
        const double rand = u(rng);

        // Child 1 (spread toward the lower bound).
        double beta = 1.0 + 2.0 * (y1 - lo) / (y2 - y1);
        double alpha = 2.0 - std::pow(beta, -(eta_c + 1.0));
        double betaq = (rand <= 1.0 / alpha) ? std::pow(rand * alpha, exp1)
                                             : std::pow(1.0 / (2.0 - rand * alpha), exp1);
        double child1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1));

        // Child 2 (spread toward the upper bound).
        beta = 1.0 + 2.0 * (hi - y2) / (y2 - y1);
        alpha = 2.0 - std::pow(beta, -(eta_c + 1.0));
        betaq = (rand <= 1.0 / alpha) ? std::pow(rand * alpha, exp1)
                                      : std::pow(1.0 / (2.0 - rand * alpha), exp1);
        double child2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1));

        child1 = clamp(child1, lo, hi);
        child2 = clamp(child2, lo, hi);
        if (u(rng) <= 0.5) std::swap(child1, child2); // random parent-to-child assignment
        c1[j] = child1;
        c2[j] = child2;
    }
}

void polynomial_mutation(std::vector<double>& x, const std::vector<double>& lower, const std::vector<double>& upper,
                         double mutation_rate, double eta_m, std::mt19937_64& rng) {
    const std::size_t n = x.size();
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double mut_pow = 1.0 / (eta_m + 1.0);
    for (std::size_t j = 0; j < n; ++j) {
        if (u(rng) > mutation_rate) continue;
        const double lo = lower[j], hi = upper[j];
        const double span = hi - lo;
        if (span <= kEps) continue;
        const double y = x[j];
        const double delta1 = (y - lo) / span;
        const double delta2 = (hi - y) / span;
        const double rnd = u(rng);
        double deltaq;
        if (rnd < 0.5) {
            const double xy = 1.0 - delta1;
            const double val = 2.0 * rnd + (1.0 - 2.0 * rnd) * std::pow(xy, eta_m + 1.0);
            deltaq = std::pow(val, mut_pow) - 1.0;
        } else {
            const double xy = 1.0 - delta2;
            const double val = 2.0 * (1.0 - rnd) + 2.0 * (rnd - 0.5) * std::pow(xy, eta_m + 1.0);
            deltaq = 1.0 - std::pow(val, mut_pow);
        }
        x[j] = clamp(y + deltaq * span, lo, hi);
    }
}

} // namespace detail

} // namespace datamunge::optim
