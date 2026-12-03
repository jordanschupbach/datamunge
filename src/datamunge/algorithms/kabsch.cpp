/// @file kabsch.cpp
/// @brief Kabsch superposition (wrapper over the C API in kabsch.h).

#include <datamunge/algorithms/kabsch.hpp>

#include <datamunge/algorithms/kabsch.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

static_assert(sizeof(Point3) == 3 * sizeof(double), "Point3 must be three packed doubles");

/// @brief Converts a C result.
KabschResult convert(const datamunge_algorithms_KabschResult& c) {
    KabschResult r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            r.rotation[i][j] = c.rotation[i][j];
        r.translation[i] = c.translation[i];
    }
    r.rmsd = c.rmsd;
    return r;
}

/// @brief Flat xyz view of a point set.
const double* flat(const std::vector<Point3>& p) { return p.empty() ? nullptr : p.front().data(); }

} // namespace

KabschResult kabsch(const std::vector<Point3>& s, const std::vector<Point3>& t) {
    datamunge_algorithms_KabschResult c{};
    base::check(datamunge_algorithms_kabsch(flat(s), s.size(), flat(t), t.size(), &c));
    return convert(c);
}

KabschAnalysis kabsch_analyze(const std::vector<Point3>& s, const std::vector<Point3>& t, std::size_t cap) {
    datamunge_algorithms_KabschAnalysis c{};
    base::check(datamunge_algorithms_kabsch_analyze(flat(s), s.size(), flat(t), t.size(), cap, &c));
    KabschAnalysis a;
    try {
        a.result = convert(c.result);
        for (int i = 0; i < 3; ++i) {
            a.source_centroid[i] = c.source_centroid[i];
            a.target_centroid[i] = c.target_centroid[i];
            for (int j = 0; j < 3; ++j)
                a.covariance[i][j] = c.covariance[i][j];
        }
        a.source_scale     = c.source_scale;
        a.target_scale     = c.target_scale;
        a.covariance_scale = c.covariance_scale;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j)
                a.key_matrix[i][j] = c.key_matrix[i][j];
            a.eigenvalues[i] = c.eigenvalues[i];
            a.quaternion[i]  = c.quaternion[i];
        }
        a.eigen_residual = c.eigen_residual;
        a.eigen_gap      = c.eigen_gap;
        a.source         = s;
        a.target         = t;
        a.aligned.resize(c.n);
        for (std::size_t i = 0; i < c.n; ++i)
            a.aligned[i] = {c.aligned[3 * i], c.aligned[3 * i + 1], c.aligned[3 * i + 2]};
        a.residual_norms.assign(c.residual_norms, c.residual_norms + c.n);
    } catch (...) {
        datamunge_algorithms_KabschAnalysis_clear(&c);
        throw;
    }
    datamunge_algorithms_KabschAnalysis_clear(&c);
    return a;
}

} // namespace datamunge::algorithms
