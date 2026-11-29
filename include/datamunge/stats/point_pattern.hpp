#pragma once

/// @file point_pattern.hpp
/// @brief Second-order summaries and Poisson intensity regression for planar point patterns in a
/// rectangular window.

#include <datamunge/linalg/dense_matrix.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace datamunge::stats {

/// @brief Axis-aligned rectangular observation window.
/// @par Example
/// @code
/// const dm::stats::RectangleWindow w{.xmax = 2, .ymax = 1};
/// std::println("{}", w.area()); // 2
/// @endcode
struct RectangleWindow {
    double xmin{0}; ///< Left edge.
    double xmax{1}; ///< Right edge.
    double ymin{0}; ///< Bottom edge.
    double ymax{1}; ///< Top edge.

    /// @brief Area of the window.
    /// @return (xmax - xmin)(ymax - ymin).
    [[nodiscard]] double area() const { return (xmax - xmin) * (ymax - ymin); }
};

/// @brief Edge correction for second-order summaries.
enum class EdgeCorrection {
    none,        ///< No correction (biased downward at larger r).
    border,      ///< Reduced sample: only points at least r from the boundary act as centres.
    translation, ///< Ohser-Stoyan translation weights |W| / |W cap (W + x_j - x_i)|.
    isotropic,   ///< Ripley's weights: 1 / fraction of the circle through x_j centred at x_i inside W (capped at 100).
};

/// @brief Ripley's K function, the expected number of further points within r of a typical point
/// divided by the intensity.
///
/// With \f$\hat\lambda^2=n(n-1)/|W|^2\f$, the weighted estimators are
/// \f$\hat K(r)=\frac{|W|}{n(n-1)}\sum_{i\ne j}1\{d_{ij}\le r\}e_{ij}\f$; the border estimator is
/// \f$\sum_{i:b_i\ge r}\#\{j:d_{ij}\le r\}/(\hat\lambda\,\#\{i:b_i\ge r\})\f$ with \f$\hat\lambda=n/|W|\f$
/// (NaN when no point is r from the boundary). Under complete spatial randomness \f$K(r)=\pi r^2\f$;
/// larger values indicate clustering and smaller values regularity. Matches `spatstat.explore::Kest`
/// (evaluated on an evenly spaced r grid, where spatstat's binning is exact).
/// @param points n-by-2 point coordinates inside the window.
/// @param window Rectangular window.
/// @param r Distances at which to evaluate (nonnegative).
/// @param correction Edge correction.
/// @return K at each r.
/// @throws std::invalid_argument For fewer than two points, points outside the window, a degenerate
/// window, or negative or nonfinite r.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(3, 2, std::vector<double>{0.2, 0.2, 0.3, 0.2, 0.8, 0.8});
/// const auto k = dm::stats::ripley_k(p, {}, {0.05, 0.2}, dm::stats::EdgeCorrection::none);
/// std::println("{} {:.4f}", k[0], k[1]); // 0 0.3333
/// @endcode
std::vector<double> ripley_k(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                             const std::vector<double>& r, EdgeCorrection correction = EdgeCorrection::isotropic);

/// @brief Besag's variance-stabilised L function \f$L(r)=\sqrt{K(r)/\pi}\f$ (L(r) = r under CSR).
/// @param points n-by-2 point coordinates.
/// @param window Rectangular window.
/// @param r Distances.
/// @param correction Edge correction.
/// @return L at each r.
/// @throws std::invalid_argument As for ripley_k().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(3, 2, std::vector<double>{0.2, 0.2, 0.3, 0.2, 0.8, 0.8});
/// const auto l = dm::stats::besag_l(p, {}, {0.2}, dm::stats::EdgeCorrection::none);
/// std::println("{:.4f}", l[0]); // 0.3257
/// @endcode
std::vector<double> besag_l(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                            const std::vector<double>& r, EdgeCorrection correction = EdgeCorrection::isotropic);

/// @brief Options for pair_correlation().
/// @par Example
/// @code
/// const dm::stats::PairCorrelationOptions o{.stoyan = 0.1};
/// std::println("{}", o.divide_by_distance); // false
/// @endcode
struct PairCorrelationOptions {
    EdgeCorrection correction{EdgeCorrection::translation}; ///< none, translation or isotropic.
    double bandwidth{std::numeric_limits<double>::quiet_NaN()}; ///< Kernel SD; NaN uses stoyan / sqrt(5 lambda).
    double stoyan{0.15};          ///< Stoyan's rule: Epanechnikov half-width stoyan / sqrt(lambda).
    bool divide_by_distance{false}; ///< Divide each pair by 2 pi d_ij (spatstat divisor "d") instead of 2 pi r.
};

/// @brief Kernel estimate of the pair correlation function \f$g(r)=K'(r)/(2\pi r)\f$.
///
/// \f$\hat g(r)=\frac{|W|}{n(n-1)}\sum_{i\ne j}\frac{\kappa_h(r-d_{ij})\,e_{ij}}{2\pi r}\f$ with the
/// Epanechnikov kernel of standard deviation h. g = 1 under CSR, g > 1 at distances where pairs are
/// more frequent than random, and g < 1 where they are inhibited. Matches `spatstat.explore::pcf`
/// with `zerocor = "none"` and `fast = FALSE` (exact kernel sums; spatstat's default smooths on a grid).
/// With divisor r the estimate at r = 0 is NaN.
/// @param points n-by-2 point coordinates.
/// @param window Rectangular window.
/// @param r Distances.
/// @param options Correction, bandwidth and divisor.
/// @return g at each r.
/// @throws std::invalid_argument As for ripley_k(), for the border correction, or a nonpositive
/// bandwidth.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(3, 2, std::vector<double>{0.2, 0.2, 0.3, 0.2, 0.8, 0.8});
/// const auto g = dm::stats::pair_correlation(p, {}, {0.1, 0.5}, {.bandwidth = 0.02});
/// std::println("{}", g[0] > g[1]); // true
/// @endcode
std::vector<double> pair_correlation(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                     const std::vector<double>& r, const PairCorrelationOptions& options = {});

/// @brief Covariate design row at a location: returns z(x, y), including a 1 for an intercept.
using PointCovariates = std::function<std::vector<double>(double x, double y)>;

/// @brief Berman-Turner quadrature: data and dummy points with integration weights.
/// @par Example
/// @code
/// dm::stats::QuadratureScheme q;
/// std::println("{}", q.weights.size()); // 0
/// @endcode
struct QuadratureScheme {
    linalg::DenseMatrix<double> points; ///< m-by-2 quadrature points: the n data points first, then the dummies.
    std::vector<double> weights;        ///< Weights summing to the window area.
    std::size_t data_points{};          ///< Number of data points n.
};

/// @brief Builds spatstat's default Berman-Turner quadrature scheme.
///
/// Dummy points are the centres of an nx-by-ny grid of tiles plus the four window corners; each
/// quadrature point (data or dummy) receives the area of its tile divided by the number of
/// quadrature points in that tile ("counting weights"). With nx = ny = 0 the grid size is
/// \f$\max(32,\,10\lceil 2\sqrt n/10\rceil)\f$ per side, as `spatstat.geom::quadscheme`.
/// @param points n-by-2 data points inside the window.
/// @param window Rectangular window.
/// @param nx Grid tiles along x (0 for the default).
/// @param ny Grid tiles along y (0 for the default).
/// @return The quadrature scheme.
/// @throws std::invalid_argument For points outside the window, a degenerate window, or only one of
/// nx and ny set.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(1, 2, std::vector<double>{0.3, 0.3});
/// const auto q = dm::stats::berman_turner_quadrature(p, {}, 2, 2);
/// std::println("{} {:.4f}", q.points.rows(), q.weights[0]); // 9 0.0833
/// @endcode
QuadratureScheme berman_turner_quadrature(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                          std::size_t nx = 0, std::size_t ny = 0);

/// @brief Options for poisson_process_regression().
/// @par Example
/// @code
/// const dm::stats::PoissonProcessOptions o{.grid_x = 64, .grid_y = 32};
/// std::println("{}", o.max_iterations); // 100
/// @endcode
struct PoissonProcessOptions {
    std::size_t grid_x{0};          ///< Quadrature grid along x (0: spatstat default).
    std::size_t grid_y{0};          ///< Quadrature grid along y (0: spatstat default).
    std::size_t max_iterations{100}; ///< Newton iterations.
    double tolerance{1e-10};        ///< Convergence tolerance on the relative log-likelihood change.
};

/// @brief Fit of a log-linear Poisson intensity.
/// @par Example
/// @code
/// dm::stats::PoissonProcessFit f;
/// std::println("{}", f.converged); // false
/// @endcode
struct PoissonProcessFit {
    std::vector<double> coefficients;       ///< beta of \f$\lambda(u)=\exp(\beta^\top z(u))\f$.
    std::vector<double> standard_errors;    ///< From the inverse Fisher information.
    linalg::DenseMatrix<double> covariance; ///< Inverse of \f$\sum_jw_j\lambda_jz_jz_j^\top\f$.
    double log_likelihood{};  ///< Berman-Turner log-likelihood \f$\sum_i\log\lambda(x_i)-\sum_jw_j\lambda(u_j)\f$.
    double aic{};             ///< -2 log_likelihood + 2p.
    double expected_count{};  ///< Fitted integral of the intensity over the window (equals n with an intercept).
    std::size_t iterations{}; ///< Newton iterations used.
    bool converged{false};    ///< Whether the tolerance was met.
};

/// @brief Maximum-likelihood regression of an inhomogeneous Poisson intensity on spatial covariates.
///
/// The Poisson log-likelihood \f$\sum_i\log\lambda(x_i)-\int_W\lambda(u)\,du\f$ with
/// \f$\lambda(u)=\exp(\beta^\top z(u))\f$ is approximated by Berman-Turner quadrature and maximised by
/// Newton's method with step halving (the objective is concave). Standard errors come from the
/// observed Fisher information. Matches `spatstat.model::ppm` with the same quadrature scheme
/// (coefficients, `vcov`, `logLik`, `AIC`). Use a finer grid when covariates vary on scales smaller
/// than the default tiles; the fit is otherwise exact for the quadrature, not for the integral.
/// @param points n-by-2 data points.
/// @param window Rectangular window.
/// @param covariates Design row z(x, y) (same length p everywhere; include a 1 for an intercept).
/// @param options Quadrature grid and Newton controls.
/// @return Coefficients, standard errors and log-likelihood.
/// @throws std::invalid_argument For invalid points or window, an empty pattern, or covariate rows of
/// inconsistent length or nonfinite values.
/// @throws std::runtime_error If the Fisher information is singular (collinear covariates).
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(4, 2, std::vector<double>{0.1, 0.2, 0.4, 0.7, 0.8, 0.3, 0.6, 0.9});
/// const auto f = dm::stats::poisson_process_regression(p, {}, [](double, double) {
///     return std::vector<double>{1.0};
/// });
/// std::println("{:.4f}", std::exp(f.coefficients[0])); // 4.0000
/// @endcode
PoissonProcessFit poisson_process_regression(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                             const PointCovariates& covariates,
                                             const PoissonProcessOptions& options = {});

/// @brief Fitted intensity \f$\exp(\beta^\top z(x,y))\f$ at a location.
/// @param fit Fitted model.
/// @param covariates The covariate function used for the fit.
/// @param x Location x.
/// @param y Location y.
/// @return The intensity.
/// @throws std::invalid_argument If the covariate row length does not match the fit.
/// @par Example
/// @code
/// dm::stats::PoissonProcessFit f;
/// f.coefficients = {std::log(50.0), 1.0};
/// const auto z = [](double x, double) { return std::vector<double>{1.0, x}; };
/// std::println("{:.3f}", dm::stats::poisson_process_intensity(f, z, 0.0, 0.5)); // 50.000
/// @endcode
double poisson_process_intensity(const PoissonProcessFit& fit, const PointCovariates& covariates, double x, double y);

/// @brief Nearest-neighbour distance distribution function G(r), reduced-sample estimator.
///
/// \f$\hat G(r)=\#\{i: d_i\le r\le b_i\}/\#\{i: b_i\ge r\}\f$, with \f$d_i\f$ the distance from point
/// i to its nearest neighbour and \f$b_i\f$ its distance to the window boundary (spatstat `Gest`,
/// correction "rs"). Under complete spatial randomness (CSR) with intensity \f$\lambda\f$,
/// \f$G(r)=1-e^{-\lambda\pi r^2}\f$; values above it indicate clustering.
/// @param points n-by-2 point coordinates inside the window (n at least 2).
/// @param window Observation window.
/// @param r Distances (nonnegative).
/// @return One estimate per distance (NaN where no point is at least r from the boundary).
/// @throws std::invalid_argument For an invalid window, points or distances.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(3, 2, std::vector<double>{0.4, 0.5, 0.5, 0.5, 0.5, 0.9});
/// const auto g = dm::stats::nearest_neighbour_g(p, {}, {0.05, 0.2});
/// std::println("{:.3f} {:.3f}", g[0], g[1]); // 0.000 1.000
/// @endcode
/// @par References
/// - A. Baddeley, E. Rubak and R. Turner (2015). *Spatial Point Patterns: Methodology and
///   Applications with R*, section 8.11. Chapman and Hall/CRC. doi:10.1201/b19708
/// @see empty_space_f(), csr_envelope()
std::vector<double> nearest_neighbour_g(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                        const std::vector<double>& r);

/// @brief Empty-space function F(r), reduced-sample estimator on a regular grid of test locations.
///
/// \f$\hat F(r)\f$ is the share of grid locations u with \f$d(u)\le r\le b(u)\f$ among those with
/// \f$b(u)\ge r\f$, where \f$d(u)\f$ is the distance from u to the nearest point and \f$b(u)\f$ to
/// the boundary (spatstat `Fest`, correction "rs"). Under CSR \f$F(r)=1-e^{-\lambda\pi r^2}\f$;
/// values below it indicate clustering (larger empty spaces).
/// @param points n-by-2 point coordinates inside the window (n at least 2).
/// @param window Observation window.
/// @param r Distances (nonnegative).
/// @param grid Test locations per side (cell centres of a grid × grid lattice; at least 2).
/// @return One estimate per distance.
/// @throws std::invalid_argument For an invalid window, points, distances or grid.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(2, 2, std::vector<double>{0.25, 0.5, 0.75, 0.5});
/// const auto f = dm::stats::empty_space_f(p, {}, {0.0, 0.3}, 4);
/// std::println("{:.3f} {:.3f}", f[0], f[1]); // 0.000 1.000
/// @endcode
/// @par References
/// - A. Baddeley, E. Rubak and R. Turner (2015). *Spatial Point Patterns: Methodology and
///   Applications with R*, section 8.10. Chapman and Hall/CRC. doi:10.1201/b19708
/// @see nearest_neighbour_g(), csr_envelope()
std::vector<double> empty_space_f(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                  const std::vector<double>& r, std::size_t grid = 64);

/// @brief Draws n independent uniform points in a rectangle (a binomial process, CSR given n).
/// @param n Number of points.
/// @param window Window.
/// @param seed Random seed.
/// @return n-by-2 coordinates.
/// @throws std::invalid_argument If the window has no positive finite area.
/// @par Example
/// @code
/// const auto p = dm::stats::simulate_csr(5, {.xmax = 2}, 7);
/// std::println("{} {}", p.rows(), p(0, 0) >= 0 && p(0, 0) <= 2); // 5 true
/// @endcode
/// @par References
/// - P. J. Diggle (2013). *Statistical Analysis of Spatial and Spatio-Temporal Point Patterns*,
///   3rd ed., chapter 2. Chapman and Hall/CRC. doi:10.1201/b15326
/// @see csr_envelope()
linalg::DenseMatrix<double> simulate_csr(std::size_t n, const RectangleWindow& window, std::uint64_t seed = 1);

/// @brief Summary function used by csr_envelope().
enum class PointPatternSummary {
    k, ///< Ripley's K; CSR value \f$\pi r^2\f$.
    l, ///< Besag's L; CSR value r.
    g, ///< Nearest-neighbour distribution G; CSR value \f$1-e^{-\lambda\pi r^2}\f$.
    f, ///< Empty-space function F; CSR value \f$1-e^{-\lambda\pi r^2}\f$.
};

/// @brief An observed summary function with its CSR value and simulation envelope.
struct PointPatternEnvelope {
    PointPatternSummary summary{PointPatternSummary::k}; ///< Which function.
    std::vector<double> r;           ///< Distances.
    std::vector<double> observed;    ///< Estimate from the data.
    std::vector<double> theoretical; ///< Value under CSR with the observed intensity.
    std::vector<double> lower;       ///< Pointwise minimum over the simulations.
    std::vector<double> upper;       ///< Pointwise maximum over the simulations.
    std::size_t simulations{};       ///< Number of simulated patterns.
};

/// @brief Pointwise Monte Carlo envelope of a summary function under CSR.
///
/// Simulates `simulations` binomial patterns with the observed number of points in the window and
/// records, at each r, the smallest and largest value of the summary. With s simulations an
/// observed value outside the envelope at a single, pre-chosen r has significance 2/(s + 1)
/// (0.02 for 99); looking at many r inflates that, which is why the global envelope tests exist.
/// @param points Observed n-by-2 points.
/// @param window Window.
/// @param r Distances.
/// @param summary Which function.
/// @param simulations Number of simulated patterns (at least 1).
/// @param seed Random seed.
/// @param correction Edge correction for K and L.
/// @return The envelope.
/// @throws std::invalid_argument For invalid points, window, distances or simulation count.
/// @par Example
/// @code
/// const auto p = dm::stats::simulate_csr(40, {}, 3);
/// const auto e = dm::stats::csr_envelope(p, {}, {0.1}, dm::stats::PointPatternSummary::l, 19);
/// std::println("{} {:.1f}", e.lower[0] <= e.upper[0], e.theoretical[0]); // true 0.1
/// @endcode
/// @par References
/// - A. Baddeley, P. J. Diggle, A. Hardegen, T. Lawrence, R. K. Milne and G. Nair (2014). "On tests
///   of spatial pattern based on simulation envelopes". *Ecological Monographs* 84(3), 477-489.
///   doi:10.1890/13-2042.1
/// @see ripley_k(), besag_l(), nearest_neighbour_g(), empty_space_f()
PointPatternEnvelope csr_envelope(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                  const std::vector<double>& r, PointPatternSummary summary,
                                  std::size_t simulations = 99, std::uint64_t seed = 1,
                                  EdgeCorrection correction = EdgeCorrection::isotropic);

/// @brief Options for kernel_intensity().
struct KernelIntensityOptions {
    double bandwidth{std::numeric_limits<double>::quiet_NaN()}; ///< Gaussian kernel SD; NaN uses 1/8 of the shorter side (spatstat's default).
    bool edge_correction{true}; ///< Divide by the kernel mass inside the window (Diggle's uniform correction).
};

/// @brief Gaussian kernel estimate of the intensity of a point pattern on a grid.
///
/// \f$\hat\lambda(u)=e(u)^{-1}\sum_i k_\sigma(u-x_i)\f$ with an isotropic Gaussian kernel of SD
/// \f$\sigma\f$ and, with edge correction, \f$e(u)=\int_W k_\sigma(u-v)\,dv\f$, which compensates
/// for kernel mass lost outside the window (otherwise \f$e=1\f$). The estimate integrates to about
/// the number of points; \f$\sigma\f$ controls the trade-off between bias and noise.
/// @param points n-by-2 points inside the window (at least one).
/// @param window Window.
/// @param x Grid x coordinates.
/// @param y Grid y coordinates.
/// @param options Bandwidth and edge correction.
/// @return Intensities z[i][j] at (x[i], y[j]), as RPlot::image() expects.
/// @throws std::invalid_argument For an invalid window, points outside it, an empty grid or a
///         nonpositive bandwidth.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> p(1, 2, std::vector<double>{0.5, 0.5});
/// const auto z = dm::stats::kernel_intensity(p, {}, {0.5}, {0.5}, {.bandwidth = 0.1});
/// std::println("{:.2f}", z[0][0]); // 15.92
/// @endcode
/// @par References
/// - P. J. Diggle (1985). "A kernel method for smoothing point process data". *Journal of the
///   Royal Statistical Society C* 34(2), 138-147. doi:10.2307/2347366
/// @see csr_envelope(), poisson_process_regression()
std::vector<std::vector<double>> kernel_intensity(const linalg::DenseMatrix<double>& points,
                                                  const RectangleWindow& window, const std::vector<double>& x,
                                                  const std::vector<double>& y,
                                                  const KernelIntensityOptions& options = {});

} // namespace datamunge::stats
