#pragma once
/// @file circular_plots.hpp
/// @brief Circular-data figures: rose diagram, kernel density on the circle, and the mean
/// direction with its confidence interval.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <limits>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_circular().
struct CircularPlotOptions {
    std::size_t bins{24};      ///< Rose-diagram sectors.
    /// Von Mises kernel concentration (NaN: the plug-in rule of circular_kde_concentration()).
    double kernel_concentration{std::numeric_limits<double>::quiet_NaN()};
    double confidence{0.95};   ///< Coverage of the mean-direction interval (circular_summary()).
    bool compass{false};       ///< Zero at north and clockwise, with N/E/S/W labels (else zero at east, counterclockwise).
    bool von_mises{true};      ///< Overlay the maximum-likelihood von Mises density.
};

/// @brief Plug-in concentration for a von Mises kernel density estimate.
///
/// Taylor's rule \f$\nu=\left[3n\hat\kappa^2I_0(2\hat\kappa)/\{4\sqrt\pi I_0(\hat\kappa)^2\}\right]^{2/5}\f$,
/// with \f$\hat\kappa\f$ the von Mises maximum-likelihood concentration (capped at 300). It is
/// derived for von Mises data and oversmooths multimodal data.
/// @param angles Angles in radians.
/// @return The kernel concentration ν.
/// @throws std::invalid_argument For fewer than 2 angles.
/// @par Example
/// @code
/// const auto x = dm::stats::von_mises_sample(200, 0.0, 2.0, 1);
/// std::println("{:.0f}", dm::stats::circular_kde_concentration(x)); // 15
/// @endcode
/// @par References
/// - C. C. Taylor (2008). "Automatic bandwidth selection for circular density estimation".
///   *Computational Statistics & Data Analysis* 52(7), 3493-3500. doi:10.1016/j.csda.2007.11.003
/// @see circular_kde(), plot_circular()
double circular_kde_concentration(const std::vector<double>& angles);

/// @brief Von Mises kernel density estimate \f$\hat f(\theta)=\frac{1}{2\pi nI_0(\nu)}\sum_j
/// e^{\nu\cos(\theta-\theta_j)}\f$ at the given points.
/// @param angles Data angles in radians.
/// @param at Evaluation angles in radians.
/// @param concentration Kernel concentration ν > 0.
/// @return Density values (per radian; they integrate to 1 over the circle).
/// @throws std::invalid_argument For no angles or a nonpositive concentration.
/// @par Example
/// @code
/// std::println("{:.4f}", dm::stats::circular_kde({0.0}, {0.0}, 1e-9)[0]); // 0.1592
/// @endcode
/// @par References
/// - N. I. Fisher (1993). *Statistical Analysis of Circular Data*. Cambridge University Press,
///   section 2.2.
/// @see circular_kde_concentration()
std::vector<double> circular_kde(const std::vector<double>& angles, const std::vector<double>& at,
                                 double concentration);

/// @brief Circular data display: a rose diagram (left) and the kernel density drawn radially
/// around the unit circle with the data as dots on it (right), each with the mean resultant
/// vector; the rose diagram also has the confidence arc of the mean direction.
///
/// Sector radii are proportional to the square root of the counts, so that sector areas are
/// proportional to frequency. In the right panel the density is drawn at radius 1 + f(θ)/max f,
/// with the maximum-likelihood von Mises density (dashed red) when requested. The arrow has
/// length \f$\bar R\f$ (the unit circle is length 1); the arc is the circular_summary() interval
/// and is omitted when that interval is undefined.
/// @param angles Angles in radians (mathematical convention: zero at east, counterclockwise;
///        with `compass`, give them as bearings in radians, zero at north and clockwise).
/// @param options Display options.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For fewer than 2 angles, zero bins, or as
///         circular_kde_concentration().
/// @par Example
/// @code
/// const auto x = dm::stats::von_mises_sample(100, 1.0, 3.0, 2);
/// std::println("{}", dm::stats::plot_circular(x).panel_count()); // 2
/// @endcode
/// @par References
/// - N. I. Fisher (1993). *Statistical Analysis of Circular Data*. Cambridge University Press,
///   chapter 2.
/// - K. V. Mardia and P. E. Jupp (2000). *Directional Statistics*. Wiley, chapter 1.
/// @see circular_summary(), von_mises_fit(), circular_kde()
[[nodiscard]] graphics::RLayout plot_circular(const std::vector<double>& angles, const CircularPlotOptions& options = {});

} // namespace datamunge::stats
