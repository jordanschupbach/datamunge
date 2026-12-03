/// @file gradient.cpp
/// @brief Sobel gradient field on a grey-level grid (wrapper over datamunge/cv/gradient.h).

#include <datamunge/cv/gradient.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/cv/gradient.h>

namespace datamunge::cv {

GradientField sobel_gradient(const std::vector<double>& gray, int width, int height) {
    GradientField g{width, height, std::vector<double>(gray.size()), std::vector<double>(gray.size())};
    base::check(datamunge_cv_sobel_gradient(gray.data(), gray.size(), width, height, g.gx.data(), g.gy.data()));
    return g;
}

}  // namespace datamunge::cv
