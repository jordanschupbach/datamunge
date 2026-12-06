/// @file kernel.cpp
/// @brief C++ adapters for summation method names and error bounds.
#include "datamunge/nn/kernel.hpp"

namespace datamunge::nn {

std::string summation_name(Summation method) {
  return datamunge_nn_summation_name(static_cast<int>(method));
}

double summation_error_bound(Summation method, std::int64_t n, DType dtype) {
  double out;
  base::check(datamunge_nn_summation_error_bound(
      static_cast<int>(method), n, static_cast<int>(dtype), &out));
  return out;
}

}  // namespace datamunge::nn
