/// @file medical.cpp
/// @brief Report command adapter for native NoduleMNIST3D preparation.
#ifdef DATAMUNGE_ENABLE_DATA_ASSETS
#include "preparation.hpp"
#include "preparation_impl.h"

#include <cstdio>

int datamunge::datasets::detail::prepare_medical(int argc, char** argv) {
  if (argc != 2) return 1;
  if (datamunge_datasets_prepare_medical(argv[1]) == DATAMUNGE_OK) return 0;
  std::fprintf(stderr, "%s\n", datamunge_last_error());
  return 1;
}
#endif
