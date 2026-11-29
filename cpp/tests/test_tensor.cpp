// Tests for cotorch::Tensor. Plain executable, no framework: exit non-zero on
// failure.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "cotorch/tensor.hpp"

int main() {
  std::vector<int> shape = {2, 3};
  Tensor tensor = Tensor(shape);

  if (tensor.numel() != 6) {
    std::fprintf(stderr, "numel: expected 6, got %d\n", tensor.numel());
    return 1;
  }

  return 0;
}
