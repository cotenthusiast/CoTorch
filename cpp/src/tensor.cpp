#include "cotorch/tensor.hpp"

#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

Tensor::Tensor(std::vector<int> dims) {
  int size = numel(dims);
  memory = std::make_shared<std::vector<float>>(size);
  shape = dims;
  stride = ideal_strides(dims);
  ndim = std::size(dims);
  offset = 0;
}

std::vector<int> Tensor::ideal_strides() const { return ideal_strides(shape); }

std::vector<int> Tensor::ideal_strides(std::vector<int> dims) const {
  std::vector<int> ideal_stride = std::vector<int>(std::size(dims));
  ideal_stride[std::size(dims) - 1] = 1;
  for (int i = std::size(dims) - 2; i >= 0; i--) {
    ideal_stride[i] = ideal_stride[i + 1] * dims[i + 1];
  }
  return ideal_stride;
}

int Tensor::numel() const { return numel(shape); }

int Tensor::numel(std::vector<int> dims) const {
  int size = 1;
  for (auto &dim : dims) {
    size *= dim;
  }
  return size;
}
