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

Tensor::Tensor(std::shared_ptr<std::vector<float>> memory,
               std::vector<int> shape, std::vector<int> stride, int ndim,
               int offset)
    : memory(memory), shape(shape), stride(stride), ndim(ndim), offset(offset) {
}

Tensor Tensor::transpose(int dim1, int dim2) {
  if (dim1 < 0) {
    dim1 = ndim + dim1;
  }
  if (dim2 < 0) {
    dim2 = ndim + dim2;
  }
  std::vector<int> new_shape = shape;
  std::vector<int> new_stride = stride;
  std::swap(new_shape[dim1], new_shape[dim2]);
  std::swap(new_stride[dim1], new_stride[dim2]);
  Tensor tensor = Tensor(memory, new_shape, new_stride, ndim, offset);
  return tensor;
}

Tensor Tensor::contiguous() {
  int new_size = numel();
  std::vector<float> buf(new_size);
  for (int i = 0; i < new_size; i++) {
    buf[i] = (*this)(unravel(i));
  }
  auto storage = std::make_shared<std::vector<float>>(std::move(buf));
  Tensor tensor = Tensor(storage, shape, ideal_strides(shape), ndim, 0);
  return tensor;
}

bool Tensor::is_contiguous() const { return ideal_strides() == stride; }

float Tensor::operator()(std::vector<int> idx) const {
  // TODO check if length of strides == length of idx

  int pos = 0;

  for (std::size_t i = 0; i < std::size(idx); i++) {
    pos += stride[i] * idx[i];
  }

  return (*memory)[pos + offset];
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

std::vector<int> Tensor::unravel(int pos) const {
  std::vector<int> idx = std::vector<int>(std::size(stride));
  std::vector<int> ideal = ideal_strides();
  for (std::size_t i = 0; i < std::size(ideal); i++) {
    idx[i] = pos / ideal[i];
    pos %= ideal[i];
  }

  return idx;
}

/*

[1, 2, 3, 4, 5, 6]

[1, 2, 3]
[4, 5, 6]

shape = [2, 3], stride = [3, 1]

= .transpose()

[1, 2, 3, 4, 5, 6]

[1, 4]
[2, 5]
[3, 6]

shape = [3, 2], stride = [1, 3]


*/
