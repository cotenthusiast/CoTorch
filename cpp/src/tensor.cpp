#include "cotorch/tensor.hpp"

#include <cstddef>
#include <iostream>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

// ---------- construction ----------
Tensor::Tensor(std::vector<int> dims) {
  int size = numel(dims);
  memory_ = std::make_shared<std::vector<float>>(size);
  shape_ = dims;
  stride_ = ideal_strides(dims);
  offset_ = 0;
}

Tensor::Tensor(std::shared_ptr<std::vector<float>> memory,
               std::vector<int> shape, std::vector<int> stride, int offset)
    : memory_(memory), shape_(shape), stride_(stride), offset_(offset) {}

// ---------- factories ----------
Tensor Tensor::zeros(std::vector<int> shape) { return Tensor(shape); }
Tensor Tensor::ones(std::vector<int> shape) { return full(shape, 1); }
Tensor Tensor::full(std::vector<int> shape, float value) {
  Tensor T = Tensor(shape);
  T.fill(value);
  return T;
}
Tensor Tensor::arange(int n) {
  Tensor T = Tensor({n});
  for (int i = 0; i < n; i++) {
    T({i}) = static_cast<float>(i);
  }
  return T;
}
// TODO add arange override for more specific requirements like start/end etc
Tensor Tensor::from_data(std::vector<float> values, std::vector<int> shape) {
  auto storage = std::make_shared<std::vector<float>>(std::move(values));
  Tensor T = Tensor(storage, shape, ideal_strides(shape));
  return T;
}

// ---------- random factories ----------
// One shared generator for the whole library. The anonymous namespace
// means it's only visible inside this file.
namespace {
std::mt19937
    gen(42); // fixed default seed, like PyTorch: reproducible out of the box
}

// ---------- random factories ----------
void Tensor::manual_seed(unsigned int seed) { gen.seed(seed); }

Tensor Tensor::rand(std::vector<int> shape, float low, float high) {
  Tensor T = Tensor(shape);
  std::uniform_real_distribution<float> dist(low, high); // [low, high)
  for (float &x : *T.memory_) {
    x = dist(gen);
  }
  return T;
}

Tensor Tensor::randn(std::vector<int> shape, float mean, float stddev) {
  Tensor T = Tensor(shape);
  std::normal_distribution<float> dist(mean, stddev);
  for (float &x : *T.memory_) {
    x = dist(gen);
  }
  return T;
}

// ---------- views ----------
Tensor Tensor::transpose(int dim1, int dim2) const {
  if (dim1 < 0) {
    dim1 = ndim() + dim1;
  }
  if (dim2 < 0) {
    dim2 = ndim() + dim2;
  }
  std::vector<int> new_shape = shape_;
  std::vector<int> new_stride = stride_;
  std::swap(new_shape[dim1], new_shape[dim2]);
  std::swap(new_stride[dim1], new_stride[dim2]);
  Tensor tensor = Tensor(memory_, new_shape, new_stride, offset_);
  return tensor;
}

// ---------- layout ----------
Tensor Tensor::contiguous() const {
  int new_size = numel();
  std::vector<float> buf(new_size);
  for (int i = 0; i < new_size; i++) {
    buf[i] = (*this)(unravel(i));
  }
  auto storage = std::make_shared<std::vector<float>>(std::move(buf));
  Tensor tensor = Tensor(storage, shape_, ideal_strides(shape_), 0);
  return tensor;
}

bool Tensor::is_contiguous() const { return ideal_strides() == stride_; }

// ---------- size ----------
int Tensor::numel() const { return numel(shape_); }

int Tensor::numel(std::vector<int> dims) {
  int size = 1;
  for (auto &dim : dims) {
    size *= dim;
  }
  return size;
}

// ---------- element access ----------
float Tensor::operator()(std::vector<int> idx) const {
  // TODO check if length of strides == length of idx

  return (*memory_)[flat_index(idx) + offset_];
}

float &Tensor::operator()(std::vector<int> idx) {
  // TODO check if length of strides == length of idx

  return (*memory_)[flat_index(idx) + offset_];
}

Tensor &Tensor::fill(float value) {
  int size = numel();
  for (int i = 0; i < size; i++) {
    (*this)(unravel(i)) = value;
  }
  return *this;
}

// ---------- getters ----------
std::vector<int> Tensor::shape() const { return shape_; }
std::vector<int> Tensor::stride() const { return stride_; }
int Tensor::offset() const { return offset_; }
int Tensor::ndim() const { return static_cast<int>(shape_.size()); }

// ---------- display ----------
std::ostream &operator<<(std::ostream &os, const Tensor &t) {
  std::vector<int> idx = {};
  t.print_recursive(os, idx);
  return os;
}
void Tensor::print() const { std::cout << *this << '\n'; }

// ---------- helpers ----------
std::vector<int> Tensor::ideal_strides() const { return ideal_strides(shape_); }

std::vector<int> Tensor::ideal_strides(std::vector<int> dims) {
  std::vector<int> ideal_stride = std::vector<int>(std::size(dims));
  ideal_stride[std::size(dims) - 1] = 1;
  for (int i = std::size(dims) - 2; i >= 0; i--) {
    ideal_stride[i] = ideal_stride[i + 1] * dims[i + 1];
  }
  return ideal_stride;
}

std::vector<int> Tensor::unravel(int pos) const {
  std::vector<int> idx = std::vector<int>(std::size(stride_));
  std::vector<int> ideal = ideal_strides();
  for (std::size_t i = 0; i < std::size(ideal); i++) {
    idx[i] = pos / ideal[i];
    pos %= ideal[i];
  }

  return idx;
}

int Tensor::flat_index(std::vector<int> idx) const {
  int pos = 0;

  for (std::size_t i = 0; i < std::size(idx); i++) {
    pos += stride_[i] * idx[i];
  }

  return pos;
}

void Tensor::print_recursive(std::ostream &os, std::vector<int> &idx) const {
  if (static_cast<int>(std::size(idx)) == ndim()) {
    os << (*this)(idx);
    return;
  }
  os << "[";
  for (int i = 0; i < shape_[std::size(idx)]; i++) {
    if (i > 0) {
      os << ", ";
    }
    idx.push_back(i);
    print_recursive(os, idx);
    idx.pop_back();
  }
  os << "]";
}
