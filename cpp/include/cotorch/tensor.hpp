#pragma once

#include <memory>
#include <vector>

class Tensor {
public:
  Tensor(std::vector<int> dims);

  Tensor transpose(int dim1 = -1, int dim2 = -2);
  Tensor contiguous();
  bool is_contiguous() const;
  int numel() const;
  int numel(std::vector<int>) const;
  float operator()(std::vector<int>) const;

private:
  std::shared_ptr<std::vector<float>> memory;
  std::vector<int> shape;
  std::vector<int> stride;
  int ndim;
  int offset;

  Tensor(std::shared_ptr<std::vector<float>> memory, std::vector<int> shape,
         std::vector<int> stride, int ndim, int offset = 0);
  std::vector<int> ideal_strides() const;
  std::vector<int> ideal_strides(std::vector<int>) const;
  std::vector<int> unravel(int pos) const;
};
