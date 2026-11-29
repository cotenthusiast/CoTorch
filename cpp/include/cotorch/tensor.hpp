#pragma once

#include <memory>
#include <vector>

class Tensor {
public:
  Tensor(std::vector<int> dims);

  int numel() const;
  int numel(std::vector<int>) const;

private:
  std::shared_ptr<std::vector<float>> memory;
  std::vector<int> shape;
  std::vector<int> stride;
  int ndim;
  int offset;

  std::vector<int> ideal_strides() const;
  std::vector<int> ideal_strides(std::vector<int>) const;
};
