# mini_autodiff

[![CI](https://github.com/changuhan/mini_autodiff/actions/workflows/ci.yml/badge.svg)](https://github.com/changuhan/mini_autodiff/actions/workflows/ci.yml)

A small reverse-mode automatic differentiation (autodiff) engine written from scratch in Python, with a tiny neural-network library on top.

## What's implemented

- **`Value`**: a scalar that records every operation applied to it, building a computation graph. `backward()` walks the graph in reverse topological order and applies the chain rule to fill in `.grad` on every node.
- **Operations**: `+`, `-`, `*`, `/`, `**` (number exponent), `tanh`, `exp`, `log`
- **Neural network**: `Neuron`, `Layer`, `MLP`, and a `Module` base class that registers parameters and submodules (with name checks; a shared parameter is counted once)
- **Losses**: softmax (shifted by the largest logit so `exp` can't overflow) and negative log-likelihood
- **Tests**: unit tests and numerical gradient checks using central differences

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/changuhan/mini_autodiff.git
cd mini_autodiff
python -m pip install -e ".[dev]"
pytest
```

```python
from mini_autodiff import Value

x = Value(2.0)
y = Value(-3.0)
z = x * y + x.tanh()
z.backward()

print(z.data)  # -5.0359...
print(x.grad)  # dz/dx = y + (1 - tanh(x)**2) = -2.9293...
print(y.grad)  # dz/dy = x = 2.0
```

## Project layout

```text
src/mini_autodiff/
    engine.py   # Value: the scalar autodiff engine
    nn.py       # Module, Neuron, Layer, MLP
    losses.py   # softmax and negative log-likelihood
tests/          # unit tests and numerical gradient checks
```

## Roadmap

- [ ] `Tensor`: a NumPy-backed engine with broadcasting and matrix multiply
- [ ] Train an MLP on MNIST (target: at least 97% test accuracy)
- [ ] Check gradients against PyTorch
- [ ] Benchmark the scalar engine, the tensor engine, and PyTorch

## Relationship to micrograd

This project started from Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) lecture, and the scalar `Value` core began as that code. My additions so far are the `Module` parameter registry, the numerically stable softmax, and the gradient-check test suite. The roadmap above is where the project goes beyond micrograd.

## License

[MIT](LICENSE)
