# Lesson 08a — Computational Graphs and Autograd

|Book|Chapter|Section|
|---|---|---|
| Deep Learning | 4 — Numerical Computation; 6 — Deep Feedforward Networks | Section 4.3 (revisit); Section 6.5 |

Lesson 07 used `loss.backward()` to obtain gradients during optimization. This lesson opens that black box: how PyTorch records tensor operations, applies the chain rule in reverse, and manages gradients and graph lifetime.

## Objectives

By the end of this lesson you should be able to:

- explain how a forward computation forms a directed acyclic graph;
- inspect `requires_grad`, `grad_fn`, and leaf tensors;
- describe reverse-mode automatic differentiation using the chain rule;
- explain gradient accumulation and when to clear gradients;
- distinguish `detach()` from `torch.no_grad()`;
- use `torch.autograd.Function` to define a custom derivative;
- reason about graph lifetime and `retain_graph`.

## Motivation

An optimizer needs derivatives of the loss with respect to model parameters. For a model with millions of parameters and one scalar loss, computing each derivative independently would be wasteful. Reverse-mode automatic differentiation reuses intermediate results from the forward computation and propagates gradients backward through the operations.

PyTorch records the operations that participate in a differentiable computation. Calling `backward()` seeds the output with a gradient and asks the autograd engine to propagate it to the relevant inputs.

## Computational Graphs

A computational graph is a directed acyclic graph (DAG). Tensor values are the data flowing through it, and operations connect inputs to outputs. For example:

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)
z = x * y + x**2
```

The computation can be represented as:

```text
x ──┬── multiply ──┐
y ──┘               add ── z
x ───── square ────┘
```

The same value `x` feeds two operations. During the backward pass, contributions from both paths are added when computing the gradient with respect to `x`.

## Investigation 1 — Inspecting Autograd Metadata

```python
x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)

a = x * y
b = x**2
z = a + b

print(f"z: {z}")
print(f"z.grad_fn: {z.grad_fn}")
print(f"a.grad_fn: {a.grad_fn}")
print(f"x.grad_fn: {x.grad_fn}")
print(f"x.is_leaf: {x.is_leaf}")
```

`grad_fn` identifies the autograd function that produced a tensor. A leaf tensor such as `x`, created by the user with `requires_grad=True`, has no `grad_fn`; it is a starting point for gradient accumulation. The exact printed function names are implementation details and can vary between PyTorch versions.

Autograd does not store a symbolic formula for the whole program. Operations with autograd support provide backward rules, and the engine composes those local rules during the reverse pass.

## Forward Pass and Reverse Pass

For `z = xy + x^2`, the derivatives are:

$$
\frac{\partial z}{\partial x} = y + 2x, \qquad
\frac{\partial z}{\partial y} = x
$$

```python
z.backward()

print(f"dz/dx = {x.grad}")  # 10
print(f"dz/dy = {y.grad}")  # 3
```

Because `z` is scalar, PyTorch implicitly starts the backward pass with a gradient of 1. For a non-scalar output, provide the vector-Jacobian product seed explicitly, for example `output.backward(torch.ones_like(output))`.

At each operation, autograd combines the incoming gradient with the local derivative and sends contributions toward the inputs. This is the chain rule applied to the executed program. More generally, the engine computes vector-Jacobian products, avoiding the need to construct a full Jacobian matrix.

## Investigation 2 — Gradients Accumulate

Gradients of leaf tensors accumulate into their `.grad` fields. They are added to existing values rather than overwritten:

```python
x = torch.tensor(2.0, requires_grad=True)

for _ in range(3):
    (x**2).backward()
    print(x.grad.item())  # 4, 8, 12
```

Training loops typically clear them before each backward pass:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Accumulation is useful when intentionally combining gradients across multiple computations or minibatches. Otherwise, forgetting to clear gradients changes the update being applied.

## Investigation 3 — Stopping Gradient Flow

`detach()` returns a tensor disconnected from the current autograd graph. The detached value can still be used in later computations, but those computations do not send gradients through the detached edge.

```python
x = torch.tensor(3.0, requires_grad=True)
y = x**2
y_detached = y.detach()
z = y_detached + 1.0

print(y.grad_fn is not None)        # True
print(y_detached.grad_fn is None)   # True
print(z.requires_grad)              # False
```

`torch.no_grad()` instead disables autograd recording for operations performed inside a context. It is commonly used for inference or for updates to parameters:

```python
x = torch.tensor(3.0, requires_grad=True)

with torch.no_grad():
    y = x**2

print(y.requires_grad)  # False
```

Use `detach()` when a particular tensor value should be treated as a boundary in a larger computation. Use `no_grad()` when a region of operations should not be recorded.

## Investigation 4 — A Custom Autograd Function

Operations built from existing PyTorch operations usually need no custom derivative. A custom `torch.autograd.Function` is appropriate when an operation needs a specialized forward or backward implementation.

```python
class ReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp_min(0)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * (x > 0).to(grad_output.dtype)


x = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
y = ReLU.apply(x)
y.sum().backward()

print(y)      # tensor([0., 0., 2.], grad_fn=<...>)
print(x.grad) # tensor([0., 0., 1.])
```

This backward rule uses the convention that the derivative of ReLU at zero is zero. Custom backward implementations should match the intended mathematical operation and be checked against finite differences or `torch.autograd.gradcheck` in double precision.

## Investigation 5 — Graph Lifetime

By default, PyTorch releases saved intermediates after a backward pass when they are no longer needed. Reusing the same graph for another backward pass therefore usually fails:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x**3

y.backward()
try:
    y.backward()
except RuntimeError as error:
    print(error)
```

If the same graph genuinely needs another backward traversal, `retain_graph=True` keeps it available. Clear accumulated leaf gradients between passes if the goal is to compare one pass with another:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x**3

y.backward(retain_graph=True)
x.grad.zero_()
y.backward()

print(x.grad)  # 12
```

Retaining a graph keeps saved tensors in memory. Prefer recomputing the forward pass when practical, and use retention only when the computation requires it.

## Companion Insight

Reverse mode is especially effective when a computation has many inputs but only a few outputs, as in neural network training with a scalar loss. Its backward pass computes gradients with respect to all relevant inputs in work on the order of a small number of forward evaluations, rather than one independent differentiation per parameter.

PyTorch's autograd engine traverses the recorded graph and schedules backward functions while accumulating gradients where paths meet. The Python API provides the interface; the engine and many operation kernels are implemented in lower-level code.

## Source Reading

In the PyTorch source tree, start with:

```text
torch/autograd/__init__.py
torch/csrc/autograd/engine.cpp
```

Find the Python `backward()` entry point and trace how it hands work to the autograd engine. Then locate a simple operation's derivative definition and compare it with the local rule applied in the examples above. Source organization can change between PyTorch versions, so use the version you have installed.

## Exercises

### 1

For $f(x) = \sin(x)e^{-x}$ at $x=1$, derive the analytical derivative and compare it with the value produced by `backward()`.

### 2

Use a small neural network and a scalar loss to check which parameters receive gradients after `backward()`. Include a parameter that is not used in the forward computation and explain its `.grad` value.

### 3

Build two computations that differ only by a `detach()` between operations. Compare the resulting gradients and describe exactly where gradient flow stops.

### 4

Implement a custom `torch.autograd.Function` for $f(x)=x^3$. Verify its backward rule against the analytical derivative and `torch.autograd.gradcheck`.

### 5

Call `backward()` repeatedly with and without clearing `.grad`. Explain the difference between gradient accumulation and retaining the computation graph.

## Summary

PyTorch records differentiable operations during the forward pass and uses reverse-mode automatic differentiation to propagate gradients through them.

- `requires_grad` opts a tensor into gradient tracking.
- `grad_fn` links a non-leaf result to the operation that produced it.
- `backward()` applies local derivative rules in reverse and accumulates gradients in leaf `.grad` fields.
- `detach()` disconnects a tensor from its graph; `torch.no_grad()` disables recording in a region.
- Graph intermediates are normally released after backward; `retain_graph=True` should be used sparingly.

## Next Lesson

**Lesson 08b — Static Graphs, Fusion, and GPU Execution**

We will look beyond gradient calculation: how compilers and runtimes use stable computation structure to fuse operators, capture GPU work, and reuse distributed communication setup.