# Lesson 08b — Static Graphs, Fusion, and GPU Execution

|Focus|Topics|
|---|---|
| Companion extension | Graph capture and compilation, operator fusion, CUDA Graphs, GPU execution topology, distributed communication |

Lesson 08a followed autograd through PyTorch's eager execution model. This companion lesson asks a systems question: when the same computation runs many times, what work can a compiler or runtime analyze once, and what work can it avoid repeating?

This material extends beyond a specific chapter of *Deep Learning*. It connects computation graphs to compiler and GPU-runtime design.

## Objectives

By the end of this lesson you should be able to:

- distinguish PyTorch's eager autograd graph, a compiler's captured graph, and a CUDA Graph;
- explain how stable graph structure can enable specialization and operator fusion;
- explain how CUDA Graph replay reduces CPU and driver launch overhead without fusing kernels;
- describe which setup is persistent for GPU warps and NCCL communicators;
- identify the constraints and tradeoffs of static execution.

## One Program, Several Graphs

The word *graph* is used for several different runtime objects. They are related, but not interchangeable.

| Mechanism | What it represents | What it can improve |
|---|---|---|
| Eager autograd graph | Operations recorded for one differentiable execution | Computes gradients by reverse-mode automatic differentiation |
| Compiler graph | Captured or traced program operations, often with guards and specialized assumptions | Enables graph-level optimization, code generation, and operator fusion |
| CUDA Graph | A captured sequence of GPU work such as kernel launches and copies | Replays that sequence with less repeated CPU/driver launch overhead |

In ordinary eager PyTorch, Python dispatches operations as the program runs. Autograd records the operations needed for backward when gradients are enabled. That graph is generally rebuilt on each forward pass.

Compilers can capture a region of the program and analyze multiple operations together. CUDA Graph capture instead records GPU work for later replay. CUDA Graph replay does not, by itself, combine kernels into fused kernels; compilation and graph replay are separate optimizations and can be used together.

## Operator Fusion

Consider a sequence of elementwise operations:

```python
y = x * scale
y = y + bias
y = torch.relu(y)
```

An eager execution may launch separate GPU kernels and materialize intermediate tensors. A compiler that sees the whole region may generate one kernel that reads `x`, applies scaling, bias, and ReLU, then writes the final result. This can reduce launch count and avoid writing and rereading intermediate values from device memory.

Fusion is not always possible or beneficial. A matrix multiplication may remain a highly optimized library kernel while nearby pointwise operations are fused around it. Compilers must account for dependencies, data layouts, numerical behavior, register pressure, and hardware-specific tradeoffs.

In PyTorch, `torch.compile` can capture and compile model regions:

```python
compiled_model = torch.compile(model)
output = compiled_model(inputs)
```

The first calls may include tracing and compilation overhead. The compiler can reuse a compiled variant while its assumptions remain valid. Guards on shapes, dtypes, devices, and Python values may cause a new specialization; unsupported or highly dynamic code can produce graph breaks and run partly in eager mode. Inspect compiler diagnostics rather than assuming the entire model became one static graph.

## Investigation 1 — When Fusion Helps

For a tensor with $N$ elements, each separate elementwise pass may read and write data, in addition to paying launch overhead. A fused pass can often read the input once and write the result once. The potential gain is especially relevant when the operations are bandwidth-bound and the intermediate tensors are large.

Try this experiment on a CUDA device:

```python
import torch

def pointwise(x, scale, bias):
    return torch.relu(x * scale + bias)

x = torch.randn(1_000_000, device="cuda")
scale = 0.75
bias = 0.2

eager = pointwise(x, scale, bias)
compiled_pointwise = torch.compile(pointwise)
compiled = compiled_pointwise(x, scale, bias)

torch.testing.assert_close(eager, compiled)
```

Measure repeated calls after compilation and synchronize CUDA around manual timing. Account for compilation warmup, allocator behavior, and measurement noise. A speedup is workload- and hardware-dependent; the useful first observation is whether the compiler captured and fused the operations.

## CUDA Graph Capture and Replay

If the same GPU work is launched repeatedly, CPU dispatch and driver launch overhead can become significant, especially for workloads made of many small kernels. A CUDA Graph captures a sequence of GPU operations and replays it with fewer host-side launch steps.

Replay expects stable inputs, outputs, and memory addresses. A typical pattern copies each new batch into a persistent input buffer and replays the captured work:

```python
static_input = torch.empty_like(example_input, device="cuda")

# Warm up allocations and kernels on a side stream before capture.
warmup_stream = torch.cuda.Stream()
warmup_stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(warmup_stream):
    for _ in range(3):
        _ = model(static_input)
torch.cuda.current_stream().wait_stream(warmup_stream)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_output = model(static_input)

for batch in batches:
    static_input.copy_(batch)
    graph.replay()
    consume(static_output)
```

This sketch assumes a CUDA model and a capture-compatible forward pass. Real applications must ensure warmup and capture happen on the correct streams, maintain static buffer lifetimes, and avoid unsupported synchronization or dynamic allocation patterns inside the captured region. Consult the PyTorch CUDA Graph documentation for the exact requirements of the installed version.

CUDA Graphs can reduce repeated launch overhead, but they do not automatically reduce the number of kernels or fuse operations. A compiler may fuse operations first; a CUDA Graph may then capture and replay the resulting launches.

## Topology and One-Time Setup

Some execution structures are established outside the per-iteration graph. Reusing them avoids repeating setup work and gives the runtime a stable context in which to schedule operations.

### GPU Warps

A warp is a hardware-defined group of GPU threads that execute in a coordinated way. On NVIDIA GPUs, a warp currently has 32 threads. A warp is not a Python object or a topology that PyTorch constructs anew for every tensor operation.

Kernel launch geometry, such as threads per block, determines how threads are grouped into warps. The compiler and hardware use that geometry, register use, and shared-memory use to schedule work and determine occupancy. Stable shapes and launch configurations can help compilation choose specialized kernels, but a static computation graph does not create or reserve a warp topology once and then reuse it.

### NCCL Communicators and Collectives

Distributed training typically initializes a process group and its NCCL communicators once for a set of ranks and devices. Initialization establishes rank membership and communication context; it is not normally repeated for every minibatch. Each training iteration then issues collectives such as all-reduce using that persistent setup.

```text
initialize processes, devices, and process group once
for each training iteration:
    forward and backward
    all-reduce gradients on the existing communicator
    optimizer update
```

Stable iteration structure can make communication scheduling easier to capture or optimize. Some supported stacks can capture NCCL work as part of CUDA Graph execution, subject to PyTorch, NCCL, and workload constraints. Graph capture does not replace communicator initialization, and communicator setup does not itself require a static model graph.

The useful distinction is between persistent infrastructure and repeated work: initialize devices, process groups, and communicators at the appropriate lifecycle boundary; then reuse them. Capturing a repeated step can reduce launch overhead and stabilize the schedule, but it does not eliminate communication cost or make every distributed workload capture-compatible.

## Investigation 2 — Identify the Repeated Work

For a training step, list each action under one of these categories:

1. Process or device initialization, done once per worker lifetime.
2. Compilation or specialization, done initially and possibly repeated when assumptions change.
3. Per-step computation and communication, repeated for each batch.
4. Replay or dispatch overhead, paid when launching the per-step work.

Then ask which categories a compiler, CUDA Graph, or persistent process group could affect. This prevents conflating setup, optimization, and execution costs.

## When Static Execution Is a Good Fit

Static or captured execution is most attractive when a region repeats many times with stable shapes, dtypes, control flow, and memory usage. Examples include fixed-shape inference, repeated training steps, and regular distributed collectives.

It is less convenient when sequence lengths vary widely, Python control flow depends on tensor values, memory allocation changes every step, or the workload runs too few times to amortize compilation and capture. Systems address these cases with guards, multiple specializations, graph breaks, padding/bucketing, or eager fallback, each with its own tradeoffs.

The goal is not to make every model static. It is to identify stable repeated regions where analysis and setup can be amortized without making the program brittle or difficult to maintain.

## Source Reading

Explore the documentation and source for the versions you use:

- PyTorch `torch.compile` and its graph-break and recompilation diagnostics;
- PyTorch CUDA Graphs: capture requirements, memory lifetime, and replay;
- CUDA programming guide sections on SIMT execution and warps;
- NCCL communicator initialization and collective operations;
- PyTorch distributed documentation for `ProcessGroupNCCL` and graph-capture constraints.

The details evolve quickly. Treat compiler output and runtime documentation for your installed versions as the source of truth.

## Exercises

### 1

Draw the sequence of eager operations for `relu(x * scale + bias)`. Propose a fused kernel and identify which intermediate memory traffic it could remove.

### 2

Compare eager and `torch.compile` execution for the pointwise example. Separate first-call compilation time from steady-state execution, and inspect whether graph breaks or recompilations occurred.

### 3

Explain why CUDA Graph replay can reduce launch overhead without fusing kernels. Name two constraints that static input and output buffers impose on a program.

### 4

For distributed data-parallel training, identify which work initializes the NCCL communicator and which collective repeats every step. Explain why communicator initialization and CUDA Graph capture solve different problems.

### 5

Describe a model with dynamic shapes or data-dependent control flow where eager execution may be easier to maintain than a fully captured graph. Suggest one way to make part of the workload more stable.

## Summary

- Eager autograd records differentiable operations for gradient computation; compiler graphs and CUDA Graphs have different purposes.
- Compiler fusion can combine operations, reducing kernel launches and intermediate memory traffic.
- CUDA Graph replay reduces repeated host launch overhead but does not itself fuse kernels.
- Warps are hardware execution groups; NCCL communicators are persistent distributed-runtime objects. Neither is recreated by autograd for every operation.
- Static execution can amortize analysis and setup for stable repeated workloads, but dynamic behavior, memory constraints, compilation overhead, and compatibility matter.

## Next Lesson

**Lesson 09 — Learning Algorithms and the ML Pipeline**

We will connect the book's definition of a learning algorithm to datasets, training and test splits, and a complete PyTorch training loop.