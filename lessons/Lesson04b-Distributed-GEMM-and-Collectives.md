# Lesson 04b — Distributed GEMM and Collective Communication

|Book|Chapter|Section|
|---|---|---|
| Deep Learning | 2 — Linear Algebra | Revisit §2.2, Multiplying Matrices and Vectors |
| [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) | Collective Operations | AllReduce, ReduceScatter, AllGather |

Previous lesson: [Lesson 04a — CUDA shared memory and GEMM: From Naïve to Tiled](./Lesson04a-CUDA-GEMM-From-Naive-to-Tiled.md)

## Objectives

By the end of this lesson you should be able to:

- predict whether splitting a GEMM produces **partial sums** or **distinct pieces** of the output;
- use `torch.distributed.all_reduce` and verify the result on every process;
- trace a ring all-reduce and estimate how many bytes each GPU sends;
- explain when averaging gradients across GPUs gives the same answer as training on one combined batch.

## Motivation

In Lesson 04a, a thread accumulated an output element one tile at a time. Suppose two GPUs now handle different tiles along the inner dimension $K$. Both finish their local GEMMs. Does either GPU have a single finished output element?

Consider the smallest case: one row times one column. Split the dot product down the middle:

```text
GPU 0: [1, 2] · [5, 6] = 17
GPU 1: [3, 4] · [7, 8] = 53
```

The answer is **70**, not `[17, 53]`. Shared memory and `__syncthreads()` helped threads cooperate inside one block; neither can combine values owned by different GPUs. Now we need communication as part of the matrix multiplication itself.

## Investigation 1 — Split the Same GEMM Two Ways

For $C = AB$, the shape of the desired output tells us what to communicate.

| Split | What each GPU computes | If every GPU needs the full $C$ |
|---|---|---|
| Split the **rows of $A$**; give each GPU all of $B$ | Finished rows of $C$: $A_0 B$ and $A_1 B$ | **All-gather** the row blocks in order |
| Split the **columns of $A$** and corresponding **rows of $B$** | Two matrices the shape of $C$, each missing terms: $A_0 B_0$ and $A_1 B_1$ | **All-reduce** the matrices with `SUM` |

If the next operation can consume just its own finished rows, the first layout needs **no communication** at this boundary. In the second layout, even a GPU that needs just one finished row needs contributions from its peer.

## Investigation 2 — Run an All-Reduce in PyTorch

A **rank** is a process's index in a communication group; **world size** is the number of processes in the default group. `torchrun` starts the processes and assigns their ranks. Save this as `split_gemm.py`. Each of the two ranks owns only its slice of $A$ and $B$:

```python
import argparse
import os

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu")
    if args.cuda:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)

    dist.init_process_group("nccl" if args.cuda else "gloo")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("This example splits K across exactly two ranks.")
        rank = dist.get_rank()
        a = torch.tensor([[1., 2.]] if rank == 0 else [[3., 4.]], device=device)
        b = torch.tensor([[5.], [6.]] if rank == 0 else [[7.], [8.]], device=device)
        c = a @ b
        partial = c.item()
        dist.all_reduce(c, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(c, torch.tensor([[70.]], device=device))
        print(f"rank {rank}: partial={partial}, full={c.item()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

On one machine with a Gloo-enabled PyTorch build, run:

```bash
torchrun --master-addr=127.0.0.1 --master-port=29873 --nproc-per-node=2 split_gemm.py
```

Both processes connect through the same local port; choose another if it is in use. On macOS, if Gloo cannot resolve a local network interface, prefix the command with `GLOO_SOCKET_IFNAME=lo0` to use loopback. With two visible NVIDIA GPUs and an NCCL-enabled build, append `--cuda` to the same command. `LOCAL_RANK` selects a distinct GPU for each process on this machine.

```text
rank 0: partial=17.0, full=70.0
rank 1: partial=53.0, full=70.0
```

The lines may appear in either order. The important observation is that **both** ranks now hold `70.0`. `all_reduce` updates `c` **in place**; it does not return the summed tensor. A `reduce` to rank 0 instead would guarantee the finished result only on rank 0.

Every rank in the group must call matching collectives in the same order, with compatible buffers (here, identical shape and dtype). Putting the `all_reduce` inside `if rank == 0:` would leave rank 0 waiting for a peer that never joins. Put rank-specific *logging* behind that condition, not the collective.

## CUDA Insight — Where Do the Bytes Go?

All-reduce specifies the **result**, not a particular algorithm. One implementation is a ring. To see the two phases, pretend each rank holds four numbers and the two ranks need their elementwise sum:

| Phase | Rank 0 | Rank 1 |
|---|---|---|
| Start | `[1, 2 \| 3, 4]` | `[10, 20 \| 30, 40]` |
| **Reduce-scatter** | Send right half, receive peer's left half, add: `[11, 22]` | Send left half, receive peer's right half, add: `[33, 44]` |
| **All-gather** | Receive finished right half: `[11, 22, 33, 44]` | Receive finished left half: `[11, 22, 33, 44]` |

Notice that the second phase does **no arithmetic**. After reduce-scatter, every element is already finished *somewhere*. If the next operation wants a sharded result, we can stop there. Otherwise all-gather copies the finished chunks to their peers.

For $P$ ranks and an $S$-byte input **per rank**, split the input into $P$ equal chunks. Each ring step sends one chunk to a neighbor and receives another. It takes $P-1$ steps to accumulate all contributions to the owned chunk, then $P-1$ more to distribute the finished chunks. Each rank therefore sends

$$
2(P-1)\frac{S}{P}\ \text{bytes}
$$

and receives the same amount. For four GPUs and a 64 MiB input per GPU, that's **96 MiB sent per GPU**, not 96 MiB for the whole group. This is a traffic model, not a timing guarantee: many small messages pay startup latency repeatedly, while large messages can be limited by link bandwidth. NCCL can choose other algorithms, such as trees, depending on message size and topology.

## Companion Insight — Why Does Training Average Gradients?

The split GEMM required a **sum**: dividing 70 by two would change the matrix product. Data-parallel training uses the same communication primitive for a different mathematical objective. Each rank holds a model replica and computes a gradient from different examples. If both ranks average their losses over equally sized batches, the gradient of the combined mean loss is $(g_0 + g_1)/2$.

What if rank 0 processes one example with gradient `2`, while rank 1 processes three examples with mean gradient `6`? Averaging the rank means gives `4`, but the mean over examples is `(1 × 2 + 3 × 6) / 4 = 5`. For uneven batches, sum the **local gradient sums** and divide by the **global example count** to get this objective.

PyTorch's `DistributedDataParallel` (DDP) normally synchronizes and averages gradients for you; don't manually all-reduce them again. Rather than communicating one parameter at a time, DDP groups gradients into **buckets**. When one bucket is ready during backward, its reduction can overlap with computation of gradients for earlier layers. Larger buckets amortize communication startup, but can also delay the first reduction.

## Source Reading

1. In PyTorch's [`distributed_c10d.py`](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py), find `def all_reduce`. Follow the default process-group path. Where does it pass the tensor to the backend, and what does `async_op=True` return instead of `None`?
2. In [`ProcessGroupNCCL.cpp`](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp), search for `ncclAllReduce`. Identify the buffer, element count, data type, reduction operator, and CUDA stream. Which arguments specify *what* to compute? Is a ring required by the call?

## Exercises

### 1

Change the experiment to `dist.reduce(c, dst=0)`. Move the assertion and the print so they inspect the reduced value only on the destination. Which line must still run on both ranks?

### 2

Split `A = [[1, 2], [3, 4]]` by rows and replicate `B = [[5], [6]]`. Use `dist.all_gather` with a list of two `torch.empty_like` receive buffers, then concatenate along dimension 0. Check that each rank gets `[[17], [39]]`. What shape and value would `all_reduce` have produced instead?

### 3

Trace a ring for four ranks, each starting with four chunks. After how many steps does each rank own one finished chunk? For a 64 MiB input, how many bytes per rank would you save by *not* gathering the result?

### 4

Compare 16 all-reduces on separate contiguous tensors with one all-reduce on a preallocated tensor containing the same total number of elements. Warm up both cases, use a barrier before timing, and compare the slowest rank's elapsed time over repeated trials. On CUDA, synchronize the device before starting and before stopping the timer. Does the advantage of batching change as you increase tensor size?

## Summary

Ask two questions before choosing a collective: **Are the local values finished pieces or partial sums? Who needs the result next?** Finished pieces can stay local or be gathered. Partial sums must be reduced, but the result need not be replicated. That distinction explains both why a split GEMM may need an all-reduce and when reduce-scatter alone is enough.

## Next Lesson

[Lesson 05 — Norms, Special Matrices, and Decompositions](./Lesson05-Norms-Special-Matrices-and-Decompositions.md) returns to Chapter 2. Keep the distinction between local and global reductions in mind: if a vector is split across GPUs, how would you compute its L2 norm without gathering the vector?
