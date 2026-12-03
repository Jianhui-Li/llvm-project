# [RFC] A `shmem` dialect for symmetric-memory communication

## Summary

This RFC proposes a `shmem` dialect that models the OpenSHMEM programming model in MLIR:
- PEs and teams,
- a symmetric heap,
- one-sided put/get,
- signals,
- completion and barriers.

The ops can be used in host code and inside GPU kernels. Inside kernels they express
GPU-initiated communication, the model behind NVSHMEM, rocSHMEM and Intel SHMEM.

The dialect is target-neutral. It mirrors the OpenSHMEM standard on memrefs, the same way the
`mpi` dialect mirrors MPI. For the GPU-specific parts it follows the OpenSHMEM GPU auxiliary
specification proposed at CUG '26. It can be lowered either to calls into an OpenSHMEM-family
library, or, when the peer GPU's memory is mapped into this GPU's address space over a
load/store fabric (e.g. UALink), to ordinary load and store instructions that the compiler
generates itself.

## Motivation

Multi-GPU LLM inference (tensor and expert parallelism) communicates between GPUs in every
layer. Today that communication is a host-launched collective (NCCL, RCCL, oneCCL,
MPI) between kernels. To the compiler it's an opaque call at a kernel boundary, so the
compiler can't:
- fuse it with the producer or consumer,
- overlap it with compute at tile granularity,
- or specialize it to the topology.

The SHMEM model avoids that. Every PE allocates the same buffers on a symmetric heap; kernels
write to and read from peer memory with one-sided operations and synchronize with signals.
Communication becomes memory traffic inside the compute kernel, so the compiler can schedule it
with the computation.

The model is already used for this, but not at a level MLIR can work with:
- **Libraries.** NVSHMEM, rocSHMEM and Intel SHMEM all follow OpenSHMEM semantics under vendor
  prefixes and add GPU extensions. The main extensions are calls from inside kernels and
  work-group/subgroup cooperative variants:
  - NVSHMEM: `_block` / `_warp`;
  - rocSHMEM: `_wg` / `_wave`;
  - Intel SHMEM: `_work_group` instantiated for `sycl::group` and `sycl::sub_group`.

  rocSHMEM ships per-architecture device bitcode with `extern "C"` entry points intended for
  JIT/bitcode consumers. It also has a tile put/get API that takes N-d strides.
- **Triton.**
  - Iris (AMD; arXiv 2511.12500) provides SHMEM-style device APIs as a Python library on top
    of `tl.load`/`tl.store`, so the compiler sees plain memory operations.
  - Triton-distributed (ByteDance Seed; TileLink, MLSys 2025) has an out-of-tree `distributed`
    dialect (`symm_at`, `notify`, `wait`/`consume_token`) that calls into the vendor SHMEM
    libraries.
  - A Triton Developer Conference 2026 poster on rack-scale symmetric communication (AMD
    Helios) discusses making this a language construct.
- **Standardization.** "Toward a Unified GPU-Aware OpenSHMEM Specification" (CUG '26; authors
  from HPE, AMD, Intel, ORNL, LANL, Georgia Tech, OSU and others) proposes a vendor-neutral
  OpenSHMEM auxiliary specification for GPUs on top of OpenSHMEM 1.6. It covers:
  - a GPU symmetric heap alongside the default heap (`shmemg_malloc`);
  - device teams (`SHMEM_DEVICE_TEAM_WORLD`, `SHMEM_DEVICE_TEAM_SHARED`) and a default device
    context (`SHMEM_DEVICE_CTX_DEFAULT`);
  - thread-collaborative participation scopes for device calls;
  - capability discovery.

  This dialect follows that proposal. Below it is cited as "the CUG '26 proposal".
- **CPU.** OpenSHMEM itself runs on CPUs (Sandia OpenSHMEM, OSHMPI, Open MPI OSHMEM). It has
  also come up as a possible runtime for Fortran coarrays (Flang coarray RFC, 2023).

This dialect complements what upstream MLIR already provides for distributed execution:
- The `mpi` dialect covers two-sided, host-side communication. Its RFC left one-sided
  communication for later.
- `shard` describes how tensors are partitioned, and its collectives lower to `mpi`.

`shmem` adds the one-sided, device-initiated layer. That gives `shard` and other frontends a
target for communication that runs inside GPU kernels.

OpenSHMEM is a published standard, so this would sit with the other standards-based dialects
(`mpi`, `omp`, `acc`, `spirv`).

## Proposal

### Types and attributes

**`#shmem.symmetric<host | gpu>`**: memory-space attribute for memrefs on a symmetric heap. The
parameter names the heap (its *memory domain*).
- `host`: the default symmetric heap of OpenSHMEM 1.6 (`shmem_malloc`), in host memory.
- `gpu`: the GPU symmetric heap of the CUG '26 proposal (`shmemg_malloc`), in the memory of the GPU
  associated with the PE.
- A symmetric memref names the corresponding object on every PE. Remote ops take the **local**
  symmetric memref plus a target PE, as in OpenSHMEM.
- **Ordering and completion are tracked per domain.** The ordering that `shmem.signal` implies
  applies only to earlier operations in the **same** domain. Ordering across the two domains
  requires `shmem.quiet`.
- On GPU targets, `<gpu>` lowers to the global address space.

**`!shmem.team<host | device [, device_shared]>`**: team handle. The optional `device_shared`
parameter states that every member's GPU heap is directly load/store-reachable from every other
member. `team_device_shared` has it, and so does every team split from a `device_shared` team.
Four teams are predefined:

| Team | Domain | Defined by | Members |
|---|---|---|---|
| `shmem.team_world` | host | OpenSHMEM 1.6 | all PEs |
| `shmem.team_shared` | host | OpenSHMEM 1.6 | PEs that share host memory (a node) |
| `shmem.team_device_world` | device | CUG '26 proposal | all PEs. Its own atomicity domain, separate from `team_world` |
| `shmem.team_device_shared` | device | CUG '26 proposal | PEs whose GPU heaps are directly load/store-reachable from each other (e.g. GPUs on a UALink load/store fabric). Determined by GPU topology; may differ from `team_shared`. Its own atomicity domain, separate from `team_device_world`. Type `!shmem.team<device, device_shared>` |

- `shmem.team_split_strided` on a device team yields a device team, and keeps `device_shared`.
- **Team-relative addressing.** Remote ops (`put`, `get`, `store`, `load`, `signal`,
  `atomic_rmw`, `atomic_compare_swap`) take an optional `in %team` operand.
  - Without it, `%pe` is a PE number in the world team: `team_device_world` in device code.
  - With it, `%pe` is a rank inside `%team`, and lowering translates it to a world PE number
    (`shmem_team_translate_pe`).
  - If `%team` is `device_shared`, the op is known to target a directly reachable peer.
  - In device code, team operands must be device teams.
- **Atomicity domains.** As in OpenSHMEM, each predefined team roots an atomicity domain, and a
  split team belongs to its parent's. So the four predefined teams give four separate domains.
  Concurrent atomic or signal updates to the same location through teams in different domains
  are undefined behavior, as in the CUG '26 proposal. Compiler transforms must not assume that
  operations in different domains are atomic or ordered with respect to each other.

**Contexts.** Host ops use the OpenSHMEM default context. Device ops use the default device
context (`SHMEM_DEVICE_CTX_DEFAULT` in the CUG '26 proposal). Explicit contexts are not part of
this RFC.

**Common attributes**
- `group = workgroup | subgroup | thread` (default `thread`), on `put`, `get`, `signal`,
  `wait_until`, `quiet` and `barrier`. With `workgroup` or `subgroup`, the op is performed
  **once on behalf of the group**:
  - Operands must be uniform across the group.
  - All work-items in the group must reach the op.
  - A group `signal` is ordered after the earlier puts/stores of **every** work-item in the
    group, which implies a group barrier.

  Values other than `thread` are valid only inside GPU kernels. `store` and `load` don't take
  `group` (see "`store` / `load` semantics" below). Mapping to the library variants:

  | `group` | CUG '26 proposal (scope) | NVSHMEM | rocSHMEM | Intel SHMEM |
  |---|---|---|---|---|
  | `thread` | thread | no suffix | no suffix | no suffix |
  | `subgroup` | wave / warp / subgroup | `_warp` | `_wave` | `_work_group` with `sycl::sub_group` |
  | `workgroup` | workgroup / block | `_block` | `_wg` | `_work_group` with `sycl::group` |
- `nbi`: non-blocking. Completion comes through `shmem.quiet` or a signal.
- `device_shared` (unit attribute): assertion that the target PE is a member of
  `team_device_shared`, i.e. its GPU heap is directly load/store-reachable. Lowering can then
  skip the runtime reachability check (see Lowering).
  - It's implied when the op uses `in %team` with a `device_shared` team. The team form is
    preferred: the property is declared once, and the compiler can check it.
  - Asserting `device_shared` for a peer that isn't reachable is undefined behavior.

**Operand rule in device code.** Following the CUG '26 proposal, every symmetric or synchronization
operand of a device op must be in the GPU heap (`#shmem.symmetric<gpu>`). That includes the
**source** of `put`, the destination, and signal words. Data from registers is passed as the
vector operand of `shmem.store`, the vector analogue of `shmem_p`'s immediate value. In host
code, the symmetric operand may be in either heap: the "GPU-aware" host operations of the
CUG '26 proposal.

### Ops

| Op | Where | Semantics | OpenSHMEM counterpart |
|---|---|---|---|
| `%cap = shmem.init {gpu_aware, gpu_centric}`, `shmem.finalize` | host | initialize. Two optional unit attributes request GPU support: `gpu_aware` lets host-issued ops use GPU-heap buffers, and `gpu_centric` lets ops be called from GPU kernels (all device-side ops require it). Either one creates the GPU heap. `%cap` returns the support actually provided. With neither, this is CPU-only OpenSHMEM | `shmem_init` + capability query (`shmem_query_capabilities`, CUG '26 proposal), `shmem_finalize` |
| `shmem.alloc`, `shmem.free` | host | collective allocation. The heap is given by the result type `#shmem.symmetric<host \| gpu>` | `shmem_malloc` / `shmemg_malloc` (CUG '26 proposal), `shmem_free` |
| `shmem.team_split_strided` | host | create a team; its domain is the parent's | `shmem_team_split_strided` |
| `%me = shmem.my_pe [%team] : i32`, `%n = shmem.n_pes [%team] : i32` | host, device | `my_pe` returns the calling PE's number and `n_pes` the number of PEs. Without a team they use the world team (`team_world` on the host, `team_device_world` in device code; same numbering). With a team, `my_pe` returns the caller's rank in `%team` (−1 if not a member) and `n_pes` the team size. All threads of a kernel see the same values | `shmem_my_pe`, `shmem_n_pes`, `shmem_team_my_pe`, `shmem_team_n_pes` |
| `shmem.put %dst, %src, %pe` | host, device | copy memref `%src` into `%pe`'s copy of symmetric `%dst`. Either side may be a strided view (e.g. a `memref.subview` tile). In device code `%src` must also be `<gpu>` | `shmem_putmem`, `shmem_iput`, `shmem_ibput` (1.6) by layout |
| `shmem.get %dst, %src, %pe` | host, device | copy `%pe`'s copy of symmetric `%src` into `%dst`. In device code `%dst` must also be `<gpu>` | `shmem_getmem`, `shmem_iget`, `shmem_ibget` (1.6) |
| `shmem.store %v, %dst[%i...], %pe` | device | remote counterpart of `vector.store`: write `%v` into `%pe`'s copy of `%dst` at the indices | `shmem_p`, generalized to vectors |
| `shmem.load %src[%i...], %pe -> vector` | device | remote counterpart of `vector.load`: read a vector from `%pe`'s copy of `%src` | `shmem_g`, generalized to vectors |
| `%old = shmem.atomic_rmw <kind> %dst[%i], %val, %pe`, kind = `add, and, or, xor, set` (`set` with a result = swap) | host, device | atomic update of one element of `%pe`'s copy of `%dst`. With a result it's a fetching AMO and returns the previous value; without one, a non-fetching AMO. Thread granularity only (no `group`). Atomicity is relative to the team's atomicity domain; **no ordering is implied** (use `signal`/`quiet`) | `shmem_<T>_atomic_{add,and,or,xor,set}`, `shmem_<T>_atomic_fetch_*`, `shmem_<T>_atomic_swap` |
| `%old = shmem.atomic_compare_swap %dst[%i], %cond, %val, %pe` | host, device | if `%pe`'s element equals `%cond`, replace it with `%val`. Returns the previous value | `shmem_<T>_atomic_compare_swap` |
| `shmem.signal %sig[%i], %val, %pe {sig_op = set\|add}` | host, device | update a 64-bit signal on `%pe`. **Ordered after the caller's earlier puts/stores to `%pe` in the same memory domain** | `shmem_fence` + `shmem_signal_add`/`set` (1.6) |
| `shmem.wait_until %sig[%i], cmp, %val` | host, device | wait until the local signal satisfies `cmp`; acquire | `shmem_signal_wait_until` |
| `shmem.quiet` | host, device | complete all outstanding puts/stores/atomics/signals issued by the **calling thread** (or by the group, with `group`). On return they are complete and visible in both memory domains | `shmem_quiet` |
| `shmem.barrier %team` | host, device | barrier with completion | `shmem_barrier_all`, `shmem_team_sync` |

There are two forms of data movement, and each maps naturally to one lowering path:
- **`put`/`get` (memory to memory)** maps straight onto the library calls. The NIC or the
  library copies directly from the source buffer.
- **`store`/`load` (registers to remote)** maps onto direct loads/stores where a direct path
  exists. A GPU kernel then writes a computed tile to a peer without staging it in memory first.

Each form can still be lowered on the other path. On the library path, `store` stages through a
symmetric scratch buffer in the GPU heap and then calls a library put. On the direct path, `put`
becomes a load/store copy loop.

**Composed rather than separate ops.** OpenSHMEM's `put_signal` and `fence` are not separate
ops here. `shmem.signal` already includes the fence, ordering the caller's earlier puts/stores
to that PE. So `put_signal` is `shmem.put` (or `store`) followed by `shmem.signal` to the same
PE, and the library lowering emits a single `put_signal` call for that pair when no other put
to the PE is outstanding. NVSHMEM's `signal_op` has no built-in fence, so users there write
`fence(); signal_op(...)`. Here that pattern is a single op.

**`store` / `load` semantics.** `shmem.store` and `shmem.load` have the semantics of
`vector.store` and `vector.load`, plus a target PE. A vector value means what it means in the
surrounding code: a thread's vector in SIMT code, or a subgroup or workgroup tile in frameworks
that distribute vectors. A framework distributes `shmem.store` the same way it distributes
`vector.store`. When a vector is distributed across a subgroup or workgroup, `%pe` must be
uniform across the work-items that hold it. At thread level it may differ per thread.

**Memory effects.** All `shmem` ops that access memory declare effects on a dedicated
symmetric-heap resource:
- `put`/`store` read their local source and write the resource;
- `get`/`load` read the resource;
- `atomic_rmw`/`atomic_compare_swap` read and write it;
- `signal`, `wait_until`, `quiet` and `barrier` act as barriers on it.

No `shmem` op is `Pure` or speculatable, so generic passes such as LICM or CSE cannot move or
merge them. Puts/stores to the same PE are unordered until a `signal`, `quiet` or `barrier`.
These rules are what make the SHMEM-level optimizations in the Plan legal.

### Where the semantics come from

The core is OpenSHMEM 1.6. The GPU layer follows the CUG '26 proposal, which itself normalizes
the three vendor libraries:

| Concept | OpenSHMEM 1.6 | CUG '26 proposal | NVSHMEM | rocSHMEM | Intel SHMEM |
|---|---|---|---|---|---|
| PEs, teams, symmetric heap, put/get, `p`/`g`, signal wait, quiet, barrier | **yes** | yes | yes | yes | yes |
| GPU heap as a separate memory domain | no | **yes** (`shmemg_malloc`) | single GPU heap | single GPU heap | single GPU heap |
| Device teams, default device context | no | **yes** | — | — | — |
| Calls from device code | no | **yes** (optional tier) | yes | yes | yes |
| `group` (thread-collaborative scope) | no | **yes** (optional; uniform participation) | `_block`, `_warp` | `_wg`, `_wave` | `_work_group` (group / sub_group) |
| Remote atomics (fetch, non-fetch, compare-swap) | **yes** | **yes** (atomics on GPU targets in the baseline) | yes | yes (`rocshmem_<T>_atomic_compare_swap`, …) | yes (`ishmem_<T>_atomic_fetch_add`, `_compare_swap`, …) |
| Standalone signal update | **yes** (`shmem_signal_add/set`) | not addressed | `nvshmemx_signal_op` | `rocshmem_signal_add/set` | `ishmem_uint64_atomic_{add,set}` |
| Strided put/get beyond element stride | **yes** (`shmem_ibput/ibget`, 2-D) | not addressed | N-d tile API (`nvshmemx::tile_put/get`) | N-d tile API (`rocshmem_ctx_tile_put/get`) | `ishmemx_ibput` (2-D) |
| Vector `store`/`load` | no (scalar `p`/`g`) | no | no (scalar) | no (scalar) | no (scalar) |

Beyond both the standard and the CUG '26 proposal:
- **Vector `store`/`load`.** It follows Triton-level frameworks, where a kernel writes a
  register block to a peer: Iris `store`, and Triton-distributed `tl.store` on a `symm_at`
  pointer. It is what lets a GPU kernel write a computed tile to a peer without staging it.
- **N-d strided put/get.** Here it is a property of the memref layout. It lowers to the
  vendors' N-d tile calls where available, `ibput`/`ibget` for 2-D, or per-row calls.

### Example 1: basics (host code)

A CPU-only OpenSHMEM program maps one-to-one onto the dialect. The host side of a GPU program
looks the same, except that it requests GPU support and allocates on the GPU heap.

```mlir
// CPU-only program: the default (host) heap.
shmem.init
%buf = shmem.alloc(%k) : memref<?xf32, #shmem.symmetric<host>>
%me  = shmem.my_pe : i32
// ... %next = (%me + 1) mod n_pes ...
shmem.put %buf, %local, %next {nbi} : memref<?xf32, #shmem.symmetric<host>>, memref<?xf32>
shmem.quiet
%w = shmem.team_world : !shmem.team<host>
shmem.barrier %w : !shmem.team<host>
shmem.free %buf
shmem.finalize

// Host side of a GPU program: request GPU-centric support, allocate on the GPU heap, launch
// the kernel of Example 2, and synchronize.
%cap  = shmem.init {gpu_centric} : i32
// ... check %cap; fall back if GPU-centric communication is not provided ...
%recv = shmem.alloc(%m, %n) : memref<?x?xf32, #shmem.symmetric<gpu>>
%flag = shmem.alloc(%t)     : memref<?xi64, #shmem.symmetric<gpu>>
gpu.launch_func @kernels::@down_proj_tp2 ... args(%y, %recv, %flag, ...)
gpu.wait                                          // kernel done; its device ops have completed
%w    = shmem.team_world : !shmem.team<host>
shmem.barrier %w : !shmem.team<host>              // host-side barrier before freeing
shmem.free %flag
shmem.free %recv
shmem.finalize
```

### Example 2: tensor-parallel all-reduce inside a GEMM kernel (GPU)

Two-way tensor parallelism with K split across two GPUs. Each GPU computes a partial `Y` tile
and needs the sum. The kernel writes its partial tile into the peer's buffer, signals, waits
for the peer's tile and adds.

This example and Example 3 are written in a workgroup-level vector model, where `%acc` is the
workgroup's tile. In plain SIMT code the same ops are per-thread, with
`group = thread`.

```mlir
gpu.func @down_proj_tp2(%y:    memref<?x?xf32>,
                        %recv: memref<?x?xf32, #shmem.symmetric<gpu>>,
                        %flag: memref<?xi64, #shmem.symmetric<gpu>>, ...) kernel {
  %me   = shmem.my_pe : i32
  %peer = arith.xori %me, %c1_i32 : i32

  // ... K loop producing %acc : vector<8x16xf32> for tile (%i, %j), tile id %t ...

  shmem.store %acc, %recv[%i, %j], %peer {device_shared}
      : vector<8x16xf32>, memref<?x?xf32, #shmem.symmetric<gpu>>
  shmem.signal %flag[%t], %c1_i64, %peer {sig_op = add, group = workgroup, device_shared}
      : memref<?xi64, #shmem.symmetric<gpu>>

  shmem.wait_until %flag[%t], ge, %c1_i64 {group = workgroup} : memref<?xi64, #shmem.symmetric<gpu>>
  %rv  = vector.load %recv[%i, %j] : memref<?x?xf32, #shmem.symmetric<gpu>>, vector<8x16xf32>
  %sum = arith.addf %acc, %rv : vector<8x16xf32>
  vector.store %sum, %y[%i, %j] : memref<?x?xf32>, vector<8x16xf32>
  gpu.return
}
```

The all-reduce is in the GEMM kernel, per tile, and needs no separate collective launch.

### Example 3: all-reduce of a tile across 4 PEs (GPU)

Each PE holds a partial tile `%acc` and needs the sum over all 4 PEs. This example uses
**recursive doubling**: two rounds, each an exchange with a partner followed by an add.
- Round 0: partner is `me ^ 1`.
- Round 1: partner is `me ^ 2`, and the PEs exchange the round-0 sums.

With PE numbering `pe = node * 2 + local` on a 2-node × 2-GPU system, round 0 stays inside the
node and round 1 crosses nodes.

```mlir
gpu.func @allreduce_4pe(%y:    memref<?x?xf32>,
                        %recv: memref<2x?x?xf32, #shmem.symmetric<gpu>>,   // [round, M, N]
                        %flag: memref<2x?xi64, #shmem.symmetric<gpu>>,     // [round, tile]
                        ...) kernel {
  %me = shmem.my_pe : i32

  // ... %acc : vector<8x16xf32> is this PE's partial for tile (%i, %j), tile id %t ...

  // Round 0: exchange with me ^ 1 (directly reachable partner).
  %p0 = arith.xori %me, %c1_i32 : i32
  shmem.store %acc, %recv[%c0, %i, %j], %p0 {device_shared}
      : vector<8x16xf32>, memref<2x?x?xf32, #shmem.symmetric<gpu>>
  shmem.signal %flag[%c0, %t], %c1_i64, %p0 {sig_op = set, group = workgroup, device_shared}
      : memref<2x?xi64, #shmem.symmetric<gpu>>
  shmem.wait_until %flag[%c0, %t], ge, %c1_i64 {group = workgroup}
      : memref<2x?xi64, #shmem.symmetric<gpu>>
  %v0 = vector.load %recv[%c0, %i, %j] : memref<2x?x?xf32, #shmem.symmetric<gpu>>, vector<8x16xf32>
  %s0 = arith.addf %acc, %v0 : vector<8x16xf32>

  // Round 1: exchange the round-0 sum with me ^ 2 (other node).
  %p1 = arith.xori %me, %c2_i32 : i32
  shmem.store %s0, %recv[%c1, %i, %j], %p1
      : vector<8x16xf32>, memref<2x?x?xf32, #shmem.symmetric<gpu>>
  shmem.signal %flag[%c1, %t], %c1_i64, %p1 {sig_op = set, group = workgroup}
      : memref<2x?xi64, #shmem.symmetric<gpu>>
  shmem.wait_until %flag[%c1, %t], ge, %c1_i64 {group = workgroup}
      : memref<2x?xi64, #shmem.symmetric<gpu>>
  %v1 = vector.load %recv[%c1, %i, %j] : memref<2x?x?xf32, #shmem.symmetric<gpu>>, vector<8x16xf32>
  %s1 = arith.addf %s0, %v1 : vector<8x16xf32>

  vector.store %s1, %y[%i, %j] : memref<?x?xf32>, vector<8x16xf32>
  gpu.return
}
```

Notes:
- **Separate buffers per round.** Round 1 writes into `recv[1]`, not `recv[0]`. A fast partner
  can therefore never overwrite data that a slower PE hasn't read yet.
- **Locality.** Round 0 asserts `device_shared`: the partner is in `team_device_shared`. On a
  target with a direct path, it lowers to direct stores with no runtime check; the library path
  ignores it. With a TP team split from `team_device_shared`, the same code can use `in %tp`
  instead and drop the attribute. Round 1 has no assertion, so lowering checks reachability per
  peer: the library path on a 2×2 system, and direct stores if all 4 GPUs are mutually
  reachable.
- **Identical results on every PE.** Each round adds the same two values on both partners, and
  floating-point addition is commutative. So every PE ends with the same `(a0 + a1) + (a2 + a3)`,
  bit for bit. With a one-shot algorithm, where each PE adds the other three partials in its own
  order, results can differ in the last bits across PEs. For tensor parallelism, where every
  replica must stay identical, that matters.
- **Cost (tile size N).**

  | Algorithm | Rounds | Bytes sent per PE | Cross-node bytes per PE (2×2) |
  |---|---|---|---|
  | Recursive doubling (this example) | 2 | 2N | N |
  | One-shot (push to all 3 peers) | 1 | 3N | 2N |
  | Reduce-scatter + all-gather | 4 | 1.5N | N/2 |

  All three use the same ops. One-shot has one fewer round, which can win for tiny tiles when
  all PEs are directly reachable. Reduce-scatter + all-gather wins for large tiles.
- **Flag reuse.** For repeated calls, either reset the flags or wait for an increasing value
  (1, 2, …).

### Example 4: MoE dispatch with remote slot reservation (GPU)

In expert-parallel MoE dispatch, the number of tokens each PE sends to each expert depends on
the data. Without remote atomics, senders first exchange counts to compute disjoint offsets,
which costs an extra round trip. With a fetching atomic, each sender reserves its slots
directly in the receiver's buffer:

```mlir
// %ep: expert-parallel team.  %cnt[e]: per-expert slot counter on the PE owning expert e.
%owner = ... rank in %ep of the PE that owns expert %e ...
%slot  = shmem.atomic_rmw add %cnt[%e_local], %ntok, %owner in %ep
           : memref<?xi64, #shmem.symmetric<gpu>>, i64 -> i64     // fetch-add: first reserved slot
%row   = arith.index_cast %slot : i64 to index
%dst   = memref.subview %tokens[%row, 0] [%ntok_idx, %hidden] [1, 1]
           : memref<?x?xbf16, #shmem.symmetric<gpu>> to memref<?x?xbf16, strided<[?, 1], offset: ?>, #shmem.symmetric<gpu>>
shmem.put %dst, %my_tokens, %owner in %ep {nbi}                    // write into the reserved rows
           : memref<?x?xbf16, strided<[?, 1], offset: ?>, #shmem.symmetric<gpu>>, memref<?x?xbf16, #shmem.symmetric<gpu>>
shmem.signal %arrived[%e_local], %ntok, %owner in %ep {sig_op = add}
           : memref<?xi64, #shmem.symmetric<gpu>>
// The receiver waits until %arrived[e] reaches the expected token count, then runs the expert.
```

Notes:
- **Trade-off.** One remote round trip (the fetch-add) replaces a count-exchange phase, which
  lowers latency for small, latency-bound dispatches. Systems that need fully deterministic token
  order, or that want to avoid remote atomics on a congested fabric, can keep the
  count-exchange algorithm with the same ops minus `atomic_rmw`.
- **Ordering.** The atomic implies no ordering. The `signal` after the `put` is what tells the
  receiver the tokens have arrived.
- **Other uses:** distributed work queues and dynamic load balancing (fetch-add on a shared
  ticket), and locks or barrier flags (`atomic_compare_swap`). Triton-distributed's intra-node
  barrier, for example, is built on a remote compare-and-swap.

### Example 5: team hierarchy, 16 GPUs in four directly reachable domains (GPU)

The system has 16 GPUs in four domains of 4 GPUs each. Within a domain the GPUs are connected by
a load/store fabric (e.g. UALink); between domains, traffic goes over the network. Attention
uses tensor parallelism inside a domain (TP = 4), and the MoE layer uses expert parallelism
across all 16 GPUs (EP = 16).

```mlir
// Host: build the teams once and pass them to the kernel.
%cap = shmem.init {gpu_centric} : i32
%dw  = shmem.team_device_world  : !shmem.team<device>                  // all 16 PEs
%ds  = shmem.team_device_shared : !shmem.team<device, device_shared>   // my domain (4 PEs)
%tp  = shmem.team_split_strided %ds, %c0, %c1, %c4
         : !shmem.team<device, device_shared>                          // TP group; keeps device_shared
gpu.launch_func @kernels::@layer ... args(%tp, %dw, ...)

// Device
gpu.func @layer(%tp: !shmem.team<device, device_shared>,
                %ep: !shmem.team<device>, ...) kernel {
  // Attention output: TP all-reduce inside the domain (recursive doubling, as in Example 3).
  %r  = shmem.my_pe %tp : i32                                          // 0..3
  %q0 = arith.xori %r, %c1_i32 : i32
  shmem.store %acc, %recv[%c0, %i, %j], %q0 in %tp
      : vector<8x16xf32>, memref<2x?x?xf32, #shmem.symmetric<gpu>>
  shmem.signal %flag[%c0, %t], %c1_i64, %q0 in %tp {sig_op = set, group = workgroup}
      : memref<2x?xi64, #shmem.symmetric<gpu>>
  // ... wait, add, then round 1 with %r ^ 2, all `in %tp` ...

  // MoE dispatch across all 16 GPUs (as in Example 4).
  %owner = ... rank in %ep of the PE that owns expert %e ...
  %slot  = shmem.atomic_rmw add %cnt[%e_local], %ntok, %owner in %ep
             : memref<?xi64, #shmem.symmetric<gpu>>, i64 -> i64
  // ... put tokens into the reserved rows, then signal %owner, all `in %ep` ...
  gpu.return
}
```

Notes:
- **`team_device_shared` is relative to the caller.** Each PE sees its own domain, as with
  OpenSHMEM's `SHMEM_TEAM_SHARED`. Here the TP team is the whole domain. If a domain held 8 GPUs,
  the same `team_split_strided` would carve out two TP groups of 4, and both would keep
  `device_shared`.
- **TP traffic needs no runtime check.** `%tp` has type `device_shared`, so every op `in %tp`
  targets a reachable peer. On a target with a direct path it lowers to stores and fences with no
  branch. Team ranks 0..3 are translated to world PE numbers by the lowering.
- **EP traffic is mixed.** Of a PE's 15 peers in `%ep`, 3 are in its domain and 12 are not. The
  `put`/`signal` ops check reachability per peer: direct for the 3, library for the 12.
- **The atomic always uses the library.** `%ep` is not `device_shared`, so by the atomicity rule
  every PE updates `%cnt` through the library. All 16 PEs then use one atomic mechanism on the
  same counter, even though 3 of them could reach it directly.

### Example 6: GPU-aware transfer, moving the KV cache from prefill to decode (host)

In disaggregated LLM serving, prefill and decode run on different GPUs. After prefill, a
request's KV cache moves to the decode GPU. This is a bulk transfer between kernels, so there's
nothing to fuse. The host issues it on GPU memory (`gpu_aware`), and the library moves the data
GPU to GPU (e.g. by RDMA) without staging through host memory.

```mlir
// Both prefill and decode PEs: the KV cache and a completion flag live in the GPU heap.
%cap  = shmem.init {gpu_aware} : i32
%kv   = shmem.alloc(%slots, %layers, %blk) : memref<?x?x?xbf16, #shmem.symmetric<gpu>>
%done = shmem.alloc(%slots) : memref<?xi64, #shmem.symmetric<gpu>>

// Prefill PE, request in KV slot %s (the scheduler gives it the same slot on the decode PE).
gpu.launch_func @kernels::@prefill ... args(%kv, %s, ...)
gpu.wait                                                              // prefill kernel done
%blk_s = memref.subview %kv[%s, 0, 0] [1, %layers, %blk] [1, 1, 1] : ... to ...
shmem.put %blk_s, %blk_s, %decode_pe {nbi} : ...                      // host-issued, GPU → GPU
shmem.signal %done[%s], %req_id, %decode_pe {sig_op = set}
    : memref<?xi64, #shmem.symmetric<gpu>>                            // ordered after the put
// ... launch the next request's prefill while the transfer is in flight ...
shmem.quiet                                                           // before reusing slot %s

// Decode PE: wait on the host for the KV block, then start decoding.
shmem.wait_until %done[%s], eq, %req_id : memref<?xi64, #shmem.symmetric<gpu>>
gpu.launch_func @kernels::@decode ... args(%kv, %s, ...)
```

Notes:
- **Why `gpu_aware`.** Every call is made by the host, between kernels, so the program never
  needs `gpu_centric`. That's the baseline tier of the CUG '26 proposal.
- **Overlap at the request level.** `nbi` lets the prefill host launch the next request while the
  KV block is in flight. `quiet` is needed only before slot `%s` is reused.
- **Ordering.** The `put` and the `signal` both target the decode PE's GPU heap, the same memory
  domain, so `shmem.signal` guarantees the block has arrived before `%done[%s]` changes.

## Lowering

### Library path: `ShmemToLLVM`

Ops become `llvm.call` to library symbols. The implementation is selected by a DLTI attribute
on the module, the same mechanism `MPIToLLVM` uses to choose between the MPICH and Open MPI ABIs.

| Implementation | Where | Symbols |
|---|---|---|
| OpenSHMEM (e.g. Sandia OpenSHMEM, OSHMPI) | host | `shmem_*` |
| NVSHMEM | host, device | `nvshmem_*`, `nvshmemx_*_block/_warp` |
| rocSHMEM | host, device | `rocshmem_*`, `_wg/_wave` (from its `extern "C"` bitcode) |
| Intel SHMEM | host, device | `ishmem_*`, `ishmemx_*_work_group` |
| Implementation of the CUG '26 proposal (once available) | host, device | its standardized names |

A strided `put`/`get` picks the contiguous, element-strided (`iput`) or block-strided (`ibput`)
call from the memref layout, falling back to per-row calls.

MLIR doesn't link any of these. The device library is supplied at link time, e.g. through
`#xevm.target<linkFiles = [...]>` or `#rocdl.target`.

### Direct path for directly reachable peers (optional)

A target with a load/store fabric between GPUs can lower ops for peers in `team_device_shared`
directly, without calling the library. The peer's GPU heap is mapped into this GPU's address
space (a `shmem_ptr`-style query returns non-null), and the compiler emits the accesses itself:
- peer address = local address + the peer's heap offset;
- `shmem.store` / `shmem.load` → ordinary vector stores/loads to the peer address;
- `shmem.signal` → system-scope fence, then a release atomic on the signal word;
- `shmem.wait_until` → polling loop of acquire loads;
- `shmem.atomic_rmw` / `atomic_compare_swap` → system-scope atomics on the peer address (see the
  atomicity rule below);
- `shmem.quiet` → system-scope fence. This assumes the dialect's fence/quiet semantics cover
  direct stores to peer memory; see open question 7.

Why have this path when the libraries already use load/store internally for reachable peers:
1. **No call boundary.** Remote stores can be scheduled together with compute and written
   straight from registers.
2. **Cheaper synchronization.** In some implementations, device-side fence/quiet involve a
   host-proxy round trip even when every peer is directly reachable. On the direct path they
   are fence instructions.

**Atomicity rule for the direct path.** A load/store fabric's atomics are not necessarily atomic
with respect to NIC or proxy atomics on the same location. So a remote atomic lowers to a direct
fabric atomic only when the op uses `in %team` with a `device_shared` team. Such teams belong to
the atomicity domain rooted at `team_device_shared`, so every PE that may atomically update the
location in that domain reaches it directly. Otherwise the atomic uses the library path for every
PE. A per-op `device_shared` attribute alone isn't enough for atomics,
because PEs outside the reachable set may update the same location.

`%pe` is a runtime value, so the lowering emits a branch on whether the peer is in
`team_device_shared`, using the same per-PE table the libraries keep (equivalently, the pointer
query returning non-null). `device_shared`, explicit or implied by a `device_shared` team,
removes the branch and the library path.

### Distribution (GPU)

- `shmem.store`/`load` distribute like `vector.store`/`load` (see "`store` / `load` semantics").
- An op with `group = workgroup` is performed once on behalf of the workgroup: every subgroup
  reaches it with the same operands.
  - An optional rewrite splits a workgroup `put`/`get` into per-subgroup ops on each
    subgroup's slice, so each slice's transfer overlaps with that subgroup's compute.
  - A `group = subgroup` op is already in its final form at subgroup level. Subgroup-to-lane
    distribution leaves it as a single call that every lane executes with the same (uniform)
    operands; it is not split into per-lane ops.

## Relation to existing dialects

| Dialect | Relation |
|---|---|
| `mpi` | Sibling. Two-sided and host-side. `shmem` covers one-sided and device-initiated communication |
| `shard` | Future client. Collectives could lower to `shmem` (decomposed and fused) as well as to `mpi` |
| `gpu` | `shmem` ops may appear inside `gpu.func` |
| `nvvm`, `rocdl`, `xegpu` | Possible targets of a direct-path lowering |

## Alternatives considered

| Alternative | Why not |
|---|---|
| SHMEM ops in a vendor dialect (e.g. XeGPU) | The model isn't vendor- or GPU-specific. Three GPU libraries and several CPU implementations share it |
| Extend `mpi` with MPI RMA (windows, epochs) | A different model. GPU-initiated communication libraries are SHMEM-based, and MPI RMA has no standard device-side API |
| Only `func.call` / `llvm.call` to the libraries | No direct path, no verification, and the compiler can't see the communication |
| Keep it at the Triton level (Iris, Triton-distributed) | Not reusable by other MLIR frontends, and not tied to the MLIR `gpu`/`shard` stack |
| Ops for `put_signal`, `fence`, tile put/get | They compose from the proposed ops; the fused library calls are recovered in lowering |

## Plan

1. Dialect (types, ops, verifiers) and `ShmemToLLVM` for host-side OpenSHMEM, with lowering lit
   tests.
2. Library lowering for Intel SHMEM, host side (`gpu_aware`) and device side (`gpu_centric`).
   Contributions for NVSHMEM and rocSHMEM are welcome.
3. Later work:
   - **direct-path lowerings** for targets with a load/store fabric between GPUs (e.g. to
     `nvvm`, `rocdl`, `xegpu`);
   - **SHMEM-level optimization passes.** Legality comes from the dialect semantics alone (see
     "Memory effects"), so these passes are target-neutral:
     - merge adjacent puts to the same PE;
     - remove redundant fences (e.g. a second `signal` to the same PE with no put in between);
     - fuse put + `signal`;
     - sink `quiet` to just before the source buffer is reused;
     - hoist puts toward their producer, but never above `wait_until`/`barrier`.

     Profitability is target-specific, so each target provides a cost model through an
     interface: cost of fence/quiet (e.g. a host-proxy round trip), merge thresholds,
     cooperative group sizes;
   - **team collectives** (OpenSHMEM broadcast, collect, alltoall, `*_reduce` on teams). They're
     deferred from this RFC: the fused use cases above decompose into point-to-point ops. They
     are the natural place to select library or hardware collectives (e.g. NVLink multicast);
   - nonblocking fetching atomics (`shmem_atomic_fetch_*_nbi`), and group-scoped (block)
     atomics;
   - explicit device contexts;
   - `shard` → `shmem` lowering.

Execution tests need an OpenSHMEM implementation, or multiple GPUs. Upstream carries lowering
tests; execution tests can be optional, behind a CMake flag like other runtime dependencies.

## Open questions

1. `#shmem.symmetric<host|gpu>` occupies the memref memory space, which GPU targets also use
   (`#gpu.address_space<global>`). Lowering converts `<gpu>` to global. Is that acceptable, or
   should symmetry be carried by a separate attribute?
2. Should `shmem.wait_until` return a token, as in Triton-distributed's `wait`/`consume_token`,
   so that loads after the wait depend on it explicitly?
3. Is folding the fence into `shmem.signal` the right default, given that NVSHMEM's
   `signal_op` doesn't include one?
4. How does the direct path get the heap-base table and `team_device_shared` membership: a
   kernel argument added by a pass, or a module global filled in by the runtime?
5. Reachability is declared per op (`device_shared`) or per team (`in %team` with a
   `device_shared` team). Should it also be derived from `shard` grid topology annotations when
   lowering `shard` → `shmem`, and what would that annotation look like?
6. Intel SHMEM currently ships SYCL C++ device functions (mangled, templated) and keeps its
   device state in a SYCL `device_global`. Until it provides `extern "C"` entry points and
   plain bitcode, a small SYCL shim is needed, and device-state initialization for non-SYCL
   modules has to be solved.
7. Do `signal`/`quiet` order and complete **direct stores** to peer memory (made through a
   `shmem_ptr`-style pointer) as well as library-issued puts? The direct path assumes yes. This
   needs to agree with how the OpenSHMEM GPU specification settles it.
8. The OpenSHMEM GPU auxiliary specification is still being developed. The dialect should
   track it as it evolves (names, tiers, device collectives).
9. Cross-mechanism atomicity: can an implementation guarantee that load/store-fabric atomics
   and NIC/proxy atomics on the same location are mutually atomic? If so, the direct-path
   atomicity rule could be relaxed. This probably needs a capability query.
