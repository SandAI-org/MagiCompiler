# MagiCompiler: Serving 14B–114B Video Diffusion Models in Native PyTorch

Modern open-weight video Diffusion Transformers (DiTs) have outgrown conventional serving stacks. Checkpoints now span **Wan2.2-T2V-A14B** (14.3B, 26.7 GB BF16), **MiniMax-H3** (33.1B, 61.7 GB BF16), and **MAGI-2 Preview** (114B fine-grained MoE with 3,072 experts per layer, 212.4 GB BF16). Serving these models presents a "double whammy": model weights and activations exceed the 32 GB VRAM of consumer GPUs, while replicating pinned weights per worker quickly exhausts node host DRAM.

Unlike single-token autoregressive decoding, each video DiT denoising step processes tens of thousands of spatiotemporal tokens in a single forward pass, offering substantial compute headroom to overlap weight transfers. Yet existing runtime offloaders fail to capture that headroom: Python `nn.Module` hooks break whole-graph compilation, blind asynchronous prefetches collide with distributed collectives on shared PCIe links, and sharp intra-layer swings from compute-heavy attention to memory-heavy Adaptive Layer Normalization (AdaLN) or sparse MoE blocks defeat coarse layerwise heuristics.

**MagiCompiler** is an open-source, compile-first serving compiler built in pure Python on unmodified PyTorch and TorchInductor. By treating weight placement, collective-aware transfer scheduling, and shared host memory as a single compiler pass, MagiCompiler serves 14B–114B video DiTs seamlessly across both consumer PCIe workstations and enterprise NVLink clusters.

---

## Core Capabilities

MagiCompiler replaces ad-hoc runtime offloading wrappers with a unified compiler layer built around five core capabilities:

1. **Drop-In Native PyTorch Compilation**: Wraps unmodified PyTorch models through `@magi_compile` with no rewrites to `forward()` logic. Removing runtime module hooks preserves end-to-end TorchInductor fusion across normalization, RoPE, and elementwise chains without hand-written custom compute kernels.
2. **Unified Parallelism and Offloading Under One Budget**: Supports Context Parallelism (CP), Expert Parallelism (EP), Tensor Parallelism (TP), FSDP, and unified `FSDP + H2D` sharded offloading from a single model definition, governed by one per-GPU weight budget $B$.
3. **Automatic Hardware-Aware Link Execution**: Automatically detects PCIe and NVLink topologies and adapts execution to both compute-bound dense DiTs and transfer-bound MoE workloads, scaling from consumer PCIe workstations to enterprise NVLink clusters with no manual configuration.
4. **Shared Multi-GPU Host Memory**: Eliminates per-worker checkpoint duplication by storing offloaded weights in shared, NUMA-local host memory pools.
5. **Zero-Recompile Dynamic Video Shapes and Persistent Caching**: Compiles a single dynamic graph reusable across clip durations and resolutions (such as 5s to 10s or 540p to 1080p) without recompilation stalls, and persists compiled artifacts for fast process restarts.

---

## Architecture & Implementation

Under the hood, MagiCompiler flips the serving lifecycle: it compiles, profiles, and schedules first using symbolic placeholders, then materializes each weight once directly into its target memory tier.

### Zero-Storage Lowering and Silicon Profiling

To plan transfers accurately without first allocating multi-hundred-gigabyte checkpoints in host or GPU memory, MagiCompiler performs symbolic compilation paired with targeted kernel timing.

- **Symbolic (**`FakeTensor`**) Placeholders**: Parameters bind to zero-storage CUDA stand-ins that preserve shape, dtype, stride, and parameter identity. Dynamo, AOTAutograd, and TorchInductor trace and fuse the full model graph strictly from metadata.
- **Isolated Kernel Timing**: Fused Triton kernels and external calls (cuBLAS GEMMs, FlashAttention, and MoE operators) are benchmarked on transient GPU buffers synthesized from metadata and released immediately afterward.
- **Structural Deduplication**: Operator timings are cached by `(operator, input shapes, dtypes)`, so deep homogeneous DiTs profile each distinct layer template only once.
- **Lockstep Collective Profiling**: Worker ranks exchange collective signatures over a dedicated CPU Gloo control group and benchmark shared NCCL collectives in lockstep, avoiding cross-rank timing drift or deadlocks.

### Unified `FSDP + H2D` Lowering and Physical-Link Modeling

Instead of stacking separate runtime wrappers for FSDP weight sharding and CPU offloading, MagiCompiler lowers both transfer types into one graph-level schedule mapped onto the machine's physical interconnects.

- **First-Class Graph Transfer Primitives**: During FX lowering, both FSDP `all_gather` and host `h2d_load` become unified transfer nodes synchronized through standard `wait_tensor` dependencies. One profiler, one device budget $B$, and one scheduler plan both transfers jointly.
- **Topology-Driven Link Regimes**: Combining NVML interconnect detection with profiled compute-to-transfer slack, the compiler selects one of three execution modes:
  - *Serialized FIFO Link (Pure PCIe, compute-bound)*: Routes H2D transfers and NCCL collectives onto a single per-link FIFO stream and treats collective intervals as hard barriers, preventing H2D traffic from colliding with critical-path `all_to_all`.
  - *Concurrent PCIe Streaming (Pure PCIe, transfer-bound)*: Enables concurrent PCIe streams when sparse MoE weight demand exceeds compute slack, maximizing aggregate bus utilization.
  - *Decoupled NVLink + PCIe (NVLink servers)*: Sequences `all_gather` and `all_to_all` over NVLink while pipelining FSDP shard H2D loads over PCIe in parallel.

![Profile-guided physical-link execution across pure PCIe and NVLink topologies](assets/blog/png/fig_link_awareness.png)

*Profile-guided physical-link execution ([SVG](assets/blog/svg/fig_link_awareness.svg)): (A) Link-blind concurrent PCIe H2D and NCCL collide and inflate `all_to_all` and `all_gather`; (B) compute-bound pure PCIe workloads serialize onto one FIFO pipe ($T_{\text{serial}} < T_{\text{blind}}$); (C) transfer-bound pure PCIe workloads enable concurrent streams for aggregate bus utilization ($T_{\text{conc}} < T_{\text{serial}}$); (D) NVLink servers run collectives on NVLink FIFO in parallel with PCIe H2D shard loads.*

### Joint Residency Selection and Barrier-Aware ALAP Scheduling

Prefetching alone cannot hide cold-start prefix weights or heavy post-collective layers, while naive As-Soon-As-Possible (ASAP) hoisting inflates staging memory and collides with collectives. MagiCompiler solves weight residency and transfer timing jointly under a single per-GPU weight budget $B = B_{\text{res}} + B_{\text{inf}}$.

![Inside MagiCompiler's scheduler: prefix resident-weight selection, barrier-aware two-pass ALAP, and residency-first budget split](assets/blog/png/fig3_joint_scheduler_and_vram.png)

*Three-stage joint space–time solver ([SVG](assets/blog/svg/fig3_joint_scheduler_and_vram.svg)): `SelectResident`, barrier-aware two-pass ALAP, and residency-first budget refinement over ordered weights W1–W5 around an `A2A Barrier`.*

Ordering weights by consumer deadline $d_i$, a resident set $R$ avoids cumulative prefix stalls if and only if cumulative streamed bytes stay within contention-free link supply, scaled by a target bus-utilization factor $\rho \in (0, 1]$ (where $\tilde{P}[d_i]$ excludes link-busy collective intervals and therefore flattens across every `A2A Barrier`):

$$
\forall i,\quad \sum_{j \le i,\; j \notin R} b_j \;\le\; \rho \cdot \mathrm{BW} \cdot \tilde{P}[d_i], \qquad \text{s.t.}\quad \sum_{j \in R} b_j \;\le\; B_{\text{res}}
$$

- **Stage 1, Prefix Resident-Weight Selection (`SelectResident`)**: First runs at full link utilization ($\rho = 1$), scanning weights in deadline order against the supply bound above. Any supply deficit (such as cold-start deficit $\Delta_1$ at `W1` or post-barrier deficit $\Delta_4$ at `W4`) triggers a greedy selection that prioritizes the smallest host-sharing group first (freeing rank-private Host DRAM before shared tensors) and picks the smallest affordable weight covering the deficit. Once hard deficits clear, binary search lowers $\rho^* < 1$ to tighten the effective supply curve and spend any remaining $B_{\text{res}}$ on the next highest-pressure weights, adding link headroom against runtime variance while reducing total PCIe traffic and eliminating host-DRAM copies for those pinned weights.
- **Stage 2, Barrier-Aware Two-Pass ALAP**: A backward pass schedules every remaining streamed transfer as late as possible before its consumer, pulling any transfer that would overlap an `A2A Barrier` cleanly ahead of the collective. A forward pass then assigns concrete launch points strictly within the in-flight staging cap $B_{\text{inf}}$.
- **Stage 3, Residency-First Budget Split**: An outer loop initializes $B_{\text{inf}} = \min(B, 2 b_{\max})$ (enough to double-buffer the largest single weight) and assigns the rest of $B$ to $B_{\text{res}}$, widening $B_{\text{inf}}$ by $+b_{\max}$ (for up to 5 rounds) only if a verified staging bottleneck remains.

### Single-Copy Host Pooling and Runtime Memory Enforcement

After compilation produces the placement and transfer schedule, a lightweight runtime enforces both host and device memory bounds.

- **Single-Copy Tiered Materialization**: Weights are loaded once directly into their planned tier. GPU-resident tensors land straight in VRAM with no host copy, while offloaded weights pack into NUMA-local pinned memory pools shared across ranks on the same socket (and across replicas in sharded mode).
- **One-Batch-Delayed Wave Reclamation**: Standard asynchronous offloaders rely on `tensor.record_stream(compute_stream)`, which defers allocator block reuse until a later synchronization sweep. MagiCompiler instead retires consumed staging buffers into CUDA-event-guarded waves and synchronizes only waves older than the most recent batch before new allocations, keeping the latest wave asynchronous while allowing immediate VRAM block reuse.

![Compile-first weight loading across deployment phases and one-batch-delayed GPU VRAM wave reclamation](assets/blog/png/fig_runtime_memory.png)

*Compile-first weight loading and runtime VRAM enforcement ([SVG](assets/blog/svg/fig_runtime_memory.svg)): (A) Symbolic compilation avoids eager host-DRAM initialization spikes and materializes offloaded weights once into a shared pinned pool while pinning resident weights $R$ directly to VRAM; (B) one-batch-delayed wave reclamation keeps the CUDA pipeline double-buffered while reusing staging blocks immediately within budget $B$, avoiding `record_stream()` allocator bloat.*

---

## Performance Benchmarks

We evaluate MagiCompiler on three public open-weight BF16 video DiTs: **Wan2.2-T2V-A14B** (14.3B), **MiniMax-H3** (33.1B), and **MAGI-2 Preview** (114B MoE). Consumer PCIe benchmarks run on 4× and 8× RTX 5090 (32 GB/GPU, PCIe Gen5 at 56.4 GB/s H2D) against **Diffusers** (leaf hooks), **vLLM-Omni 0.34**, and **SGLang 1.0**; NVLink cluster scaling runs on **8× H200**. All systems share identical attention kernels, while MagiCompiler runs unmodified native PyTorch against SGLang and vLLM-Omni with their custom compute kernels enabled. Note that $B$ bounds GPU-resident weights only, whereas reported NVML VRAM includes activations, staging buffers, and CUDA context.

### End-to-End Serving on RTX 5090

Across Wan2.2-A14B (14.3B), MiniMax-H3 (33.1B), and 114B MAGI-2 Preview, MagiCompiler achieves the lowest 5s step latency (up to **1.23×** faster than Diffusers and **1.17×–1.22×** faster than SGLang and vLLM-Omni), keeps peak per-GPU VRAM to **7.0–7.4 GB** at $B = 0$ GB (down to **6.4 GB** with sharded offloading, while vLLM-Omni OOMs on 114B MoE), and cuts peak node host RAM by **55%–80.3%**.

![End-to-end 4x RTX 5090 5s step latency, per-GPU NVML VRAM, and node-wide Host DRAM across Wan2.2-T2V-A14B, MiniMax-H3, and MAGI-2 Preview](assets/blog/png/fig1_e2e_serving_5090.png)

*End-to-end serving overview on RTX 5090 ([SVG](assets/blog/svg/fig1_e2e_serving_5090.svg)): Steady 5s step latency, physical GPU VRAM (NVML), and node-wide Host DRAM (lower is better across all three panels). Panel C reports 4× CP4 for dense DiTs and 8× CP8/EP4 (two EP4 replicas) for 114B MAGI-2 Preview.*

### Host Memory Lifecycle and Multi-GPU Scaling

Compile-first materialization and single-copy host pooling keep host RAM minimal through setup (`5.6 GB` on MiniMax-H3 CP4), flat from 1 to 4 GPUs (**71.9 → 83.9 GB** vs. linear per-GPU duplication up to **426.6 GB**), and shared across replicas on 8× 114B MAGI-2 (**253.1 GB** vs. SGLang `563.8 GB`).

![Host DRAM usage across lifecycle phases, 1-to-4 GPU scaling, and 8-GPU 114B MAGI-2 Preview deployment on RTX 5090](assets/blog/png/fig_host_dram_usage.png)

*Node-wide Host DRAM usage on RTX 5090 at $B = 0$ GB ([SVG](assets/blog/svg/fig_host_dram_usage.svg)): (A) MiniMax-H3 CP4 lifecycle across deployment phases; (B) peak host RAM scaling from 1 to 4 GPUs; (C) 114B MAGI-2 Preview across 8 GPUs (two EP4 replicas).*

### Hardware-Level Execution Trace (`nsys` / CUPTI)

- **Baseline Stalls and Collisions**: On MiniMax-H3 CP4 (4× RTX 5090, 768p 5s), Diffusers avoids PCIe collisions (`0.3%` contention) but exposes **516.5 ms** of H2D stalls (`5,604 ms`/step, `61.3%` overlap). SGLang 1.0 and vLLM-Omni 0.34 incur **57.0%–58.8%** PCIe/NCCL contention, doubling Ulysses `all_to_all` time from ~584 ms to **1,110–1,184 ms**, lowering PCIe bandwidth to **47.0–49.3 GB/s**, and exposing **776.6–915.5 ms** of H2D (`5,321–5,334 ms`/step, `36.8%–42.1%` overlap).
- **Zero-Contention and Zero-Stall Execution**: MagiCompiler ($B = 0$ GB) achieves **0.0%** PCIe/NCCL contention, sustains **56.2 GB/s** PCIe Gen5, keeps `all_to_all` unstretched at **584 ms**, and reaches **97.1%** H2D overlap (`34.1 ms` cold-start only, `4,567 ms`/step). At $B = 14$ GB (`SelectResident`), exposed H2D drops to **0.0 ms** (**100.0%** overlap, `55.9 GB/s`) while reducing total H2D volume by **21.1%** (`61.7 GB` to `48.7 GB`).

![Unmodified Device-0 nsys (CUPTI) hardware execution timelines on MiniMax-H3 CP4 (4x RTX 5090)](assets/blog/png/fig6_nsys_hardware_timeline.png)

*Unmodified Device-0* `nsys` *(CUPTI) hardware timeline on MiniMax-H3 CP4 ([SVG](assets/blog/svg/fig6_nsys_hardware_timeline.svg)): Zoom on $t = 0\text{–}315$ ms (*`TokenRefiner` *+ DiT Blocks L0–L2).*

### Speedup Attribution: Scheduling vs. Compilation

Disabling prefetch hoisting (`torch.compile Only`) on identical compiled graphs isolates compilation from transfer scheduling: compilation alone runs slower than eager SGLang on weight-heavy MiniMax-H3 (`1.06×`) and 114B MAGI-2 (`1.38×`), whereas MagiCompiler's ALAP scheduling and weight residency drive **1.23×** and **1.69×** net speedup respectively (**1.03×** on compute-heavy Wan2.2).

![Speedup attribution on 4x RTX 5090 isolating whole-graph torch.compile from MagiCompiler ALAP scheduling and weight residency](assets/blog/png/fig_speedup_attribution.png)

*Same-graph speedup attribution on 4× RTX 5090 ([SVG](assets/blog/svg/fig_speedup_attribution.svg)): 5s steady latency normalized to eager SGLang (`1.00×`, lower is faster).*

### Compiler and FSDP Comparison Across Servers (H200 & RTX 5090)

Against **SimpleFSDP + TorchInductor** and **FSDP2 + `torch.compile`** across 8× H200 (NVLink) and 4–8× RTX 5090 (Pure PCIe), MagiCompiler achieves the best latency–VRAM trade-off in both offloaded and GPU-only modes, matching GPU-only latency within 3% on 8× H200 1080p while saving **11.0 GB VRAM per GPU**. Across all models and servers, 5s-to-10s and 540p-to-1080p transitions incur **0.0 s** recompilation overhead (vs. up to `19.1 s` for `FSDP2` and `70.9–358 s` for `SimpleFSDP`).

![Compiler and FSDP benchmark across 8x H200 NVLink and 4-8x RTX 5090 Pure PCIe showing 5s step latency and peak GPU VRAM](assets/blog/png/fig_fsdp_compiler_servers.png)

*Compiler and FSDP comparison across 8× H200 (NVLink) and 4–8× RTX 5090 (Pure PCIe) ([SVG](assets/blog/svg/fig_fsdp_compiler_servers.svg)): (A–B) 114B MAGI-2 Preview 5s step latency and peak GPU VRAM on 8× H200 across `H2D-only`, unified `FSDP + H2D`, and GPU-only FSDP; (C) 5s step latency on 4–8× RTX 5090.*
