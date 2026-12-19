# Mac 本地推理引擎调研

这份笔记关注四个项目在 Apple Silicon 上如何管理内存、从 SSD 预取数据、优化 Metal Kernel 和调度推理任务。

- [Splash](https://github.com/incoai/splash/tree/main)
- [Lithos-Metal](https://github.com/lithos-ai/lithos-metal)
- [Uzu](https://github.com/trymirai/uzu)
- [Sushi](https://github.com/beamivalice/sushi)

## Sushi

### 1. SSD Cache

#### 权重存储与内存预算

```mermaid
flowchart TB
    disk[("SSD · Safetensors Shards<br/>全部 Routed Expert 权重")]
    subgraph mem["MacBook 统一内存"]
        trunk["常驻权重<br/>Attention · Router · Shared Experts"]
        kv["KV Cache"]
        work["Compute Workspace"]
        subgraph cache["Expert Cache（示例）"]
            l0["Layer 0 · E1 / E5 / E8 / E12"]
            l1["Layer 1 · E2 / E3 / E9 / E31"]
            l2["Layer 2 · E0 / E7 / E4 / E15"]
        end
    end
    disk -->|按需读取或预取| cache
```

Memory Budget Planner 先从总预算中扣除常驻权重、KV Cache、计算工作区和其他开销，得到可用于缓存 Expert 的内存。

$$
M_{\text{Expert Cache}} = M_{\text{Budget}} -M_{\text{Trunk}} -M_{\text{KV}} -M_{\text{Workspace}} -M_{\text{Other}}
$$

接着，根据各个 Expert 的大小，确定每层可以缓存多少个 Expert。

Sushi 支持混合位宽的 Expert（Mixed Bit-width Experts）。同一层内，不同位宽的 Expert 可以分别使用独立的缓存池。例如，Layer 0 可以按以下方式组织。

```text
Layer 0
├── 2-bit Expert Pool   [slot_0, slot_1, slot_2]
└── 3-bit Expert Pool   [slot_0, slot_1, ...]
```

#### Cache Eviction

`GroupCache` 通过 `expert_to_slot` 和 `slot_to_expert` 维护双向映射，并用 `ages`、`ready`、`prefetch_seq` 和 `tick` 记录缓存状态。

**Per-layer LRU**。Sushi 先保护本次计算需要的所有 Expert，再从其余候选中淘汰最久未使用的 Expert。

如果 Prefill 阶段同一批 Token 需要的不同 Expert 数量超过缓存容量，Sushi 会使用额外的临时 Workspace，并优先将当前批次中使用频率更高的 Expert 留在 Cache 中。

预测错误时，预取的 Expert 可能永远不会被使用。为减少缓存污染（Cache Pollution），Sushi 对按需加载和预测加载的 Expert 采用不同的优先级。

- 正常请求加载的 Expert 放到 LRU 的高优先级端。
- 预测加载的 Expert 放到 LRU Tail。
- 如果预测的 Expert 被真正使用，再提升它的优先级。
- 在连续进行预取时，也会保护刚刚预取但尚未消费的 Expert，避免彼此反复淘汰。

#### Prefetch 如何预测未来需要哪些权重？
第 $l$ 层的 Router 先计算 $S_l = H_l W_l^{\mathrm{router}}$，再通过 Top-K 选择 Expert。要提前预测下一层的路由，难点在于 $H_{l+1}$ 还没有计算出来。

Sushi 假设相邻 Transformer Layer 的 Hidden State 具有一定相似性，用当前层的输入乘以未来第 $l+d$ 层的 Router 权重，估计该层的路由分数。

$$
\hat{S}_{l+d} = H_l W_{l+d}^{\mathrm{router}}
$$

DeepSeek 路径的基础 Lookahead Distance 为 3 层。单行 Decode 时，系统还会根据硬件和配置调整预测距离，例如提前 6 层或 7 层。

#### Prefetch 和 Compute 如何重叠？

GPU 可能仍在使用某个 Cache Slot，后台线程不能直接覆盖其中的数据。Sushi 使用独立的 Background Prefetch Worker，把预取拆成两个阶段。

```mermaid
flowchart LR
    ssd[("SSD")] -->|后台读取| stage["Staging Buffer"]
    stage -->|确认可写后填入| slab["Expert Cache Slab"]
```

预取结果可以先暂存在 `parked` Buffer 中。实际路由结果出来后，按以下情况处理。

- 真实请求命中原有 Cache，可以丢弃不需要的预测结果。
- 真实请求需要预测的 Expert，直接消费已经读取的数据。
- 如果读取还在进行，可以等待对应任务完成。
- 如果预测错误，继续执行正常的 Demand Loading。

#### 如何限制 SSD 预取带宽？

错误的预取会占用 SSD 带宽，阻塞正常的按需读取。Sushi 使用 `PrefetchCredit` 限制预取量。

只有剩余预算能够容纳完整 Expert 时，才值得发起对应预取。

$$
Credit = \max(0,\alpha B_{\text{SSD}}T_{\text{forward}} -D_{\text{demand}})
$$

- $\alpha$ 是用户允许使用的 SSD 带宽比例。
- $B_{\text{SSD}}$ 是探测得到的最大读取带宽。
- $T_{\text{forward}}$ 是本轮 Forward 的执行时间。
- $D_{\text{demand}}$ 是正常请求已经消耗的读取字节数。

`--ssd-prefetch` 的默认值为 **0**。

### 2. Kernels

#### SSD I/O 与 Metal 权重访问

Sushi 利用 Apple Silicon 的统一内存。Zero-copy 指的是在满足条件时，GPU 可以直接使用已经加载到统一内存中的权重，省去额外的 Tensor 拷贝。SSD 到内存的读取仍然存在，部分非对齐读取和预取路径也会使用中间 Buffer。

#### Fused Dequantization + GEMV

- 使用 16×16 的 Tile 布局。
- 使用多个 SIMD Groups。
- 直接读取压缩后的 Trellis Weight。
- 在 Kernel 内部解码低比特权重。
- 通过 FMA 进行累加。
- 使用 SIMD Shuffle 和 Threadgroup Memory 进行归约。

#### Prefill 和 Decode 的 Kernel 选择

Kernel Dispatch Policy 根据输入行数选择执行路径。源码中的一个基础阈值为 `pub const DECODE_ROWS_MAX: usize = 16;`。

```mermaid
flowchart TD
    rows{"输入行数"} -->|较少| mv["GEMV Kernel"]
    rows -->|较多| mm["GEMM Kernel"]
    mv --> d["典型场景 · Decode"]
    mm --> p["典型场景 · Prefill"]
```

具体阈值还会根据硬件、量化方式、Expert 数量和 Verify Batch 等因素变化。

### 3. Scheduling

和 vLLM、SGLang 一样，Sushi 需要调度多个请求。SSD Streaming 还会引入额外的 I/O 等待，Sushi 在两个层次上利用这段时间。

1. **请求之间**。Sushi 使用 `FillWaitCtx` 记录等待状态。当某个请求需要等待 SSD 读取 Expert 时，在满足条件的情况下，Scheduler 可以插入其他准备好的窄 Decode 任务。

2. **同一 MoE Layer 内部**。Sushi 让缓存命中部分的计算与缺失部分的读取重叠。DeepSeek 对应的代码会先提交已命中 Expert 的计算，同时让 `FillPool` 异步读取缺失的 Expert，再补算缺失部分。

## Splash

Splash 使用 C++、Objective-C++ 和 Metal 开发，主要功能包括以下几项。

- 自研 Metal Kernel
- DFlash 2 Speculative Decoding
- Automatic Memory Planning
- SSD Expert Streaming
- KV Cache Offloading
- Prefix Cache
- Dynamic Request Scheduling

### 1. Memory Budget Planner

#### 内存预算的组成

```mermaid
flowchart TB
    total["Total Memory Budget"] --> fixed["Fixed Model Weights"]
    total --> runtime["Runtime Arenas"]
    total --> kv["KV Cache Allowance"]
    total --> states["Cached States"]
    total --> ple["PLE Table"]
    total --> store["Expert Store"]
    store --> buffers["Staging Buffer<br/>Prediction Buffer"]
    store --> index["Metadata<br/>Slot Tables"]
    store --> weights["Expert Weight Cache"]
```

#### Expert Store 如何跨层共享缓存？

Sushi 在每层内按位宽划分 Expert Pool。Splash 则让 Expert Layout 相同的多个 Layer 共享一个缓存池。
这里的 Layout 取决于 Gate、Up、Down Projection 的量化格式、形状和存储布局。

跨层共享允许高频访问的 Layer 自然占用更多缓存空间。不过，也会引入不同 Layer 之间的缓存竞争。

```mermaid
flowchart LR
    l0["Layer 0"] --> a["共享池 A<br/>L0E1 · L1E3 · L2E8<br/>L0E5 · L2E4 · L1E9"]
    l1["Layer 1"] --> a
    l2["Layer 2"] --> a
    l3["Layer 3"] --> b["共享池 B<br/>L3E1 · L4E5 · L3E7"]
    l4["Layer 4"] --> b
```

- 同一个 Layout 下的 Experts 可以跨层共享 Slot。
- 不同 Layout 有独立的缓存空间。
- 如果某种 Layout 只有一个 Layer 使用，就让这个 Layer 的全部 Expert 常驻。
- 每个可流式加载的 Layout 至少保留一个完整 Layer 的 Expert 容量。

#### 如何计算可缓存的 Expert 数量？

**第一步，扣除固定开销，计算可用于 Expert 权重的内存。**

$$
M_{\text{fixed}} = M_{\text{staging}}+ M_{\text{metadata}}+ M_{\text{tables}}+ M_{\text{prediction}} +\cdots
$$

$$
M_{\text{available}} = M_{\text{expert store}}-M_{\text{fixed}}
$$

**第二步，根据缓存比例计算每种 Layout 的 Slot 数量。**

- $r$ 为 Expert 缓存比例。
- $L_g$ 为第 $g$ 种 Layout 包含的 Layer 数量。
- $E$ 为每层 Expert 数量。

$$
N_g(r)= \operatorname{clamp} \left( \lfloor rL_gE\rfloor, E, L_gE \right)
$$

这里的 `clamp` 确保每种 Layout 至少能缓存一个完整 Layer 的 Expert。

**第三步，二分搜索最大缓存比例。** 在各个 Layout 的 Slot 总开销不超过可用内存的前提下，选取最大的 $r$。

### 2. Dynamic Memory Management

Splash 将一个 Expert Pool 划分为多个 Chunk，每个 Chunk 包含多个 Slot。Floor Chunk 保证最低常驻容量，Elastic Chunk 用于动态扩缩容。

```cpp
kExpertFloorShare = 0.85;
kExpertElasticChunkBytes = 1ULL << 30;
```

在适用的自动配置下，基础 Floor 为 85% 的 Slot，剩余部分按约 1 GiB 的 Chunk 进行管理。
但有两个例外：
- KV 可以 Spill 到 SSD 的配置，Floor 比例为 100%。
- 用户显式指定 `--expert-memory SIZE` 时，容量固定，不进行自动扩缩容。

**为什么需要动态扩缩容？**

本地推理期间，用户可能打开浏览器或 IDE，Agent 的 Context Length 也可能持续增长。Splash 可以根据内存压力释放或恢复部分缓存。释放 Chunk 时，它会尝试将仍需保留的 Expert 移到低地址的空闲 Slot，并淘汰较冷的 Expert。

### 3. Eviction Policy — Adaptive Replacement Cache

Sushi 使用 Per-layer LRU。Splash 的多个 Layer 会争用同一批 Slot，如果只按最近访问时间淘汰，一个 Layer 的 Expert 可能被其他 Layer 全部挤出缓存。Splash 使用 ARC，在近期访问和重复访问之间动态调整容量。

#### ARC 的四个列表

```mermaid
flowchart TB
    subgraph actual["Actual Cache · 保存权重"]
        t1["T1 · 最近访问一次的 Expert"] -->|再次命中| t2["T2 · 重复访问的 Expert"]
    end
    subgraph ghost["Ghost Cache · 只记录历史"]
        b1["B1 · 从 T1 淘汰"]
        b2["B2 · 从 T2 淘汰"]
    end
    t1 -->|淘汰| b1
    t2 -->|淘汰| b2
```

|情况|操作|
|---|---|
|新 Expert|放入 T1|
|T1 Hit|提升到 T2|
|T2 Hit|更新最近访问状态|
|B1 Hit|增大 T1 的目标容量|
|B2 Hit|增大 T2 的目标容量|

#### Prefill 阶段的特殊处理

如果 Prefill 阶段把所有低频 Expert 都放入缓存的高优先级位置，就很容易把 Decode 阶段有价值的数据全部淘汰。因此 Splash 定义了一个 Long Chunk 判定条件。

$$
\text{rows}\times\text{TopK} \geq 3\times N_{\text{experts}}
$$

满足条件时，将此次访问视为 Scan：
- Cache Hit 不改变原有访问排序。
- 新加载的数据放在 T1 最容易被淘汰的一端。
- 扫描产生的淘汰不积累普通的 Ghost 历史。

### 4. Prefetch

#### 如何预测下一层需要的 Expert？

Splash 使用当前 Block 的输入和下一层的 Router 权重额外计算一次路由，向前预测一层（One-layer Lookahead）。Sushi 的 DeepSeek 路径则会根据模型和配置调整预测距离。

#### 如何确定预取顺序？

它会对多行输入预测出来的 Expert Routing Weight 进行累加。过滤掉已驻留的 Experts 之后，按照分数从高到低进行读取。

#### Prefill 和 Decode 的预取策略

Splash 根据本次 Expert Load 的输入行数调整策略。

**小规模计算（Rows ≤ 32）**

- 一轮完成当前 Expert 的加载。
- 使用下一层 Router 预测未来 Expert。
- 利用空闲 Staging Buffer 进行后台读取。

**大规模计算（Rows > 32）**

- 将待加载 Expert 拆成多轮。
- 每轮使用一半 Staging Buffer。
- GPU Repack 当前轮时，另一半用于下一轮预读。

**满足 Long Chunk 条件时**，即 $\mathrm{Rows}\times\mathrm{TopK}\geq 3\times\mathrm{Experts}$，Splash 假设下一层的大部分 Expert 都可能被用到。当前层最后一轮 Repack 完成后，开始尽可能多地预读下一层未驻留的 Expert。

### 5. Metal Kernel

|文件|功能|
|---|---|
|[moe_gguf.metal](https://github.com/incoai/splash/blob/main/runtime/metal/kernels/shared/moe_gguf.metal)|GGUF MoE Expert 计算|
|[moe_int8.metal](https://github.com/incoai/splash/blob/main/runtime/metal/kernels/shared/moe_int8.metal)|INT8 MoE 计算|
|[gguf_repack.metal](https://github.com/incoai/splash/blob/main/runtime/metal/kernels/shared/gguf_repack.metal)|Weight Repack|
|[moe_expert_chunk.h](https://github.com/incoai/splash/blob/main/runtime/metal/kernels/common/moe_expert_chunk.h)|Expert Chunk 寻址|
|[moe_gguf_expert_tile.h](https://github.com/incoai/splash/blob/main/runtime/metal/kernels/common/moe_gguf_expert_tile.h)|Quantized Expert Tile 计算|
|[MoE.cpp](https://github.com/incoai/splash/blob/main/runtime/ops/MoE.cpp)|Kernel Dispatch|

#### 核心 Kernel 设计亮点

1. **Gate-Up Fusion**（`moe_gguf.metal`）
   - 将 SwiGLU 的 Gate 和 Up Projection 合并在同一个 Kernel 内执行：不同 SIMD Group 分别负责 Gate 和 Up 的部分计算，并在 Threadgroup 内完成归约与 $\operatorname{SiLU}(W_{gate}X) \odot W_{up}X$ 激活。
   - 配套优化：支持 8/16/32 Rows 多实例、K 维度 Partition、SIMD Group 并行、Gate-Up 与 Down 的 Chained Kernel 路径，以及基于量化格式的 Function Constant 特化。
2. **Expert Slot Indirection**（对 SoloServe 尤其值得借鉴）
   - 传统 Resident 模型按固定偏移 `base + expert_id * expert_size` 寻址，而 SSD Streaming 下 Expert 可能落在任意 Cache Slot。
   - Splash 通过两级间接寻址：`Expert ID → Slot Table → Slot ID → Chunk Address Table → Physical Weight Address`，从而让 **Resident 和 Streamed Expert 完全复用相同的核心计算 Kernel**。

## Lithos-Metal

### 1. Memory Budget Planner

#### Lithos 如何加载模型权重

1. **Packed Model Weights**。预先按执行时需要的布局重排权重，并将文件保存在 SSD 上。
2. **Memory Mapping**。通过 `mmap()` 将权重文件映射到进程的虚拟地址空间。例如，映射一个 20 GB 的文件后，程序可以通过返回的地址访问权重，实际驻留的物理页由系统管理。
3. **Metal Buffer Binding**。Apple Silicon 的 CPU 和 GPU 共享物理内存。Lithos 通过 `newBufferWithBytesNoCopy` 在映射区域上创建 Metal Buffer，GPU Kernel 可以直接访问权重，省去一次额外拷贝。这就是 **Zero-copy Weight Loading**。

#### 如何判断内存是否够用？

Lithos 可能会为 Prefill 和 Decode 分别生成不同的执行 Program。两个 Program 的 Weight Layout 可能不同，也可能可以共享。它会计算两个 Program 合并后的 Buffer 占用，对于可以共享的 Weight、State、StepState 等进行去重。

$$
M_{\text{Prefill}\cup\text{Decode}} \leq 0.9 M_{\text{Recommended Working Set}}
$$

```mermaid
flowchart TD
    check{"合并去重后能否同时容纳？"}
    check -->|能| shared["共享权重和状态（含 KV Cache）<br/>保留 Prefill 与 Decode 各自的 Scratch"]
    check -->|不能| p["Prefill 权重布局、KV Cache、Prefill Scratch"]
    p --> release["释放阶段性 Buffer，保留状态"]
    release --> d["Decode 权重布局、KV Cache、Decode Scratch"]
```

#### MoE 如何寻址 Expert 权重？

假设每个 Expert 占 4 MB，且权重连续存储。当 Router 选择 Expert 4 时，GPU 可以根据固定偏移直接计算权重地址（Direct Addressing）。

```cpp
weight_ptr = base_ptr + expert_id * expert_size;
```

#### Lithos 的 SSD Cache 到底缓存什么

它实现了一个两级 Prefix Cache。

```mermaid
flowchart TD
    prompt["Incoming Prompt"] --> lookup{"Prefix Matching"}
    lookup -->|内存命中| memory["Memory Cache"]
    lookup -->|磁盘命中| disk[("Disk Cache")]
    disk --> load["Load Checkpoint"]
    load --> restore["Restore State"]
    memory --> restore
    restore --> rest["Prefill Remaining Tokens"]
```

它缓存的内容包括：
- Attention KV Cache
- DSpark Injected Context KV
- GDN Convolution State
- GDN Recurrent State
- GPU StepState

### 2. Kernel

#### Compiler-based Optimization vs. Rule-based Dispatch

Sushi 和 Splash 主要采用 **Rule-based Dispatch**，由开发者预先实现不同的 Kernel 和执行路径，Runtime 根据 Hardware Profile、Tensor Shape 等条件选择合适的实现。

Lithos 采用更完整的 **Graph IR + Compiler Pass** 架构，通过分析计算图的依赖关系，进行 Operator Fusion、Kernel Selection、Memory Planning 和 Metal Code Generation，最终生成优化后的执行计划。

例如，对于 SwiGLU 计算：

```python
y = silu(x @ W_gate) * (x @ W_up)
```

- **Sushi / Splash**：通过预定义的条件判断，选择 Fused Gate-Up Kernel 或多个独立 Kernel。
- **Lithos**：通过计算图表示算子及其依赖关系，由 Compiler Pass 根据预定义的 Fusion Rules 对符合条件的计算区域进行融合和优化。

```text
Sushi / Splash:
Predefined Kernels → Dispatch Rules → Execution

Lithos:
Graph IR → Optimization Passes → CodeGen → Execution
```

核心区别在于**优化决策的抽象层次**。前者主要在 Kernel 和 Runtime 层面组织优化，后者进一步将优化提升到计算图和编译器层面。

#### Persistent Worker（持久化计算单元）

Lithos 将大型算子拆分成多个小任务（Task），让固定数量的 GPU Threadgroups 作为 Worker，在一次 Kernel 执行期间持续处理多个任务，并通过 Barrier 保证任务之间的依赖关系，从而减少 Kernel Launch 开销，提高 GPU 利用率。

例如，将矩阵乘法拆分为多个 Tile，由不同 Worker 连续执行。

```text
Worker 0: QKV Tile 0 → Attention Part 0 → Output Tile 0
Worker 1: QKV Tile 1 → Attention Part 1 → Output Tile 1
Worker 2: QKV Tile 2 → Attention Part 2 → Output Tile 2
```

Compiler 负责规划任务分配、Worker 数量及同步策略。

源码：[static_fusion.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/compiler/static_fusion.py#L929)

#### Gated DeltaNet Megakernel（算子融合与状态复用）

针对 Qwen Hybrid Architecture 中的 Gated DeltaNet（GDN）层，Lithos 将多个连续算子融合到一个大型 Kernel 中，减少中间 Tensor 的内存读写和 Kernel Launch 开销。

```mermaid
flowchart TD
    qkv["QKV Projection"] --> conv["Convolution"]
    conv --> norm["Q/K Normalization"]
    norm --> update["Gated Delta Update"]
    update --> gated["Gated Normalization"]
    gated --> out["Output Projection"]
```

此外，GDN 需要持续维护一个 Recurrent State（循环状态矩阵）。Lithos 将其切分给不同 Worker，使每个 Worker 在处理多个 Token 时持续更新自己负责的部分。

```text
Worker 0: State Slice 0 → Token 0 → Token 1 → Token 2
Worker 1: State Slice 1 → Token 0 → Token 1 → Token 2
Worker 2: State Slice 2 → Token 0 → Token 1 → Token 2
```

**核心优化是 Operator Fusion + State Reuse，减少对 Unified Memory 的重复访问。**

源码：[gdn_fusion.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/compiler/gdn_fusion.py) · [gdn_mixer.metal](https://github.com/lithos-ai/lithos-metal/blob/main/kernels/common/gdn_mixer.metal)

#### MoE Kernel Optimization（Expert 权重复用）

Lithos 采用 Grouped Expert Execution，将路由到相同 Expert 的多个 Token 分组计算，使它们能够共享 Expert 权重的读取，减少重复访存，提高内存带宽利用率。

例如，Router 产生以下路由结果。

```text
Token 0 → Expert 1, Expert 3
Token 1 → Expert 1, Expert 5
Token 2 → Expert 3, Expert 5
```

按照 Expert 重新分组后：

```text
Expert 1 → Token 0, Token 1
Expert 3 → Token 0, Token 2
Expert 5 → Token 1, Token 2
```

这样读取一块 Expert 1 的权重时，就可以同时为 Token 0 和 Token 1 进行计算。该优化尤其适用于同时处理多个 Token 的 Prefill 阶段。

源码：[moe_fusion.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/compiler/moe_fusion.py#L129-L145) · [moe_group.metal](https://github.com/lithos-ai/lithos-metal/blob/main/kernels/common/moe_group.metal)

### 3. Scheduling

#### GPU Command Scheduling（GPU 指令复用）

Lithos 利用 Metal 的 **Indirect Command Buffer（ICB）**，提前将 Decode 阶段需要执行的一系列 GPU 指令编码并保存，后续生成每个 Token 时，通过更新运行状态（StepState）并重复执行 ICB，减少 CPU 重复编码 GPU 指令的开销。

例如，每个 Token 都需要执行相同的计算流程。

```mermaid
sequenceDiagram
    participant C as CPU
    participant G as GPU
    Note over C,G: 普通方式
    loop 每个 Token
        C->>G: 编码并提交指令
        G->>G: 执行计算
    end
    Note over C,G: ICB 方式
    C->>G: 初始化时编码并保存 ICB
    loop 每个 Token
        C->>G: 提交 ICB 回放
        G->>G: 执行并更新状态
    end
```

由于 Decode 阶段每个 Token 的计算流程基本一致，变化的主要是输入 Token、当前位置和 KV Cache 等运行状态，因此可以复用相同的 GPU 指令序列。

此外，Lithos 可以限制 In-flight Command Buffer（已提交但尚未执行完成的命令缓冲区）的数量，在 GPU 利用率和响应延迟之间进行权衡。

**核心优化是 Command Reuse，减少 CPU Dispatch Overhead，类似于 CUDA Graph 的思路。**

源码：[metal_core.mm · ICB Encoding](https://github.com/lithos-ai/lithos-metal/blob/main/runtime/src/metal_core.mm#L224-L250) · [metal_core.mm · ICB Replay](https://github.com/lithos-ai/lithos-metal/blob/main/runtime/src/metal_core.mm#L327-L373)

#### GPU-resident Generation Control（GPU 端生成控制）

Lithos 将 Decode 过程中需要维护的控制状态保存在 GPU Buffer（StepState）中，由 GPU 直接更新 Token Position、停止条件、Draft Token 接受数量等信息，减少每个 Token 生成过程中 CPU 与 GPU 的同步开销。

例如，传统的 Decoding Loop 需要 CPU 参与判断生成是否结束。

```text
传统方式：
GPU Forward → CPU 判断 EOS → CPU 更新状态 → GPU Forward

Lithos 方式：
GPU Forward → GPU 判断 EOS → GPU 更新状态 → 下一轮计算
```

GPU 维护的部分状态包括：

```text
StepState
├── position     当前 Token 位置
├── step         当前生成步数
├── accepted     接受的 Draft Token 数量
├── verify_len   待验证的 Draft Token 数量
├── ring_head    输出 Token 环形缓冲区指针
└── done         是否结束生成
```

CPU 仍然负责提交命令和获取生成结果，但可以减少逐 Token 的同步与控制决策。

**核心优化是将部分生成控制逻辑下沉到 GPU，减少 CPU-GPU Synchronization。**

源码：[step_state.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/core/step_state.py) · [spec_ops.metal](https://github.com/lithos-ai/lithos-metal/blob/main/kernels/common/spec_ops.metal#L148-L196)

---

**ICB Replay 和 GPU 端生成控制可以配合使用。**

| 优化                              | 解决的问题                              |
| ------------------------------- | ---------------------------------- |
| ICB Replay                      | 避免 CPU 为每个 Token 重复编码 GPU 指令       |
| GPU-resident Generation Control | 减少 CPU 为每个 Token 读取结果、判断条件和更新状态的开销 |

### 4. Speculative Decoding

Lithos 使用 DSpark 进行推测解码。

### 5. Hardware-specific Autotuning（硬件自适应调优）

Lithos 根据 Apple GPU 的芯片型号、GPU 核心数和 GPU Family，选择对应的硬件优化配置。即使是同一型号的芯片，不同核心数的版本也可以拥有独立的优化策略。

```text
monolith/backends/metal/
├── m3_pro/
├── m3_max_30c/
├── m4_pro/
├── m4_max/
├── m5_pro/
├── m5_max_32c/
└── m5_max_40c/
    ├── config.json          # 硬件配置
    ├── kernel-choices.json  # 算子调优结果
    ├── attention.py
    ├── mlp.py
    ├── scheduling.py
    └── recipes/             # 高层优化方案
```

Sushi 和 Splash 同样具备硬件感知能力。Lithos 值得关注的地方在于，它将硬件识别、自动调优、配置存储和 Compiler 结合起来，使优化结果能够被持久化和复用。

源码：[Hardware Backend](https://github.com/lithos-ai/lithos-metal/tree/main/monolith/backends/metal) · [registry.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/backends/metal/registry.py)

#### Kernel Choices（算子级自动调优）

对于同一个算子，不同的 Threadgroup 大小、矩阵切分方式和计算参数，在不同硬件上可能产生不同的性能表现。

Lithos 提供两套机制：

- **Autotuner** 在目标设备上实际运行多个候选 Kernel，测量执行时间，选择性能更好的配置。
- **KernelChoices** 读取之前已经测量好的配置，供 Compiler 选择 Kernel 时使用。

```mermaid
flowchart TD
    input["GEMV · 矩阵形状与量化格式"] --> a["候选 Kernel A"]
    input --> b["候选 Kernel B"]
    input --> c["候选 Kernel C"]
    a --> test["在目标设备上运行 Benchmark"]
    b --> test
    c --> test
    test --> best["选择耗时最短的配置"]
    best --> file["kernel-choices.json"]
```

例如，Lithos 在 40 核 M5 Max 上保存了以下实际 GEMV 调优结果。

|Matrix Shape|默认耗时|调优后耗时|延迟下降|
|---|--:|--:|--:|
|14336 × 5120|84.3 μs|71.2 μs|15.5%|
|16384 × 5120|63.1 μs|54.9 μs|13.0%|

日常 Serving 创建 Session 时采用以下配置。

```python
autotune=False
measured_choices=True
```

即优先复用已有的实测调优结果，避免每次部署模型时重新进行 Benchmark。

**核心思想是将一次性的调优成本转化为可重复使用的性能优化配置。**

源码：[autotune.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/compiler/autotune.py) · [kernel-choices.json](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/backends/metal/m5_max_40c/kernel-choices.json) · [serve.py](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/serve.py#L128-L134)

#### Recipes（计算模块级优化配置）

Lithos 进一步将多个算子的执行策略组织成 Recipe，用于描述整个计算模块应该如何执行。

```text
recipes/
├── attention-optimization/
├── mlp-optimization/
└── dspark/
```

Recipe 可以控制以下参数：

- 是否进行 Kernel Fusion。
- Attention 如何切分。
- Persistent Worker 数量。
- SIMD Group 数量。
- Barrier 同步策略。
- 不同 Context Length 对应的执行配置。

例如，在同一台 40 核 M5 Max 上，Lithos 为 27B 模型的 8-row Attention 计算选择了不同的配置。

|参数|4K Context|32K Context|
|---|--:|--:|
|Workers|120|157|
|Attention Chunk Tiles|16|32|
|Merge Unroll|2|4|
|Scalar SIMD Groups|2|8|
|Attention Prepare|False|True|

随着 Context Length 增长，Attention 的计算量和访存需求发生变化，因此最优的任务划分和并行策略也可能发生变化。

源码：[recipes/](https://github.com/lithos-ai/lithos-metal/tree/main/monolith/backends/metal/m5_max_40c/recipes) · [4K · attention-ee10038aa6.json](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/backends/metal/m5_max_40c/recipes/attention-optimization/attention-ee10038aa6.json) · [32K · attention-198c66a1ca.json](https://github.com/lithos-ai/lithos-metal/blob/main/monolith/backends/metal/m5_max_40c/recipes/attention-optimization/attention-198c66a1ca.json)

#### Kernel Choices 与 Recipes 的区别

|对比维度|Kernel Choices|Recipes|
|---|---|---|
|优化粒度|单个算子|整个计算模块|
|优化对象|GEMV、GEMM、GDN|Attention、MLP、Speculative Decoding|
|优化内容|Tile Size、矩阵切分、Kernel 参数|算子融合、Worker 数量、任务调度|
|核心问题|一个算子怎么计算最快|多个算子怎么组织执行最快|

## Uzu

### 1. Quantization

Uzu 有自己配套的模型转换和量化工具 [Lalamo](https://github.com/trymirai/lalamo)，目前在 MoE Expert 上主要支持三种量化格式。

|量化格式|实现方式|特点|
|---|---|---|
|MiraiM|Affine U4 + Hadamard Transform|固定 4-bit 整数量化|
|MiraiS|Trellis Quantization + Kronecker Transform|支持不同 Expert 使用不同编码码率|
|NVFP4|4-bit Floating Point|每 16 个权重共享一个 Scale|

源码：[moe.rs](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L175-L271) · [官方量化技术文章](https://trymirai.com/blog/quantization)

#### MiraiM（Fixed Bit-width Quantization）

MiraiM 使用 Hadamard Transform 将权重中的极端值（Outliers）的影响分散到多个维度，降低低比特量化带来的精度损失，再使用 4-bit Affine Quantization 压缩权重。

其权重由三个部分组成。

```text
Quantized Expert
├── Weights       4-bit 量化权重
├── Scales        BF16 缩放系数
└── Zero Points   4-bit 零点
```

每 64 个权重共享一组 Scale 和 Zero Point，反量化过程可以简化为：

$$
W \approx (W_q-Z)\times S
$$

例如，假设一个 MoE Layer 包含 128 个 Expert，每个 Expert 的某个投影矩阵大小为 $4096\times4096$。

```text
FP16:
4096 × 4096 × 2 Bytes = 32 MiB / Expert

INT4:
4096 × 4096 × 0.5 Bytes = 8 MiB / Expert
```

忽略 Scale 和 Zero Point 的额外开销，128 个 Expert 的该投影权重可以从 4 GiB 压缩到 1 GiB。

由于所有 Expert 使用相同的量化位宽和矩阵形状，可以按照固定大小连续存储。

```text
Expert Weights Buffer

| Expert 0 | Expert 1 | Expert 2 | Expert 3 |
|  8 MiB   |  8 MiB   |  8 MiB   |  8 MiB   |
```

因此可以直接通过 Expert ID 计算权重地址。

```cpp
address = base_address + expert_id * expert_size;
```

源码：[moe.rs · MiraiM Weight Loading](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L183-L194)

#### MiraiS（Mixed Bit-width Experts）

MiraiS 使用 Trellis Quantization 对权重进行编码，并允许不同 Expert 使用不同的 `transition_bits`，从而实现不同的压缩码率。

由于不同 Expert 压缩后的权重大小可能不同，Uzu 将所有 Expert 的压缩权重连续存储，并为每个 Expert 维护一份 Metadata。

```cpp
struct ExpertMetadata {
    uint32_t byte_offset;
    uint32_t transition_bits;
};
```

- `byte_offset` 表示该 Expert 在压缩权重 Buffer 中的起始位置。
- `transition_bits` 表示该 Expert 使用的 Trellis 编码参数。

例如，假设三个 Expert 压缩后的权重大小分别为 4、6、8 MiB。

```text
Compressed Weights Buffer

0 MiB      4 MiB         10 MiB            18 MiB
  │          │              │                 │
  ▼          ▼              ▼                 ▼
  ┌──────────┬──────────────┬─────────────────┐
  │ Expert 0 │   Expert 1   │    Expert 2     │
  │  4 MiB   │    6 MiB     │     8 MiB       │
  └──────────┴──────────────┴─────────────────┘
```

对应的 Metadata 为：

```text
Expert 0 → offset = 0 MiB,  transition_bits = t0
Expert 1 → offset = 4 MiB,  transition_bits = t1
Expert 2 → offset = 10 MiB, transition_bits = t2
```

当 Router 选择 Expert 2 时，可以通过 Metadata 找到对应权重并使用相应的编码参数进行解码。

```cpp
metadata = expert_metadata[expert_id];

address = base_address + metadata.byte_offset;

decode(address, metadata.transition_bits);
```

注意，`transition_bits` 是 Trellis 的编码参数，不能直接等同于普通 INT 量化中的每个权重所占的 bit 数。

源码：[load_trellis_projection()](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L211-L271)

### 2. Memory Management

在当前 MoE 路径中，Uzu 加载完整的 Expert 权重，未发现类似 Sushi 的 Expert Cache 容量规划器。

#### KV Cache 的 Sparse Buffer

Uzu 在支持 Sparse Buffer 的设备上，可以先保留较大的虚拟地址范围，然后根据实际使用量映射物理内存。随着 Context Length 增长，再增加映射的内存。它同时支持 Sliding Window Attention 的 Ring Buffer。Sparse Buffer 解决的是 GPU 内存按需映射的问题。vLLM 的 PagedAttention 还涉及多个请求之间的 KV Block 分配、寻址和共享，两者不能直接画等号。

### 3. SSD Cache & Prefetch

Uzu 实现了基于 SSD 的 **N-gram Embedding Offloading**。由于 Embedding Table 可能非常大，而每次推理仅需要访问其中少量数据，因此可以将完整的 Embedding Table 存放在 SSD 上，按需读取对应的数据。

```mermaid
flowchart LR
    tokens["Input Tokens"] --> hash["N-gram Hash"]
    hash --> rows["Row IDs"]
    rows --> read[("Async SSD Read")]
    read --> mem["统一内存"]
    mem --> gpu["GPU 计算"]
```

#### SSD I/O Optimization

Uzu 主要采用以下三种优化方式。

- **Disable Read Ahead**：关闭操作系统的自动预读和文件缓存，减少随机访问带来的无效 I/O 和内存占用。
- **Parallel SSD Read**：使用包含 64 个 Worker 的独立 I/O 线程池，并发读取数据。
- **Prefetch Deduplication**：复用已经提交的预取任务，避免重复读取相同数据。

例如：

```text
Prefetch:    [A, B, C]
Actual:      [B, C, D]
New Read:    [D]
```

由于 B 和 C 已经提交读取，只需要额外读取 D。

源码：[file.rs](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/utils/file.rs#L34-L159) · [embedding_table_disk.rs](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/encodable_block/embedding_table_disk.rs#L99-L164)

#### 与 Sushi 和 Splash 的区别

|对比维度|Sushi / Splash|Uzu|
|---|---|---|
|SSD Offloading 对象|MoE Expert|N-gram Embedding|
|读取粒度|Expert|Embedding Row|
|Prefetch|支持|支持|
|长期缓存与淘汰|支持|当前路径未发现|
|I/O 与 Compute Overlap|支持|支持|

**Uzu 当前主要解决大规模 Embedding Table 的按需读取问题，其异步 I/O、预取去重和计算重叠机制也值得 SoloServe 的 Expert Streaming 借鉴。**

### 4. Prefill 阶段的 I/O Overlap

Uzu 将输入 Prompt 划分为多个 Chunk，在 GPU 计算当前 Chunk 的同时，异步从 SSD 预取下一个 Chunk 所需的 N-gram Embedding，从而隐藏 SSD I/O 延迟。

```mermaid
sequenceDiagram
    participant S as SSD
    participant G as GPU
    S->>G: 读取 Chunk 0 所需的行
    par 第一轮
        G->>G: 计算 Chunk 0
    and
        S->>S: 预读 Chunk 1
    end
    par 第二轮
        G->>G: 计算 Chunk 1
    and
        S->>S: 预读 Chunk 2
    end
    G->>G: 计算 Chunk 2
```

#### Dynamic Chunk Size

以下是作者在源码注释中给出的参考耗时，实际数值会随设备和工作负载变化。

|操作|每个 Token 的耗时|
|---|--:|
|GPU Prefill|125 μs|
|SSD Read|55 μs|

由于 GPU 计算耗时约为 SSD 读取耗时的 2.27 倍，Uzu 对长序列采用约 **2.2 倍递增的 Chunk Size**，并受到 Max Batch Size 的限制。

```text
256 Tokens → 563 Tokens → 1238 Tokens → ... → Max Batch Size
```

例如，当 GPU 计算 256 个 Token 时，SSD 可以提前读取约 563 个 Token 对应的 Embedding。

其核心目标是满足：

$$
T_{\mathrm{SSD}}(Chunk_{i+1}) \leq T_{\mathrm{GPU}}(Chunk_i)
$$

**通过动态调整 Chunk Size，使下一批数据的读取尽可能在当前批次的 GPU 计算结束前完成，减少 GPU 等待 SSD 的时间。**

### 5. Decode 阶段的 Predictive Prefetch（预测性预取）

在同时支持推测解码和 N-gram Embedding 的配置中，Uzu 将 **Speculative Decoding 与 SSD Prefetch** 结合起来，利用 Draft Model 预测未来可能生成的 Token，提前从 SSD 读取对应的 N-gram Embedding。

在 GPU 构建完整候选 Token Tree 的同时，SSD 可以并行执行预测性预取。

```mermaid
flowchart TD
    draft["Draft Model"] --> pred["预测 Token"]
    pred --> read[("SSD 预取候选行")]
    draft --> trie["GPU 构建候选树"]
    read --> reuse["复用已提交的读取任务"]
    trie --> reuse
    reuse --> fill["补读缺失行"]
    fill --> verify["Target Model Verify"]
```

当候选 Token Tree 构建完成后，将实际需要的数据与已经预取的数据进行比较，仅补读缺失部分。

例如：

```text
Predicted Rows: [A, B, C]
Actual Rows:    [B, C, D]
Additional Read:[D]
```

**核心思想是通过预测未来的数据需求，将 SSD 读取提前到 GPU 计算期间执行，从而隐藏 I/O Latency。**

源码：[stream.rs#L737-L806](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/engine/language_model/stream/stream.rs#L737-L806)

### 6. Metal Kernel 设计

Uzu 针对不同的计算规模实现了两套 MoE Kernel，通过 Runtime 动态选择执行路径。

|Kernel|执行方式|适用场景|优化目标|
|---|---|---|---|
|MoeMega|Persistent Kernel|Decode、小规模 Verification|降低延迟|
|MoeStaged|Multiple Kernels|大规模 Prefill|提高吞吐量|

#### Kernel Selection

根据硬件能力和当前处理的 Token 数量选择 Kernel。

```python
if supports_dynamic_caching and batch_dim <= 32:
    MoeMega()
else:
    MoeStaged()
```

这里的 `batch_dim` 表示当前处理的 Token 行数。

源码：[moe/mod.rs](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/backends/metal/kernel/moe/mod.rs#L114-L175)

#### MoeMega（Persistent Kernel）

Uzu 将 MoE Layer 中的多个计算阶段融合到一个 Persistent Kernel 中，让 GPU Threadgroups 持续执行不同的计算任务，减少 Kernel Launch、同步和中间 Tensor 的访存开销。

```text
Router → Top-K → Gate & Up → Activation → Down → Weighted Sum
```

其中一个值得关注的优化是 **Shared Expert Read Ahead**。

由于 Shared Expert 在 Router 计算完成之前就已经确定，因此可以利用空闲的 GPU Threadgroups 提前读取 Shared Expert 权重，甚至提前执行部分计算。

```mermaid
flowchart TD
    start["开始 MoE 计算"] --> router["Router 计算"]
    start --> ahead["Shared Expert Read Ahead"]
    ahead --> shared["Shared Expert 计算"]
    router --> routed["Routed Expert 计算"]
    shared --> sum["加权汇总"]
    routed --> sum
```

这里的 Prefetch 发生在 Unified Memory 和 System Cache 之间，与之前的 SSD Prefetch 属于不同层次的优化。

源码：[moe_mega.metal](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/backends/metal/kernel/moe/moe_mega.metal#L1421-L1622) · [read_ahead()](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/backends/metal/kernel/moe/moe_mega.metal#L884-L942)

#### MoeStaged（Dynamic Work Stealing）

当 Prefill 需要处理大量 Token 时，Uzu 将计算拆分为多个独立阶段，并在适合的情况下将路由到相同 Expert 的 Token 分组计算，提高权重复用率。

```text
Router → Top-K → Expert Grouping → Gate & Up → Down → Combine
```

由于不同 Expert 被激活的次数可能存在较大差异，容易产生负载不均衡（Routing Skew）。

例如，将每个 Expert 的任务拆分为最大 32 Tokens 的 Chunk。

```text
Expert 0: 128 Tokens → [32][32][32][32]
Expert 1: 12  Tokens → [12]
Expert 2: 56  Tokens → [32][24]
Expert 3: 4   Tokens → [4]
```

GPU Worker 通过共享任务队列动态领取计算任务，完成当前任务后可以继续处理其他 Expert 的任务，从而减少 GPU 空闲时间。

**这种 Dynamic Work Stealing 属于 Kernel 内部的任务调度，主要解决 MoE Expert 之间的计算负载不均衡问题。**

源码：[staged.rs](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/backends/metal/kernel/moe/staged.rs#L219-L343) · [moe_staged.metal](https://github.com/trymirai/uzu/blob/main/crates/uzu-engine/src/backends/metal/kernel/moe/moe_staged.metal#L484-L556)
