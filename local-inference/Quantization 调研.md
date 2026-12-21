# Summary

给定内存预算，怎么决定每个 Expert 分到多少 bit？位宽定下来之后，怎么用这些 bit 表示原始权重？

1. **Sushi** 开源了离线量化工具 Bento。以 Mistral 5 为例，Calibration 时根据路由权重和 Expert 的输出计算 Fisher Proxy，再看每多用一单位存储空间能减少多少误差，优先给收益高的 Expert 提升位宽。

   真正量化权重时，STQ 用校准时收集的激活值估计 Hessian，对权重和 Hessian 做相应的 Hadamard Transform。每个 Block 先用 Trellis Search 找到误差较小的编码，再由 LDLQ 根据变换后的 Hessian，把这个 Block 的量化误差补偿到后续 Block。最后把选出的编码打包成 Bitstream。

2. **Uzu** 这部分把 Mirai 不同模型的量化方法放在一起看。Qwen3.8-Flash-Next-S 的 small 实验版按 Routing Weight 给 Expert 分配位宽，Qwen4-35B-A3B-S 看的是整个量化模型的 KL。其他模型还有按矩阵、按一组层分配位宽的做法。

   位宽定下来之后，还得决定每个权重怎么取舍。d3-flash-M 用 YAQA 补偿舍入误差，Qwen3.5-9B-S 用 Fisher Sketch 给舍入误差加权。后面再用 Qwen4 的模型文件走一遍 Tail-biting Trellis 的解码过程。

# Sushi

Bento 是 Sushi 的离线量化工具，STQ（Sushi Trellis Quant）是它使用的量化算法。

Bento 已经开源了以下模块。

| 功能 | 源码 |
| --- | --- |
| Calibration | [calib.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/core/calib.zig) |
| Fisher Importance（通道级缩放） | [fisher.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/core/fisher.zig) |
| Bit-width Allocation | [mistral5_stq_plan.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/arch/mistral5_stq_plan.zig) |
| GPTQ | [gptq.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/codecs/gptq.zig) |
| STQ Quantization | [stq_tensor.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/codecs/stq_tensor.zig) |
| Trellis Search | [metal_search.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/codecs/metal_search.zig) |
| Weight Packing | [stq_driver.zig](https://github.com/beamivalice/sushi/blob/main/src/bento/pipeline/stq_driver.zig) |

以 Hy4-Flash 为例，Sushi 在 Hugging Face 上发布了两个量化模型。

- Hy4-Flash-Sushi-STQ-2.25bpw
- Hy4-Flash-Sushi-STQ-4bpw

其中，2.25 bpw 版本的每个 MoE 层都有 512 个 Routed Experts，实际的位宽分配如下。

| Bit-width | Expert 数量 | 占比（约） |
| --- | ---: | ---: |
| 2.5 bit | 154 | 30% |
| 2.25 bit | 204 | 40% |
| 2 bit | 154 | 30% |

下面结合源码，分三个部分讲讲 Sushi 如何量化权重。前两部分以 Mistral 5 的公开实现为例。从已发布的 Hy4-Flash 量化模型里可以看出每层的位宽分配，但仅凭这些分组还无法确定 Sushi 用了什么指标给 Expert 排序。

## 1. Sushi 如何判断 Expert 的重要性？

在真正量化权重之前，我们得先判断哪些 Expert 更重要，方便后面给它们分配位宽。

在 [mistral5_calib_capture.zig 第 104–112 行](https://github.com/beamivalice/sushi/blob/7f4faad875610e134bd33b6eb54e19e9c9caf4d7/src/mistral5/mistral5_calib_capture.zig#L104-L112) 中，计算 Fisher Proxy 的核心代码只有一行。

```zig
f.* += @as(f64, w) * w * energy;
```

从这行代码可以反推出计算公式。

$$
F_e=\sum_{t:\thinspace e\in\mathrm{TopK}(t)} r_{t,e}^{2}\lVert y_{t,e}\rVert_2^2
$$

也就是说，这个方法考虑了三个方面。

- **Router 给这个 Expert 分配的权重。** $r_{t,e}$ 是 Token $t$ 对 Expert $e$ 的路由权重。
- **Expert 实际输出的能量。** $y_{t,e}$ 是该 Expert 在加权合并前的输出， $\lVert y_{t,e}\rVert_2^2$ 是它的输出能量。
- **Expert 被激活的频率。** 每次选中 Expert $e$ 时，都会累加一项。 $F_e$ 是它在整个校准数据集上的累计重要性。

## 2. 如何在给定内存预算下分配 Bit-width？

知道了哪些 Expert 更重要之后，我们就可以在有限的内存预算下给它们分配位宽。

[mistral5_stq_plan.zig 第 330–397 行](https://github.com/beamivalice/sushi/blob/7f4faad875610e134bd33b6eb54e19e9c9caf4d7/src/bento/arch/mistral5_stq_plan.zig#L330-L397) 给出了下面的误差估计模型，其中 $b$ 是分配给 Expert 的平均位宽。

$$
D_e(b)\propto\sqrt{F_e}\cdot 2^{-2b}
$$

可以将位宽分配理解为一个带内存约束的优化问题。

$$
\min_{\lbrace b_e\rbrace}\sum_e D_e(b_e)
\qquad \text{s.t.}\quad
\sum_e M_e(b_e)\leq M_{\text{Budget}}
$$

Sushi 使用多选背包问题（Multiple-Choice Knapsack Problem，MCKP）的启发式算法。先给每个 Expert 分配初始位宽，再计算位宽从 $b$ 提升到 $b'$ 时，每多占用一单位存储空间能减少多少误差。简化后的计算公式为

$$
\text{Score}=\frac{D_e(b)-D_e(b')}{M_e(b')-M_e(b)}
$$

在预算允许的情况下，优先升级 Score 最高的 Expert。

![三个 Expert 初始都是 2 bit，候选升级按 Score 从高到低排序，预算够升级 3 次，最终 A 为 2.5 bit，B 为 2.25 bit，C 保持 2 bit。](pics/sushi-bit-allocation.svg)

图中省略了一个约束。实际分配初始位宽时，每层默认最多只有 30% 的 Expert 可以放在最低档，其余从更高一档开始。

## 3. 给定 Bit-width 后，Sushi 怎么真正量化权重？

解决了前两个问题之后，我们就可以走一遍 Sushi 的量化流程了。

Sushi 的 STQ 大致可以分成四个步骤。

![校准激活得到 Hessian，Hessian 和权重分别做 Hadamard 变换后进入 LDLQ。LDLQ 把量化目标交给 Trellis Search，再用返回的量化误差修正后续权重块。](pics/sushi-stq-overview.svg)

### Step 1. Calibration

首先，针对每个 Expert，收集实际路由到它的 Token 对应的激活值。

对于 `gate_proj` 和 `up_proj`，使用 Expert 的输入。对于 `down_proj`，需要先计算经过 SwiGLU 后的中间激活值。

然后，将收集到的激活值按行堆成矩阵 $X_e$，用 $H_e=X_e^\top X_e$ 估计该 Expert 对量化误差的敏感程度。具体推导见[附录：从输出重构损失推导 Hessian](#appendix)。

Hessian 能告诉我们什么呢？假设有两个输入维度，对应的 Hessian 为

$$
H=\begin{bmatrix}
1400 & 140 \\
140 & 14
\end{bmatrix}
$$

1. **对角线反映不同输入维度的敏感程度。** 假设两个权重分别产生相同大小的量化误差，第一个权重单独产生的输出平方误差是第二个的 100 倍。
2. **非对角线反映不同输入维度之间的关联。** 在这个例子中，校准样本的第一个输入维度始终是第二个的 10 倍。如果 $w_1$ 量化后减少了 0.1，就可以让 $w_2$ 增加 1 来补偿输出误差。这也是 LDLQ 和 GPTQ 能够利用 Hessian 进行误差补偿的原因。

### Step 2. Hadamard Transform

这一步是为了把特别大的权重值分散到更多维度中，降低离群值（Outlier）对低比特量化的影响。

归一化的 Hadamard Transform 本质上是一种正交变换（Orthogonal Transform）。它通过不同的加减组合，将原始向量中的信息混合到多个维度。这样一来，个别极大值对量化 Scale 的影响通常会减小。

为了和 Hessian 区分开，这里用 $R$ 表示归一化的 Hadamard 矩阵。由于 $R^\top R=I$，我们可以在原始计算中插入一个单位矩阵，再重新组合。

$$
Y=XW=X\underbrace{R^\top R}_{I}W=(XR^\top)(RW)
$$

也就是说，我们可以同时对输入和权重做对应的变换，量化前的计算结果保持不变。

Sushi 的 STQ 使用 **128 维 Hadamard Block（H128）**，沿权重矩阵的行和列分别做 Hadamard 变换，同时结合符号翻转和输入、输出通道的缩放。

### Step 3. LDLQ Error Feedback

沿用上面只考虑输入侧变换的写法，输入变成了 $X'=XR^\top$，对应的 Hessian 也要变换到同一个坐标系中。

$$
H'=(X')^\top X'=RHR^\top
$$

接下来，对**变换后**的 Hessian 做分块 LDL 分解。为方便说明，这里省略阻尼项。

$$
H'=(I+L)D(I+L)^\top
$$

再举一个只看两个权重的例子。假设分解得到的补偿系数为 $L_{21}=0.9$。先量化第二个权重，得到误差 $e_2=w_2-\hat w_2$。然后用这个系数将误差补偿给第一个权重，把它的量化目标调整为 $w_1+0.9e_2$，再对这个值进行量化。

![先把 0.70 量化为 0.50，得到误差 0.20，乘以系数 0.9 后加到第一个权重上，新的量化目标为 0.78，再量化为 1.00。](pics/sushi-ldlq-feedback.svg)

总结一下，Hadamard 决定我们在哪个坐标系下量化，Calibration 提供计算误差补偿系数所需的输入统计量，LDLQ 则负责在逐块量化的过程中执行补偿。

### Step 4. Trellis Quantization

上一步讲到先量化第二个权重，再量化第一个权重。这里就展开讲讲，LDLQ 具体是怎么量化每个权重块的。

Sushi 使用自己的 Trellis Quantization 算法（STQ）对权重进行压缩，通过 Sliding Window 复用相邻权重的编码信息，并利用 Trellis Search 寻找整体量化误差较小的二进制编码序列。

**Computed Codebook（计算生成码本）**

以 Hy4-Flash 为例，Sushi 的 PAIR1 使用一个 16-bit 的 Sliding Window，通过固定的解码函数将窗口中的二进制编码转换为两个浮点权重。

```text
16-bit Window → Decode Function → (Weight 0, Weight 1)
```

由于解码函数可以通过数学运算直接生成对应的权重，因此无需显式存储完整的 Codebook。模型主要存储压缩后的 Bitstream 和 Scale 等辅助参数，推理时由 GPU Kernel 实时解码并参与计算。

**Sliding Window**

虽然每次解码两个权重需要用到 16 bit，但相邻窗口之间存在大量重叠，因此可以复用之前的编码信息。

以 2-bit 量化为例。

![四个 16-bit 窗口依次右移 4 bit，每个窗口沿用前面的 12 bit，新增 4 bit，解码出两个权重。](pics/sushi-sliding-window.svg)

每次复用 12 bit，只需新增 4 bit 就可以解码两个权重，因此平均位宽为

$$
\frac{4\text{ bits}}{2\text{ weights}}=2\text{ bpw}
$$

通过调整每次窗口移动的距离，可以支持不同的量化位宽，包括非整数位宽。

| 平均位宽 | 窗口大小（bit） | 每次新增的 bit 数 | 每次解码的权重数 |
| --- | ---: | ---: | ---: |
| 2 bpw | 16 | 4 | 2 |
| 2.25 bpw | 16 | 4、5 交替 | 2 |
| 2.5 bpw | 16 | 5 | 2 |
| 3 bpw | 16 | 6 | 2 |
| 4 bpw | 16 | 8 | 2 |

此外，Sushi 使用 Tail-biting Trellis 将编码序列首尾连接，避免额外存储初始窗口状态。

**Trellis Search（编码路径搜索）**

在离线量化阶段，需要确定每次 Sliding Window 新增的二进制编码，使解码后的权重尽可能接近量化目标。假设当前需要量化两个权重。

```text
Target Weights = [0.87, 1.87]
Current Window = [1011 0010 1101 ????]
```

当允许新增 4 bit 时，共有 $2^4=16$ 种候选编码，可以分别计算对应的重建误差。

$$
\text{Error}=(w_0-\hat w_0)^2+(w_1-\hat w_1)^2
$$

由于相邻窗口存在重叠，当前编码的选择也会影响后续权重能够使用的编码空间。

以 2.25 bpw 为例，假设有下面几条候选路径。图中的误差为示意值。

![Greedy 第一步选误差更小的 1010，累计误差最低只能到 0.16；先选 0110 再选 11001，累计误差为 0.04。](pics/sushi-trellis-paths.svg)

如果采用 Greedy Search，第一步会选择 `1010`。但从整体来看，先选择 `0110`，再选择 `11001`，可以获得更低的累计误差。

因此，Sushi 使用类似 **Viterbi 算法**的动态规划方法，保留各个状态对应的最低累计误差，并通过回溯得到低误差的编码路径。

```text
Target Weights → Candidate Codes → Trellis Search → Selected Path → Packed Bitstream
```

搜索过程在离线量化阶段完成，实际推理时只需要执行解码操作。

源码见 [PAIR1 Trellis Search](https://github.com/beamivalice/sushi/blob/7f4faad875610e134bd33b6eb54e19e9c9caf4d7/src/bento/codecs/pair_search.zig#L119-L170)。

| 核心机制 | 作用 |
| --- | --- |
| Computed Codebook | 通过数学函数生成权重，减少码本存储开销 |
| Sliding Window | 复用相邻编码信息，支持极低位宽和非整数位宽量化 |
| Trellis Search | 联合优化多个权重的编码选择，降低累计量化误差 |
| Tail-biting | 首尾循环复用编码，避免额外存储初始状态 |

# Uzu

Mirai 在不同模型上试过哪些量化方法？怎么分配位宽，怎么量化权重，量化后还训练哪些参数？下面按这几个问题分别看。讲到具体怎么解码时，主要用 [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 的模型文件。

| 模型 | Qwen4-35B-A3B-S |
| --- | --- |
| MoE 层数 | 40 |
| 每层 Routed Experts 数量 | 256 |
| 每个 Token 在每层选中的 Routed Experts 数量 | 8 |
| 权重量化方式 | Tail-biting Trellis Quantization |
| Hadamard Block | H128 |

先把公开的模型卡、Lalamo 的量化代码和 Uzu 的推理代码对照起来看。表里也列了量化器支持的可选方法。具体到 Qwen4-35B-A3B-S，Mirai 还没有公开完整的离线量化 Pipeline。

| 模块 | 不同模型怎么做 | 源码或依据 |
| --- | --- | --- |
| Calibration | 统计路由权重、从 Teacher 采样估计 Fisher，或者直接对所有候选答案计算 Fisher。 | [Qwen3.8 small](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental)、[d3-flash-M](https://huggingface.co/trymirai/d3-flash-M)、[d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) |
| 敏感度评估 | Qwen3.8 small 看 Routing Weight。用 KL 的版本里，有的看下一个 Token，有的看候选答案的分布。 | [Qwen4-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)、[d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) |
| 位宽分配 | 可以按 Expert、矩阵或一组层分配，也可以按层调整预算。 | [Inkling-S](https://huggingface.co/trymirai/Inkling-2-Mini-S)、[Qwen3.5-S](https://huggingface.co/trymirai/Qwen3.5-9B-S)、[Muse-Glimmer-S](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) |
| Incoherence Transform | 分块 Hadamard 或 Kronecker 随机旋转。 | [Hadamard](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L191-L215)、[Kronecker](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L328-L349) |
| 舍入和误差补偿 | 最近邻舍入（RTN）、Fisher 加权舍入、YAQA。Lalamo 还支持对量化残差单独做低秩近似。 | [yaqa.py](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L105-L156)、[hybrid.py](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/hybrid.py#L76-L94) |
| 权重格式 | 分组整数、MLX、NVFP4、D4 Lattice、Trellis 等。同一个模型可以混用。 | [Lalamo 的格式定义](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/__init__.py#L1-L23) |
| Mixed Bit-width Expert 加载 | Uzu 分别加载 Gate + Up 和 Down，支持 Mirai-M、Mirai-S 和 NVFP4。 | [moe.rs](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L176-L259)、[两个 Projection](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L287-L301) |
| Trellis 编码搜索 | QTIP 公开了 Viterbi 搜索。Mirai 公开了多种编码格式，暂时没有找到对应的完整搜索代码。 | [QTIP](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L204-L290)、[Lalamo](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L97-L108) |
| Trellis 解码 | 有的按行存初始状态，有的每隔一段重新开始，Tail-biting 则复用末尾的 bit。 | [QTIP Gaussian](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L54-L95)、[CPU](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/cpu/kernel/trellis_tail_biting.rs#L9-L105)、[Metal](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/metal/kernel/common/trellis_tail_biting.h#L30-L63) |
| 量化后训练 | 有的只做 PTQ，有的只调 Scale，也有的会更新权重、Norm 或输出层。 | [Mirai 的量化方法](https://trymirai.com/blog/quantization)、[Qwen3.8-27B-XS](https://huggingface.co/trymirai/Qwen3.8-27B-XS) |

## 1. Uzu 如何判断 Expert 的重要性？

**Routing Weight**

[Qwen3.8-Flash-Next-S-small-experimental](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/README.md) 用了 2800 万个 Token 做 Calibration，根据每个 Expert 分到的 Routing Weight 占比来分配位宽。

用 $r_{t,e}$ 表示 Token $t$ 对 Expert $e$ 的路由权重，没选中时记为 0。按照模型卡的描述，同一层里 Expert $e$ 的 Routing Weight 占比可以写成

$$
I_e=\frac{\sum_t r_{t,e}}{\sum_t\sum_j r_{t,j}}
$$

把每个 Expert 在校准数据集上分到的路由权重累加起来，再除以这一层所有 Routed Experts 的路由权重之和。即使两个 Expert 被选中的次数一样，分到的路由权重占比也可能不同。

前面 Sushi 在 Mistral 5 上计算 Fisher Proxy 时，还考虑了 Expert 实际输出的能量。这里统计的只是 Router 分给每个 Expert 的权重。

同一个 Expert 的 Gate + Up 和 Down 可以分到不同的位宽，范围是 1.5 到 5 bit。模型卡没有说明怎么把这个占比换算成两个 Projection 各自的位宽。

**KL Divergence**

到了 [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)，Mirai Small 2.0 根据在完整量化模型上测得的 KL Divergence，决定每个 Expert 的位宽。

假设 $P$ 和 $Q$ 分别是 BF16 原始模型和量化模型对下一个 Token 的预测分布，可以用 KL Divergence 衡量这两个分布的差异。

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_i P(i)\log\frac{P(i)}{Q(i)}
$$

这两个版本的区别在于，Qwen3.8 看的是 Router 给每个 Expert 分了多少权重，Qwen4 看的是量化后模型对下一个 Token 的预测分布变了多少。Qwen4 做推理时仍然要经过 Router，但模型卡没有说明分配位宽时是否也单独统计了 Routing Weight。

Qwen4-35B-A3B-S 在 romakl 的 20 段对话上测得的 KL 为 0.1086，和 BF16 原始模型的 Top-1 一致率为 90.5%。这是整个模型的评测结果。具体到单个 Expert，怎么测出不同位宽对 KL 的影响，模型卡里没有展开。

**同样用 KL，具体是在给谁分配位宽？**

| 模型 | 分配粒度 | 怎么衡量 |
| --- | --- | --- |
| [Qwen3.5-2B-S](https://huggingface.co/trymirai/Qwen3.5-2B-S)、[4B-S](https://huggingface.co/trymirai/Qwen3.5-4B-S)、[9B-S](https://huggingface.co/trymirai/Qwen3.5-9B-S) | 每个矩阵 | 对不同位宽做 KL 消融实验。 |
| [Qwen3.8-27B-S](https://huggingface.co/trymirai/Qwen3.8-27B-S) | 每个矩阵 | 根据实测 KL 选择位宽。 |
| [Inkling-2-Mini-S](https://huggingface.co/trymirai/Inkling-2-Mini-S)、[Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) | 每个 Expert | Qwen4 还明确提到在完整的量化模型里测 KL。 |
| [Muse-Glimmer-1.5-30B-S](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) | 一组层 | 根据实测 KL 给整组层选位宽。 |
| [d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) | 每个矩阵 | 比较候选答案的概率分布。通用评测和对推理任务加权的评测各占一半。 |

d3-flash-S 还给出了这次分配的结果。输入 Embedding 用 2-bit D4 Lattice，省下来的空间给了中间几层的 MLP。

## 2. 如何在给定内存预算下分配 Bit-width？

**Qwen3.8-Flash-Next-S 怎么给不同层分预算？**

[原版 v11p](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-experimental) 的 Routed Experts 平均为 2.4 bpw。[small 版](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental) 把平均位宽降到 1.85 bpw，层间预算的调整幅度也从 0.3 bpw 缩小到 0.15 bpw。下面是 small 版的分配。

| 层号 | 相对每层基础预算的调整 |
| --- | ---: |
| 0–11、24–35 | 不变 |
| 12–23 | 每个 Expert 权重多分 0.15 bit |
| 36–47 | 每个 Expert 权重少分 0.15 bit |

这里有两个不同的分配问题。层间预算决定这一层总共能用多少 bit，层内再根据 Routing Weight 给不同 Expert 分配位宽。表里的 0.15 bit 是预算的变化。实际分下来，Gate + Up 平均 1.73 bpw，Down 平均 2.03 bpw。Attention、DeltaNet、Shared Expert 和 LM Head 用 5 bit，Token Embedding 用 4 bit。

**如果限制的是整个权重文件的大小呢？**

[Qwen3.8-27B-S-6GiB](https://huggingface.co/trymirai/Qwen3.8-27B-S-6GiB) 要把权重文件控制在 6 GiB 以内。每个矩阵可以选每 4 个权重新增 6、7 或 8 bit，对应 1.5、1.75 或 2 bpw，初始状态和 Scale 另算。[27B-XS](https://huggingface.co/trymirai/Qwen3.8-27B-XS) 用了同样的三个档位。两个版本都提到按实测代价选档，但没有给出代价函数。它们的输出层也不同，6 GiB 版是 3 bit，XS 版是 4 bit。

**再看 Qwen4-35B-A3B-S。**

目前并没用明确的确定的算法发现，下面记录的只是一些注意到的现象

每个 Expert 最后分到了多少 bit？可以直接看 [Qwen4-35B-A3B-S 的模型文件](https://huggingface.co/trymirai/Qwen4-35B-A3B-S/tree/42cf100570e3d441ae929d049b3061fcb7f9e9bd)里的 Metadata。

Gate 和 Up 合并在 `up_projection` 里，Down 单独存放。两个 Projection 各有一个长度为 256 的 `bits_per_weight` 数组，相同下标对应同一个 Expert。

源码见 [moe.rs 第 202–235 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L202-L235) 和 [第 287–301 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L287-L301)。

**先看同一个 Expert 的 Gate + Up 和 Down。**

10,240 个 Expert 的位宽分布如下。

| Bit-width | Gate + Up 的 Expert 数量 | Down 的 Expert 数量 |
| --- | ---: | ---: |
| 2 bit | 7,272 | 2,990 |
| 2.5 bit | 2,460 | 4,779 |
| 3 bit | 412 | 1,916 |
| 3.5 bit | 90 | 515 |
| 4 bit | 6 | 38 |
| 5 bit | 0 | 2 |
| **平均位宽** | **2.175 bpw** | **2.504 bpw** |

![Gate + Up 有 71% 的 Expert 是 2 bit，24% 是 2.5 bit；Down 有 29% 是 2 bit，47% 是 2.5 bit，19% 是 3 bit。](pics/uzu-bit-distribution.svg)

有 5,994 个 Expert 的 Down 位宽更高，4,216 个两边相同。Gate + Up 位宽更高的只有 30 个，**这 30 个全部集中在第 36 层**（层号从 0 开始）。

![Gate + Up 与 Down 的位宽组合矩阵。5,994 个 Expert 的 Down 更高，4,216 个两边相同，30 个的 Gate + Up 更高且全部在第 36 层。](pics/uzu-bit-pairs.svg)

**再看同一层里不同 Expert 之间的关系。**

在同一层里，Gate + Up 位宽更高的 Expert，Down 位宽会不会反而更低？

把每层的 256 个 Expert 两两比较，40 层一共比较了 1,305,600 对，没有发现一次这样的情况。仅凭这一点还不能确定两个 Projection 是否共用了同一份 Expert 重要性排名。

![第 20 层的位宽组合排成一条阶梯，从一个组合到另一个组合只会往右或往上，不会出现一个位宽升高、另一个降低。](pics/uzu-bit-order.svg)

**最后看不同层之间的位宽分配。**

![Qwen4-35B-A3B-S 的 40 层 Routed Experts 位宽，蓝线为 Gate + Up，橙线为 Down，黑线为按参数量加权后的平均值。](pics/uzu-qwen4-35b-a3b-s-layers.svg)

蓝线和橙线分别是 Gate + Up 和 Down 的平均位宽，黑线是按参数量加权后的结果。第 0 层有 247 个 Expert 的两个 Projection 都用了 2 bit，整层的 Routed Experts 平均为 2.006 bpw。到了第 20 层，最常见的组合是 Gate + Up 用 2.5 bit、Down 用 3 bit，共有 157 个 Expert，整层平均为 2.773 bpw。

为什么要加权？Gate 和 Up 合并后的参数量是 Down 的两倍，所以全部 Routed Experts 的平均位宽为

$$
\mathrm{BPW}=\frac{2\times 2.1747+2.5039}{3}\approx 2.2844
$$

Routed Experts 的 Trellis Codes 占 9.198 GB。加上每行的 Scale 和 Hadamard 变换用到的符号位，一共占 9.268 GB，折合 **2.302 bpw**。

**Lalamo 里能不能直接看到分配位宽用的误差估计？**

[IntSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L259-L275) 和 [MLXSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/mlx.py#L176-L185) 都有 `rate` 和 `distortion`。前者估计每个权重占多少 bit，后者根据位宽、分组大小和标准正态分布的取值范围估计舍入误差。[Microfloat 和 Lloyd-Max](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/data/estimate_distortion.py#L80-L106) 还有另一种做法，生成一批正态分布的权重，实际压缩再解码，统计平均平方误差。

这能比较不同量化格式本身的误差。同一组参数应用在两个不同的 Expert 上，估计值可以完全一样。要知道哪个 Expert 降一档对模型输出影响更大，还需要额外的敏感度信息。

## 3. 给定 Bit-width 后，Uzu 怎么真正量化权重？

先看能从代码里连起来的一条路径。[Lalamo 的 HybridSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/hybrid.py#L60-L95) 在启用旋转时先对权重做变换。如果传入了校准得到的输入、输出侧统计量，也要把它们变换到相同的坐标系，再交给具体的量化器。

比如选用 [IntSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L277-L303) 并传入这些统计量，代码会先调用 YAQA 做误差补偿，再把结果存成分组整数。换成 [QTIP Gaussian](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L97-L108)，这里就只能加载已有的量化参数了。下面的 Part 只表示讲解顺序。Mirai 怎么把这些方法串成 Qwen4 的离线量化 Pipeline，还需要进一步调研。

### Part 1. Calibration 和 Incoherence Transform

**Calibration 收集什么？**

前面 Qwen3.8 small 统计路由权重，是为了决定给谁多分几个 bit。位宽确定后，还要知道哪些方向的舍入误差对输出影响更大。同样是 d3-flash，Mirai 给出了两种估计 Fisher 的方法。

- [d3-flash-M](https://huggingface.co/trymirai/d3-flash-M) 用 3,072 条决策样本。从冻结的 Teacher 按温度 1 采样答案，每条样本只在决策位置计算损失，梯度沿整个输入上下文回传。
- [d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) 的候选答案很少，可以枚举所有选项。对每个选项算梯度，再按模型给这个选项的概率加权，得到决策分布的 Fisher，并为每个矩阵估计输入、输出两侧的敏感度。

假设 $p_i$ 是模型选第 $i$ 个答案的概率，$g_i=\nabla_W\log p_i$，把梯度展开成向量。对一条输入，这两种做法的关系可以写成

$$
F=\sum_i p_i g_i g_i^\top,\qquad
\hat F=g_y g_y^\top,\quad y\sim p
$$

左边把所有选项都算一遍，右边采样一个选项来估计。实际计算时可以只保存两侧的因子。

[Qwen3.5-9B-S](https://huggingface.co/trymirai/Qwen3.5-9B-S) 还提到用模型自身输出分布的 Fisher Sketch 给舍入误差加权。这里的 Fisher 用来决定权重往哪个方向舍入，前面 Sushi 的 Fisher Proxy 则把一个 Expert 的重要性归纳成一个分数，用来分配位宽。

**Hadamard Transform**

Qwen4-35B-A3B-S 在输入和输出两个方向做 128 维的 Hadamard Transform，配合随机符号翻转，降低 Outlier 对量化的影响。

在模型文件里可以找到 `input_signs` 和 `output_signs`。看 [moe.rs 第 334–354 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L334-L354) 可以发现，同一层的 Routed Experts 在 Gate + Up 的输入侧共用一组符号，因此同一个 Token 路由到多个 Expert 时，这一步变换的结果可以复用。

[Lalamo](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L191-L215) 里还能看到，做 Hadamard Transform 时，除了权重，输入侧和输出侧的统计量也要做相应的变换。否则后面补偿误差时，权重的第 $i$ 维和统计量的第 $i$ 维已经对不上了。

**Kronecker Rotation**

[Qwen3.8-Flash-Next-S 的格式说明](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/FORMAT.md) 给了一个具体的例子。Gate + Up 的输入维度是 $2560=512\times5$，可以把一个 512 维的 Hadamard 矩阵和一个 5 维的正交矩阵组合起来。

$$
R=H_{512}\otimes Q_5,\qquad x'=R(s\odot x)
$$

$s$ 是随机符号。计算时把输入排成 $512\times5$，沿两个方向分别做变换，就不用存一个 $2560\times2560$ 的旋转矩阵。Down 的输入维度是 $640=128\times5$，对应的就是 $H_{128}\otimes Q_5$。同一份输入的旋转结果可以给多个矩阵复用。源码见 [KroneckerProcessor](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L328-L349)。

### Part 2. RTN 和 YAQA 怎么决定权重往哪边舍入？

**Round-to-Nearest（RTN）**

固定好 Scale 和 Zero Point 后，RTN 把每个权重舍入到离它最近的可表示值。这样单个权重的绝对误差最小，但多个权重的误差传到模型输出时，可能互相抵消，也可能叠加。

**YAQA Error Feedback**

[YAQA 论文](https://arxiv.org/abs/2505.22988) 考虑了两个问题。某个输入维度的误差会被放大多少？这一层的输出发生变化后，后面的层又会把变化放大多少？

用 $W$ 表示待量化的权重（行对应输出，列对应输入），$\hat W$ 表示量化后再解码的权重，$E=W-\hat W$。在 [Lalamo 的实现](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L105-L156) 里，输入侧和输出侧都有统计量时，加权误差可以写成

$$
D=\operatorname{tr}(E^\top F_{\rm out} E F_{\rm in})
$$

$F_{\rm in}$ 描述输入维度之间的关系，$F_{\rm out}$ 描述输出维度之间的关系。只有输入侧时，令 $F_{\rm out}=I$，再取 $F_{\rm in}=X^\top X$，就回到了前面 Sushi 里讲的输出重构误差。

**具体怎么补偿？**

把两侧的矩阵分别做[分块 LDL 分解](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/block_ldl.py#L22-L56)，去掉单位对角块，输入侧得到下三角矩阵 $L$，输出侧转置后得到上三角矩阵 $U$。对照 [calculate_adjustment](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L128-L142)，先用原始权重做一次量化得到 $E$。Fixpoint 版本下一轮送去量化的权重为

$$
W_{\rm target}=W+\underbrace{EL}_{\text{输入侧}}+\underbrace{UE}_{\text{输出侧}}+\underbrace{UEL}_{\text{两侧共同作用}}
$$

只传输入侧的统计量，就只加 $EL$。只传输出侧，就只加 $UE$。两侧都传，三个补偿项都会用到。拿这个目标重新量化，再用原始权重减去这次的解码结果，就得到了下一轮的 $E$。

Lalamo 里有两种执行方式。下表中的量化器在传入校准得到的 `preconditioner` 时才调用 YAQA。

| 实现 | 误差怎么传递 | 哪些量化器会调用 |
| --- | --- | --- |
| [Blockwise](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L280-L385) | 从右下角开始，按反对角线处理 Block。同一条反对角线上的 Block 可以并行，后面的 Block 用已量化部分的残差修正目标。 | [Int](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L277-L293)、[Lloyd-Max](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lloyd_max.py#L422-L441) |
| [Fixpoint](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L158-L223) | 先把整块权重量化一次，再用上一轮的残差修正原始权重，重新量化。代码会检查收敛、两轮间的循环，并记录加权误差最小的结果。 | [MLX](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/mlx.py#L187-L207)、[Microfloat](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/microfloat.py#L260-L280) |

**哪些模型明确用了 YAQA？**

- [Mirai 最初发布的 Qwen3.5 0.8B、2B、4B 的 M/L 版本](https://trymirai.com/blog/quantization) 用校准数据估计 Fisher，PTQ 用加了数值稳定性处理的 YAQA。
- [d3-flash-M](https://huggingface.co/trymirai/d3-flash-M) 的 Transformer 矩阵用 YAQA，输入 Embedding 和决策头用 RTN。两组实验都是 INT4、Group Size 64，在相同的 5,500 条 CLINC150+OOS 样本上，平均 Teacher KL 从 RTN 的 0.07883 降到 0.00938。这个版本没有再做蒸馏。
- [Qwen3.5-9B-Ambient](https://huggingface.co/trymirai/Qwen3.5-9B-Ambient) 明确提到视觉编码器用了 YAQA，目标格式是对称 INT8。这个说明只覆盖视觉编码器。

Qwen4-35B-A3B-S 的模型卡没有交代舍入时用了哪种补偿方法。仅凭 Trellis 解码代码，还无法判断它是否用了 YAQA 或 LDLQ。

**量化完还可以怎么处理残差？**

[HybridSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/hybrid.py#L76-L94) 还留了一条可选路径。把原始权重减去解码后的权重，得到残差，再交给 Adapter 压缩。选用 [LowRankSpec](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/low_rank.py#L58-L92) 时，用截断 SVD 保留其中几个主要方向。这样要额外存两个小矩阵，和 YAQA 在舍入前修正目标的做法不同。

### Part 3. 同样的 Bit-width，权重怎么存？

**分组量化**

把一行权重分成多个 Group，每组共用一份 Scale。G32 和 G64 分别代表每 32 个和每 64 个权重一组。用 $q$ 表示编码，$s$ 表示 Scale，下面几种格式还原权重的方式不同。

| 格式 | 怎么还原权重 | 用在哪些模型里 |
| --- | --- | --- |
| 对称 INT8 | 把 $q$ 看成有符号整数，$\hat w=sq$。 | Mirai-L 的主要权重。 |
| 非对称 INT4 | 每组再存一个整数 Zero Point，$\hat w=s(q-z)$。 | 多数 Mirai-M 的主要权重。 |
| MLX Affine | 每组存 Scale 和 Bias，$\hat w=sq+b$。 | [Qwen3.5-9B-Dash](https://huggingface.co/trymirai/Qwen3.5-9B-Dash) 的主体投影用 2 bit，配合 H128。DFlash 和 Weaver 的投影用 2 bit、G128 和 H32。 |
| NVFP4 | 4 个 bit 表示一个非均匀分布的浮点值，再乘上分组和全局的 Scale。 | [Inkling-2-Mini-M](https://huggingface.co/trymirai/Inkling-2-Mini-M) 混用 NVFP4 和 INT4，Attention 用 INT8。 |

源码见 [Int](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L53-L126)、[MLX](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/mlx.py#L52-L94) 和 [Microfloat](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/microfloat.py#L54-L106)。Lalamo 还支持 MXFP4 和 [Lloyd-Max](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lloyd_max.py#L69-L87)。Lloyd-Max 用编码去查预先生成的非均匀码本，码本随位宽和 Group Size 等参数变化。

**同一系列的 M 和 L 怎么选 Group Size？**

下表里 M 都用非对称 INT4，L 都用对称 INT8，Scale 都是 BF16。模型名可以直接点开看各自的模型卡。

| 系列 | Mirai-M | Mirai-L | Group Size |
| --- | --- | --- | --- |
| Qwen3.5 | [0.8B](https://huggingface.co/trymirai/Qwen3.5-0.8B-M)、[2B](https://huggingface.co/trymirai/Qwen3.5-2B-M)、[4B](https://huggingface.co/trymirai/Qwen3.5-4B-M) | [0.8B](https://huggingface.co/trymirai/Qwen3.5-0.8B-L)、[2B](https://huggingface.co/trymirai/Qwen3.5-2B-L)、[4B](https://huggingface.co/trymirai/Qwen3.5-4B-L) | 32 |
| Qwen3.6 | [27B](https://huggingface.co/trymirai/Qwen3.6-27B-M) | [27B](https://huggingface.co/trymirai/Qwen3.6-27B-L) | 64 |
| Qwen3.8 | [27B](https://huggingface.co/trymirai/Qwen3.8-27B-M) | [27B](https://huggingface.co/trymirai/Qwen3.8-27B-L) | 64 |
| Muse-Glimmer | [30B](https://huggingface.co/trymirai/Muse-Glimmer-30B-M) | [30B](https://huggingface.co/trymirai/Muse-Glimmer-30B-L) | 64 |
| LFM2.5 | [230M](https://huggingface.co/trymirai/LFM2.5-230M-M)、[350M](https://huggingface.co/trymirai/LFM2.5-350M-M)、[1.2B-Instruct](https://huggingface.co/trymirai/LFM2.5-1.2B-Instruct-M)、[1.2B-Thinking](https://huggingface.co/trymirai/LFM2.5-1.2B-Thinking-M)、[2.6B](https://huggingface.co/trymirai/LFM2.5-2.6B-M) | [230M](https://huggingface.co/trymirai/LFM2.5-230M-L)、[350M](https://huggingface.co/trymirai/LFM2.5-350M-L)、[1.2B-Instruct](https://huggingface.co/trymirai/LFM2.5-1.2B-Instruct-L)、[1.2B-Thinking](https://huggingface.co/trymirai/LFM2.5-1.2B-Thinking-L)、[2.6B](https://huggingface.co/trymirai/LFM2.5-2.6B-L) | 64 |

同样是 INT4，分组越小，需要存的 Scale 和 Zero Point 就越多。只算每组 16-bit Scale 和 4-bit Zero Point，G32 平均每个权重占 $4+20/32=4.625$ bit，G64 是 $4+20/64=4.3125$ bit。分组小的好处是每组可以单独适应更小范围内的权重。

[Qwen3.5-9B-L](https://huggingface.co/trymirai/Qwen3.5-9B-L) 主模型也是 G64 的 INT8，随模型一起发布的 DFlash 和 [Weaver](https://huggingface.co/trymirai/weaver) 投影却只用了 2 bit。9B 的 M 版也有好几种位宽。

**同一个模型里哪些权重要多给几个 bit？**

- [Qwen4-35B-A3B-M](https://huggingface.co/trymirai/Qwen4-35B-A3B-M) 主要用 INT4，DeltaNet 的输入、输出投影用对称 INT8，视觉投影用 Hybrid INT8，Router 和 Shared Expert 的 Gate 保留 BF16。
- [Qwen3.5-9B-M](https://huggingface.co/trymirai/Qwen3.5-9B-M) 和 [Dash](https://huggingface.co/trymirai/Qwen3.5-9B-Dash) 都把 Attention 的 K、V 对应的权重行存成 INT8。每张词表里有 2,496 行用 INT8，剩下 245,824 行分别用 INT4 和 2 bit。词表和 Tokenizer 一起重排，让相同位宽的行连续存放。
- [Muse-Glimmer-1.5-30B-S](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) 给高频 Token 的 Embedding 和输出层分 4 bit，其余 Embedding 用 2-bit D4 Lattice。[D4 的解码代码](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lattice.py#L101-L114) 用一个字节查出 4 个值，所以编码平均占 2 bpw，再乘上每行和每组的 Scale。
- [Qwen3.8-Flash-Next-S](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-experimental) 还单独给 n-gram Embedding 提供了 FP8 和 INT4 两个版本。INT4 版每行 160 个权重共用一个 Scale，两个版本的 Trellis 权重相同。[Qwen4-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 也把 n-gram Embedding 按行存成 4 bit。

[Lalamo 的 I3S4](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/i3_s4.py#L89-L96) 还展示了怎么压缩 Scale。每个权重用 3 bit，解码为 $2q-7$。每 64 个权重再用一个 4-bit 索引查表，查到的系数乘上 Row Scale，得到这组权重的 Scale。仅凭模型卡里写了 3 bit，还不能确定某个输出层就用了 I3S4。

**Uzu 怎么加载不同格式的 Expert？**

看 [moe.rs](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L176-L259)，三条路径读的 Tensor 不一样。

| 格式 | 加载时要读什么 |
| --- | --- |
| Mirai-M | 读取打包的 INT4 权重、BF16 Scale 和打包的 Zero Point。 |
| Mirai-S 2.0 | 按 Expert 读取位宽和 Code Scale，算出编码占多少个 32-bit Word，再加载 Codes 和 FP16 Row Scale。 |
| NVFP4 | 两个权重放在一个字节里，每 16 个权重共用一个 FP8 Scale，每个 Expert 还有一个 FP32 Global Scale。 |

还有一个单独的例子。[parakeet-ultra-M](https://huggingface.co/trymirai/parakeet-ultra-M) 的语音编码器沿用了上游已经用 Gram-GPTQ 量化好的 4-bit 权重，Mirai 把它重新打包成 MLX 格式。这里能确认的是权重来源和打包方式。

上面讲的是权重。[Uzu 的推测解码文章](https://trymirai.com/blog/speculative-decoding-in-uzu) 还介绍了 M5 上的动态 INT8 激活量化。推理时先对激活做分块 Hadamard Transform，再根据当前激活量化。这里的 8 bit 指激活精度，和模型文件里每个权重占几 bit 是两个问题。

### Part 4. Trellis Quantization

**第一个窗口的 bit 从哪里来？**

| 编码方式 | 初始状态怎么存 | 对应实现 |
| --- | --- | --- |
| 按行连续编码 | 每行先写 16 bit，后面每步移入 $T$ bit，解码 2 个权重。下一行重新开始。 | [Qwen3.8-Flash-Next-S small](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/FORMAT.md) |
| 按 Block 重启 | 以 V4 restart-64 为例，每 64 个权重为一组，每组单独存 16-bit 初始状态，每步解码 4 个权重。 | [d3-flash-S](https://huggingface.co/trymirai/d3-flash-S)、[Flint-S](https://huggingface.co/trymirai/Flint-S) |
| Tail-biting | 每个 Tile 首尾相接，第一个窗口缺的 bit 从末尾取，不用另外存初始状态。 | [Qwen4-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)、[Muse-Glimmer-1.5-S](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) |

这也解释了为什么每步新增 8 bit、解码 4 个权重，实际占用可能超过 2 bpw。看 [Lalamo 的 code_bytes](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L54-L81)，当 $T=8$ 时，V4 restart-64 一共走 16 步，第一步存 16 bit，剩下 15 步各存 8 bit。还没算对齐和 Scale，就已经是 $(16+15\times8)/64=2.125$ bpw。

[d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) 还用了 V2 k3。[Flint-S](https://huggingface.co/trymirai/Flint-S) 的独立解码器支持连续的 V2 k3、k4 和重启式 V4。这里 V 表示一步解码几个权重，k 表示每个权重对应的转移位数。Flint-S 发布的是独立打包格式。另一个 [Strata 版本](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-strata-experimental) 把 Qwen3.8 的 Expert 按 32 行一组打包，方便按需读取。这些格式可以拿来比较，不能直接当作 Uzu 的加载格式。

**离线量化时怎么找到这串编码？**

[QTIP 论文](https://arxiv.org/abs/2406.11235) 和[参考实现](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L204-L259) 用 Viterbi 搜索。相邻窗口共用一部分 bit，所以当前窗口选什么，会限制下一个窗口能选什么。假设两条路径走到了同一个状态，它们后面能选的路径完全相同，只需要保留累计误差小的那条。

用 $C_t(s)$ 表示第 $t$ 步走到状态 $s$ 的最小累计误差，$w_t$ 是这一组要量化的权重。

$$
C_t(s)=\lVert w_t-\operatorname{Decode}(s)\rVert_2^2+\min_{p\to s}C_{t-1}(p)
$$

每一步记下选中的前驱状态，最后从误差最小的终点往回走，就得到了整条路径。

首尾还要共用 bit 怎么办？[QTIP 的 quantize](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L283-L290) 先把序列循环移动约半段，跑一次搜索，从中间状态取出首尾要共用的 bit。再把序列放回原来的顺序，带着这个约束重新搜索。这样可以得到首尾相接的路径。Mirai 的模型文件能验证首尾是否相接，无法据此确定它也跑了这两次搜索。

**回到 Qwen4 的 Tail-biting Trellis**

Qwen4-35B-A3B-S 的每个 Tile 有 $16\times16=256$ 个权重。Uzu 每次解码 **4 个权重**，所以解码一个 Tile 需要 64 步。

具体怎么做到不同位宽的？看 [matmul_b.rs 第 230–283 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/common/kernel/matmul/matmul_b.rs#L230-L283)，每一种位宽都对应两个参数。

- `coarse_bits` 是每次窗口移动时新增的 bit 数，4 个权重共用。
- `fine_bits` 是每个权重额外分到的 bit 数，用来进一步调整解码值。

所以平均每个权重占用的 bit 数为

$$
\mathrm{BPW}=\frac{\text{coarse bits}}{4}+\text{fine bits}
$$

| 平均位宽 | 每步新增的 Coarse Bits | 每个权重的 Fine Bits | 每步总共新增的 bit 数 |
| --- | ---: | ---: | ---: |
| 2 bpw | 8 | 0 | 8 |
| 2.5 bpw | 10 | 0 | 10 |
| 3 bpw | 12 | 0 | 12 |
| 3.5 bpw | 6 | 2 | 14 |
| 4 bpw | 8 | 2 | 16 |
| 5 bpw | 8 | 3 | 20 |

![每一步解码 4 个权重。Coarse Bits 移入窗口，由 4 个权重共用；Fine Bits 每个权重各有一份，不进入窗口。](pics/uzu-coarse-fine-bits.svg)

窗口大小也和 `coarse_bits` 有关。`coarse_bits` 不超过 6 时窗口是 24 bit，其余情况是 32 bit，所以上表里只有 3.5 bpw 用的是 24-bit 窗口。

### Part 5. Computed Codebook

[Qwen3.8-Flash-Next-S 的格式说明](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/FORMAT.md) 里，16-bit 状态先经过整数哈希，再取结果的低两个字节，分别计算两个 Level。减掉各自的均值、除以 RMS，再乘上 Row Scale，就得到了两个权重。这个格式按行存起始状态，bit 顺序也和 [Lalamo 的 QTIP Gaussian](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L54-L95) 不同。

Qwen4 每个窗口解码 4 个权重。窗口里的这些 bit 具体怎么变成 4 个权重？

这里直接取 Qwen4-35B-A3B-S 第 0 层 Expert 0 的 Gate + Up 的第一个 Tile，按照 [Uzu 的 CPU 解码代码](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/cpu/kernel/trellis_tail_biting.rs#L8-L105) 走一遍。

这个 Tile 使用 2 bpw，窗口大小为 32 bit。下面是前三个窗口，每两个十六进制字符表示 8 bit。

![Tile 编码以 B9 D3 1D 开头，以 5D 9F 38 结尾。Window 0 由末尾的 5D 9F 38 和开头的 B9 组成，之后窗口每次右移 8 bit，依次读入 D3 和 1D。](pics/uzu-sliding-window.svg)

每次复用 24 bit，新增 8 bit，解码出 4 个权重。第一个窗口要复用的 24 bit 从哪里来？这里用的是 Tail-biting Trellis，直接从当前 Tile 编码序列的末尾取，也就是图中的 `5D 9F 38`。

对于 `fine_bits = 0` 的情况，核心代码是

```rust
let h = state.wrapping_mul(HASH[phase]);
return (h & 0x87878787).wrapping_mul(0x11).wrapping_add(h).to_le_bytes();
```

`state` 就是当前 32-bit 窗口的值。经过整数乘法和位运算后，把结果拆成 4 个 8-bit 整数。第一个窗口 `0x5D9F38B9` 对应的结果是 `[182, 152, 134, 26]`。

接下来减去 Center，再乘上当前矩阵的 Code Scale 和当前行的 Row Scale，就能重建 Hadamard 变换后的权重。

$$
\hat w_i=(q_i-\mathrm{Center})\times S_{\mathrm{code}}\times S_{\mathrm{row}}
$$

这里 $\mathrm{Center}=32347/256$， $S_{\mathrm{code}}\approx 0.01878815$， $S_{\mathrm{row}}=0.02734375$。前两个窗口的解码结果如下。

![Window 0 的 5D9F38B9 经过整数哈希得到 182、152、134、26，减去 Center 再乘两个 Scale，得到 4 个重建权重。](pics/uzu-decode.svg)

| Window | 4 个整数                  | 重建后的 4 个权重                              |
| ------ | ---------------------- | --------------------------------------- |
| 0      | `[182, 152, 134, 26]`  | `[0.02859, 0.01317, 0.00393, -0.05156]` |
| 1      | `[134, 157, 238, 155]` | `[0.00393, 0.01574, 0.05736, 0.01472]`  |

如果 `fine_bits` 大于 0，解码时还要把每个权重的 Fine Bits 和窗口算出的结果合并。具体实现见 [Metal Kernel 里的 refine 和 levels](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/metal/kernel/common/trellis_tail_biting.h#L30-L63)。

### Part 6. Quantization-aware Distillation

量化之后，模型的输出会和原始模型有偏差。把相同的输入交给 Teacher 和量化模型，用 Teacher 的输出指导量化模型继续训练，这一步就是量化感知蒸馏。

**编码已经定了，还能训练什么？**

看前面的解码公式。即使 Trellis Codes 全部冻结，改变 Row Scale 也会改变这一行重建出来的权重。不同版本选择更新的参数不一样。

| 模型或版本 | 量化后做了什么 |
| --- | --- |
| [d3-flash-M](https://huggingface.co/trymirai/d3-flash-M) | 只做 PTQ，没有额外训练。 |
| [Qwen3.5-9B-S](https://huggingface.co/trymirai/Qwen3.5-9B-S) | 蒸馏时调整 Scale。 |
| [Qwen3.8-Flash-Next-S small](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental) | 用 BF16 Teacher 的输出训练，冻结 Codes，更新 Row Scale 和 Norm。 |
| [d3-flash-S](https://huggingface.co/trymirai/d3-flash-S) | 对齐 Teacher 的候选答案分布，更新每行的缩放系数、Norm 和 FP32 决策头。 |
| [Mirai 最初的 Qwen3.5 M/L 方案](https://trymirai.com/blog/quantization) | 用 Teacher 生成的序列做蒸馏。用直通估计器传递舍入操作的梯度，Muon 更新权重，AdamW 更新每组的 Scale 和 Zero Point。 |
| [Uzu 推测解码文章里的 M/L 方案](https://trymirai.com/blog/speculative-decoding-in-uzu) | 校准和蒸馏用 OpenHermes-2.5 的不同子集，只更新每组的 Scale 和 Zero Point。 |
| [Qwen3.8-27B-S](https://huggingface.co/trymirai/Qwen3.8-27B-S)、[6 GiB](https://huggingface.co/trymirai/Qwen3.8-27B-S-6GiB)、[XS](https://huggingface.co/trymirai/Qwen3.8-27B-XS) | S 有一轮用模型自己生成的 Agent 对话。6 GiB 和 XS 做了两轮蒸馏，XS 还在长对话上单独训练 Row Scale 和 Norm Scale。 |
| [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)、[Muse-Glimmer-1.5-30B-S](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) | 确认 PTQ 后做了蒸馏，模型卡没有列出 Loss 和更新的参数。 |

同一个系列的训练方式也会随版本变化。上面两篇文章分别描述了发布时的训练方法，具体到一个 Checkpoint 还得看对应版本的模型卡。

还有一些版本只披露了 Quantization-aware Training（QAT）。[Qwen3.5-9B-Dash](https://huggingface.co/trymirai/Qwen3.5-9B-Dash) 发布的是第 4,000 步的权重，[Qwen3.5-9B-M](https://huggingface.co/trymirai/Qwen3.5-9B-M) 训练了 12,500 步。QAT 说明训练时考虑了量化带来的误差，是否用 Teacher 做蒸馏还要看训练目标。

# Appendix

## 为什么 Hessian 是 $X^\top X$？

把路由到同一个 Expert 的各个 Token 的输入激活按行堆成矩阵 $X$。设原始权重为 $W$，量化后的权重为 $\hat W$，则量化前后的输出分别为：

$$
Y=XW,\qquad \hat Y=X\hat W
$$

我们希望量化前后的输出尽可能接近，因此用输出的平方误差定义重构损失：

$$
\mathcal L=\frac12\lVert XW-X\hat W\rVert_F^2
$$

令权重量化误差为 $\Delta W=W-\hat W$，则：

$$
\mathcal L=\frac12\lVert X\Delta W\rVert_F^2
$$

这个损失是各个输出通道的损失之和。只看其中一个输出通道，记 $\Delta W$ 中对应的那一列为 $\Delta w$，则该通道的损失为：

$$
\begin{aligned}
\mathcal L_{\text{单通道}}
&=\frac12\lVert X\Delta w\rVert_2^2 \\
&=\frac12(X\Delta w)^\top(X\Delta w) \\
&=\frac12\Delta w^\top\underbrace{X^\top X}_{H}\Delta w
\end{aligned}
$$

由于 $X^\top X$ 是对称矩阵，对 $\Delta w$ 求一次导数得到梯度：

$$
\nabla_{\Delta w}\mathcal L_{\text{单通道}}=X^\top X\Delta w
$$

再求一次导数，就得到了 Hessian：

$$
\boxed{H=\nabla_{\Delta w}^2\mathcal L_{\text{单通道}}=X^\top X}
$$

对于给定的校准数据， $X^\top X$ 是这个单通道重构损失的精确 Hessian。这里的近似在于，我们用有限的校准样本来估计 Expert 在实际输入分布下对量化误差的敏感程度。
