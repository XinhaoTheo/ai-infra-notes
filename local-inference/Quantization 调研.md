# Summary

给定内存预算，怎么决定每个 Expert 分到多少 bit？位宽定下来之后，怎么用这些 bit 表示原始权重？

1. **Sushi** 开源了离线量化工具 Bento。以 Mistral 5 为例，Calibration 时根据路由权重和 Expert 的输出计算 Fisher Proxy，再看每多用一单位存储空间能减少多少误差，优先给收益高的 Expert 提升位宽。

   真正量化权重时，STQ 用校准时收集的激活值估计 Hessian，对权重和 Hessian 做相应的 Hadamard Transform。每个 Block 先用 Trellis Search 找到误差较小的编码，再由 LDLQ 根据变换后的 Hessian，把这个 Block 的量化误差补偿到后续 Block。最后把选出的编码打包成 Bitstream。

2. **Uzu** 这部分以 Qwen4-35B-A3B-S 为例。Mirai 没有公开这个模型完整的离线量化 Pipeline。根据模型卡，Qwen3.8-Flash-Next-S 实验版按每个 Expert 分到的 Routing Weight 占比分配位宽，Qwen4-35B-A3B-S 则根据在完整量化模型上测得的 KL Divergence 分配位宽。

   从 Qwen4 的模型文件和 Uzu 的解码代码里，可以看到每个 Expert 实际分到了多少 bit、Hadamard Transform 怎么做，以及怎么通过 Computed Codebook 把 Tail-biting Trellis 的编码还原成权重。模型卡还提到量化后做了 Quantization-aware Distillation。至于离线量化时怎么搜索编码、有没有用 LDLQ 做误差补偿，还需要进一步调研。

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

下面以 [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 为例，看看 Uzu 里的 Mirai Small 2.0 怎么量化 MoE 模型。

| 模型 | Qwen4-35B-A3B-S |
| --- | --- |
| MoE 层数 | 40 |
| 每层 Routed Experts 数量 | 256 |
| 每个 Token 在每层选中的 Routed Experts 数量 | 8 |
| 权重量化方式 | Tail-biting Trellis Quantization |
| Hadamard Block | H128 |

从模型文件里能读出每个 Expert 分到了多少 bit，从 Uzu 的解码代码里能看出这些 bit 怎么还原成权重。但为什么给这个 Expert 分这么多 bit，量化时又是怎么找到这串编码的？Mirai 还没有公开完整的离线量化 Pipeline。

| 模块 | 目前能确认什么 | 源码或依据 |
| --- | --- | --- |
| Hadamard / Incoherence Transform | Qwen4 使用 H128。Lalamo 里可以看到输入和输出两个方向的随机符号翻转和 Hadamard Transform。 | [incoherence.py](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L191-L202)、[moe.rs](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L83-L100) |
| YAQA 误差补偿 | Lalamo 对 Fisher 矩阵做分块 LDL 分解，用得到的系数和量化残差计算补偿量。Qwen4 是否用了 YAQA 还无法确认。 | [yaqa.py](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L105-L142) |
| Trellis 数据格式 | Uzu 给出了每种位宽对应的 `coarse_bits` 和 `fine_bits`，可以算出每个 Tile 占多少空间。 | [matmul_b.rs](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/common/kernel/matmul/matmul_b.rs#L229-L283) |
| Mixed Bit-width Expert 加载 | Gate + Up 和 Down 分开加载。Uzu 从 `bits_per_weight` 里读取每个 Expert 已经分到的位宽。 | [读取位宽](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L202-L235)、[加载两个 Projection](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L287-L301) |
| Trellis 解码 | 可以看到窗口怎么首尾相接、每次怎么解码出 4 个值，以及怎么用 Scale 还原权重。 | [CPU](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/cpu/kernel/trellis_tail_biting.rs#L9-L105)、[Metal](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/metal/kernel/common/trellis_tail_biting.h#L30-L63) |
| Expert KL 敏感度评估 | 模型卡提到在完整量化模型上测 KL。未找到单独评估某个 Expert 在不同位宽下对 KL 影响的代码。 | [Qwen4 模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) |
| Expert 位宽分配 | 模型文件给出了分配结果。未找到在内存预算下根据 KL 选择位宽组合的代码。 | [Qwen4 模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)、[模型文件](https://huggingface.co/trymirai/Qwen4-35B-A3B-S/tree/42cf100570e3d441ae929d049b3061fcb7f9e9bd) |
| Mirai-S Trellis 编码搜索 | 未找到从原始权重搜索 Tail-biting Trellis 编码的实现。Lalamo 里的 `QTIP Gaussian` 只支持加载已有的量化参数。 | [qtip_gaussian.py](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L97-L108) |
| Quantization-aware Distillation | 模型卡确认 PTQ 后做了蒸馏。未找到训练代码，无法确认用了什么 Loss、更新了哪些参数。 | [Qwen4 模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) |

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

## 2. 如何在给定内存预算下分配 Bit-width？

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

## 3. 给定 Bit-width 后，Uzu 怎么真正量化权重？

Mirai 没有公开 Qwen4-35B-A3B-S 完整的离线量化 Pipeline。下面先看从量化后的模型文件和 Uzu 的解码代码里能确认的部分，再看模型卡里提到的 Quantization-aware Distillation。

这里的 Part 编号只表示讲解顺序。离线量化时，这些方法具体怎么串成一条完整的 Pipeline，还需要进一步调研。

### Part 1. Hadamard Transform

Qwen4-35B-A3B-S 在输入和输出两个方向做 128 维的 Hadamard Transform，配合随机符号翻转，降低 Outlier 对量化的影响。

在模型文件里可以找到 `input_signs` 和 `output_signs`。看 [moe.rs 第 334–354 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L334-L354) 可以发现，同一层的 Routed Experts 在 Gate + Up 的输入侧共用一组符号，因此同一个 Token 路由到多个 Expert 时，这一步变换的结果可以复用。

### Part 2. Tail-biting Trellis Quantization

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

### Part 3. Computed Codebook

那窗口里的这些 bit 具体怎么变成 4 个权重？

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

### Part 4. Quantization-aware Distillation

[Qwen4-35B-A3B-S 的模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 还提到，做完 Post-Training Quantization（PTQ）后，又做了一轮 Quantization-aware Distillation，让量化模型的输出进一步接近 Teacher 的输出。具体的蒸馏目标和更新了哪些参数，模型卡里没有展开。

Uzu 公开了权重解码代码，[Lalamo](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L97-L108) 中的 `QTIP Gaussian` 也只支持加载已有的量化参数。仅凭这些代码，无法确认 Qwen4-35B-A3B-S 在离线量化时是否使用了基于 Hessian 的 LDLQ 误差反馈。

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
