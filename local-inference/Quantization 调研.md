# Summary

给定内存预算，怎么决定每个 Expert 分到多少 bit？位宽定下来之后，怎么用这些 bit 表示原始权重？

**Sushi**

下面根据 Sushi 开源的 Bento，整理 Mistral 5 的位宽分配和 STQ 的量化流程。

| 阶段 | 方法 | 具体怎么做 |
| --- | --- | --- |
| 校准 | 激活统计 | 收集路由权重和 Expert 输出，用各投影的输入激活 $X$ 估计 Hessian（$X^\top X$）。 |
| 评估重要性 | Fisher Proxy | 把路由权重的平方乘以 Expert 输出的能量，再对所有校准 Token 求和。 |
| 分配位宽 | 多选背包（MCKP） | 按每增加一字节能减少的估计误差排序，优先给收益高的 Expert 升档。 |
| 变换权重 | Hadamard Transform | 分散权重中的 Outlier，把 Hessian 变换到相同的坐标系。 |
| 逐块量化 | Trellis Search | 为当前 Block 搜索累计重建误差较小的编码路径。 |
| 误差补偿 | LDLQ Error Feedback | 用变换后的 Hessian 算出补偿系数，每量化一个 Block 就修正后续 Block 的量化目标。 |
| 打包存储 | Bit Packing | 把选中的编码打包成 Bitstream，推理时按滑动窗口解码。 |

**Uzu**

Mirai 没有公开 Qwen4-35B-A3B-S 完整的离线量化流程。下面按阶段汇总不同版本的模型卡和 Lalamo 源码里能确认的方法。

| 阶段 | 方法 | 具体怎么做 |
| --- | --- | --- |
| 校准 | Fisher 估计 | 从 Teacher 采样答案，或遍历候选答案，用梯度估计舍入误差对输出的影响。 |
| 评估重要性 | Routing Weight、KL 消融 | 统计 Expert 分到的路由权重占比，或测量改变位宽后输出分布的变化。 |
| 分配位宽 | 分层预算、按矩阵选档 | 按层划分预算，再给各个 Expert 的 Gate + Up 和 Down 分别选档。 |
| 变换权重 | Hadamard、Kronecker Rotation | 通过旋转分散 Outlier，同层多个 Expert 可以复用输入变换。 |
| 舍入与误差补偿 | RTN、Fisher 加权舍入、YAQA | 舍入时可按敏感度给误差加权。YAQA 可利用输入和输出两侧的统计量补偿误差。 |
| 权重编码 | 分组量化、码本量化、Trellis | 分组共享 Scale，或用编码查表。Trellis 每 4 个权重共用 Coarse Bits，Fine Bits 单独分配。 |
| 精度恢复 | QAT、Quantization-aware Distillation | 训练时模拟量化误差。蒸馏时对齐 Teacher 的输出，调整 Scale、Norm 或权重。 |
| 推理解码 | Computed Codebook | 按 Expert 的位宽读取编码，用窗口状态和 Scale 重建 Trellis 权重。 |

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

Mirai 没有公开 Qwen4-35B-A3B-S 完整的离线量化 Pipeline。下面按方法分别看，Part 编号只表示讲解顺序。

| 环节 | 公开的内容 |
| --- | --- |
| 位宽分配 | [模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S)给出了评估指标，具体搜索算法未知。 |
| 权重量化 | [Lalamo](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/hybrid.py#L60-L94) 里能看到旋转、量化、残差处理怎么衔接。 |
| Trellis | [Uzu](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/cpu/kernel/trellis_tail_biting.rs#L9-L105) 能解码，[QTIP Gaussian](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L97-L108) 只支持加载已有参数。 |

## 1. 怎么判断 Expert 的重要性？

**Routing Weight**

用 $r_{t,e}$ 表示 Router 为 Token $t$ 分配给 Expert $e$ 的权重。对同一层统计每个 Expert 的[路由权重占比](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental)。Token $t$ 没选中 Expert $e$ 时，$r_{t,e}=0$。

$$
I_e=\frac{\sum_t r_{t,e}}{\sum_t\sum_j r_{t,j}}
$$

这个指标同时考虑了被选中的次数和每次分到的权重。前面 Sushi 的 Fisher Proxy 还考虑了 Expert 输出的能量。Qwen3.8-Flash-Next-S 的 small 实验版用 2,800 万个 Token 统计这个占比。

**KL Divergence**

一个 Expert 经常被选中，降低它的位宽对输出影响有多大？可以比较原始模型和量化模型对下一个 Token 的预测分布 $P$ 和 $Q$。

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_i P(i)\log\frac{P(i)}{Q(i)}
$$

一种比较方法是固定其他权重，只提高某个矩阵的位宽，看 KL 降了多少。KL 降得越多，增加位宽的收益越大。评估单位可以是[矩阵](https://huggingface.co/trymirai/Qwen3.5-9B-S)、[Expert](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 或[一组层](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S)。分类任务可以直接比较[候选答案的分布](https://huggingface.co/trymirai/d3-flash-S)。具体到 Qwen4，模型卡只说在完整量化模型上测 KL，没说明怎么测单个 Expert 的收益。模型卡里的 0.1086 是整个模型的评测结果。

## 2. 如何在给定内存预算下分配 Bit-width？

**分层预算**

先定每层总预算，层内再给 Expert 的 Gate + Up 和 Down 分别选档。[一种做法](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental)是第 12–23 层的预算增加 0.15 bpw，第 36–47 层减少 0.15 bpw。

**按矩阵选档**

也可以限制[权重文件总大小](https://huggingface.co/trymirai/Qwen3.8-27B-S-6GiB)，每个矩阵从 1.5、1.75、2 bpw 里选，对应每 4 个权重新增 6、7、8 bit。初始状态和 Scale 另算。

[Lalamo](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L259-L275) 用 `rate` 估算开销，用分组极值或[采样后的重建误差](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/data/estimate_distortion.py#L80-L106)估计 `distortion`。这只能比较格式本身的误差，换到具体的 Expert 上还要看模型输出。

**从模型文件反推位宽分布**

目前并没用明确的确定的算法发现，下面记录的只是一些注意到的现象

以 [Qwen4-35B-A3B-S 的模型文件](https://huggingface.co/trymirai/Qwen4-35B-A3B-S/tree/42cf100570e3d441ae929d049b3061fcb7f9e9bd)为例。40 层，每层 256 个 Routed Experts，每个 Token 选 8 个。

Gate + Up 和 Down 各有一个长度为 256 的 `bits_per_weight` 数组，相同下标对应同一个 Expert。

源码见 [moe.rs 第 202–235 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L202-L235) 和 [第 287–301 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L287-L301)。

**同一个 Expert 的两个 Projection**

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

把同一层的 Expert 两两比较，40 层共 1,305,600 对，没有一对出现 Gate + Up 位宽更高、Down 位宽反而更低的情况。仅凭这一点还不能确定两个 Projection 是否共用了同一份 Expert 重要性排名。

![第 20 层的位宽组合排成一条阶梯，从一个组合到另一个组合只会往右或往上，不会出现一个位宽升高、另一个降低。](pics/uzu-bit-order.svg)

**不同层的平均位宽**

![Qwen4-35B-A3B-S 的 40 层 Routed Experts 位宽，蓝线为 Gate + Up，橙线为 Down，黑线为按参数量加权后的平均值。](pics/uzu-qwen4-35b-a3b-s-layers.svg)

蓝线和橙线分别是 Gate + Up 和 Down 的平均位宽，黑线是按参数量加权后的结果。第 0 层平均 2.006 bpw，第 20 层为 2.773 bpw。

Gate + Up 的参数量是 Down 的两倍，所以 Routed Experts 的平均位宽为

$$
\mathrm{BPW}=\frac{2\times 2.1747+2.5039}{3}\approx 2.2844
$$

Routed Experts 的 Trellis Codes 占 9.198 GB。加上每行的 Scale 和 Hadamard 变换用到的符号位，一共占 9.268 GB，折合 **2.302 bpw**。

## 3. 给定 Bit-width 后，怎么量化权重？

### Part 1. Incoherence Transform

**Hadamard Transform** 和 Sushi 一样用来分散 Outlier。同层 Expert 的 [Gate + Up 共用输入侧的符号](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L334-L354)，一个 Token 选中 8 个 Expert，输入侧的 H128 也只用做一次。做误差补偿时，[校准统计量](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L191-L215)也要一起变换。

**Kronecker Rotation** 适合维度不是 2 的幂的情况。比如把 2560 维输入排成 $512\times5$，沿两个方向分别乘 Hadamard 矩阵和小正交矩阵，就能[完成旋转](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/incoherence.py#L328-L349)，不用存完整的 $2560\times2560$ 矩阵。

$$
x'=(H_{512}\otimes Q_5)(s\odot x)
$$

这里 $s$ 是[随机符号](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/FORMAT.md)。

### Part 2. 舍入与误差补偿

**RTN** 把权重舍入到最近的可表示值。**Fisher 加权舍入**还考虑误差对模型输出的影响。

Calibration 时可以从 Teacher [采样答案](https://huggingface.co/trymirai/d3-flash-M)，用答案 $i$ 的对数概率对权重求梯度 $g_i$，用 $g_i g_i^\top$ 估计 Fisher。选项少时可以[枚举](https://huggingface.co/trymirai/d3-flash-S)，按概率加权得到 $F=\sum_i p_i g_i g_i^\top$。也可以用 [Fisher Sketch](https://huggingface.co/trymirai/Qwen3.5-9B-S) 压缩这些统计量，给舍入误差加权。

**YAQA Error Feedback**

前面 LDLQ 用输入侧的 $X^\top X$ 补偿列之间的误差。[YAQA](https://arxiv.org/abs/2505.22988) 还可以利用输出侧的统计量，判断哪些行的误差会被后面的层放大。

设 $E=W-\hat W$ 是原始权重和解码后权重的差，行对应输出，列对应输入。用两侧的 Fisher 因子[衡量误差](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L144-L156)，得到

$$
D=\operatorname{tr}(E^\top F_{\rm out}E F_{\rm in})
$$

两侧分别做[分块 LDL 分解](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/block_ldl.py#L22-L56)，去掉单位对角块。输入侧取下三角 $L$，输出侧转置得到上三角 $U$。[下一轮量化的目标](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L105-L142)为

$$
W_{\rm target}=W+EL+UE+UEL
$$

$EL$ 补偿同一行其他列的误差，$UE$ 补偿同一列其他行的误差，$UEL$ 是交叉项。只传输入侧统计量时，就只剩 $W+EL$。

- [Blockwise](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L280-L385) 从右下角沿反对角线逐批量化，用已量化 Block 的误差修正后续 Block。用于 [Int](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L277-L293) 和 [Lloyd-Max](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lloyd_max.py#L422-L441)。
- [Fixpoint](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/utils/yaqa.py#L158-L223) 每轮用原始权重减去解码结果，重新计算 $E$，按上式更新目标再量化。用于 [MLX](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/mlx.py#L187-L207) 和 [Microfloat](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/microfloat.py#L260-L280)。

两条路径都需要传入校准得到的 `preconditioner`。在[同一组 INT4 G64 实验](https://huggingface.co/trymirai/d3-flash-M)里，Transformer 矩阵用 YAQA、Embedding 和决策头仍用 RTN，平均 Teacher KL 从全用 RTN 的 0.07883 降到 0.00938。

还有[直接复用上游 Gram-GPTQ 权重](https://huggingface.co/trymirai/parakeet-ultra-M)再打包的情况。单看运行时的格式，无法判断离线用的补偿算法。Qwen4 是否用了 YAQA 或 LDLQ 也还无法确认。

**低秩残差补偿** 在量化后用[截断 SVD](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/low_rank.py#L58-L92) 近似 $E$，需要额外存两个小矩阵。

### Part 3. 分组量化和码本量化

用 $q$ 表示编码，$s$ 表示一组权重共用的 Scale。以非对称 INT4 为例，每组额外存 16-bit Scale 和 4-bit Zero Point。32 个权重一组占 $4+20/32=4.625$ bpw，64 个一组只占 4.3125 bpw。

| 方法 | 编码怎么还原成权重 | 常用位置 |
| --- | --- | --- |
| [分组整数](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/int.py#L53-L126) | 对称量化用 $sq$，非对称量化用 $s(q-z)$。 | 线性层、Attention 投影 |
| [MLX Affine](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/mlx.py#L52-L94) | 每组存 Scale 和 Bias，解码为 $sq+b$。 | 低位宽投影、Draft Model |
| [NVFP4 / MXFP4](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/microfloat.py#L54-L106) | 4 bit 表示间距不等的浮点值，分组缩放。NVFP4 还用到全局 Scale。 | 线性层、MoE Expert |
| [Lloyd-Max](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lloyd_max.py#L69-L87) | 编码查表得到非等距量化值。 | 标量量化 |
| [D4 Lattice](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/lattice.py#L101-L114) | 一个字节查出 4 个值，编码占 2 bpw。 | Embedding |
| [I3S4](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/i3_s4.py#L89-L96) | 权重用 3 bit，每 64 个权重用一个 4-bit 索引查缩放系数，再乘 Row Scale。 | 输出投影 |

**Mixed Precision** 还可以细到矩阵里的行。比如 [K、V 对应的行保留 INT8](https://huggingface.co/trymirai/Qwen3.5-9B-Dash)，或给[高频 Token 的 Embedding](https://huggingface.co/trymirai/Muse-Glimmer-1.5-30B-S) 分 4 bit，其余行用 D4。推理时还可以对[当前激活动态做 INT8 量化](https://trymirai.com/blog/speculative-decoding-in-uzu)，激活的位宽和权重的位宽可以分开选。

**Mixed Bit-width Expert 加载**

[Uzu](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L176-L259) 按格式读取参数。INT4 读分组 Scale 和 Zero Point，NVFP4 读每 16 个权重共用的 FP8 Scale 和每个 Expert 的 FP32 Scale。Trellis 要先按每个 Expert 的位宽算出 Codes 的长度，再配合 Code Scale 和 Row Scale 解码。

### Part 4. Trellis Quantization

**初始状态**

- [连续编码](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental/blob/main/FORMAT.md)每行存一次 16-bit 初始状态，后面每步只存移入的 bit。
- [分块重启](https://github.com/trymirai/lalamo/blob/a8b3307ec0f2e3ed1e36a7f244f12de93b423714/lalamo/compressed/qtip_gaussian.py#L54-L81)把权重分成 64 或 128 个一组，每组单独存初始状态，方便独立解码。
- **Tail-biting** 和 Sushi 一样首尾相接，省掉单独存储初始状态的开销。[QTIP 参考实现](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L283-L290) 先把序列循环移动半段，跑一次 Viterbi 确定重叠的 bit，再按原顺序带着约束搜索。Mirai 的具体搜索实现还没公开。

**Coarse Bits 和 Fine Bits**

Sushi 的 PAIR1 每步解码 2 个权重。这里每步解码 4 个，$16\times16$ 的 Tile 需要 64 步。

[matmul_b.rs](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/common/kernel/matmul/matmul_b.rs#L230-L283) 里，4 个权重共用窗口新移入的 `coarse_bits`，每个权重再单独分到 `fine_bits`。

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

**Computed Codebook**

沿用前面的位宽分布案例，取第 0 层 Expert 0 的 Gate + Up 的第一个 Tile，看 [CPU 代码](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/cpu/kernel/trellis_tail_biting.rs#L9-L105)怎么解码。

2 bpw 用 32-bit 窗口。下面是前三个窗口。

![Tile 编码以 B9 D3 1D 开头，以 5D 9F 38 结尾。Window 0 由末尾的 5D 9F 38 和开头的 B9 组成，之后窗口每次右移 8 bit，依次读入 D3 和 1D。](pics/uzu-sliding-window.svg)

第一个窗口从 Tile 末尾取 24 bit，每步新增 8 bit。这里 `fine_bits = 0`，直接对窗口做整数哈希。

```rust
let h = state.wrapping_mul(HASH[phase]);
return (h & 0x87878787).wrapping_mul(0x11).wrapping_add(h).to_le_bytes();
```

把结果拆成 4 个整数，分别减去 Center，再乘矩阵和行的 Scale，得到旋转后的权重。

$$
\hat w_i=(q_i-\mathrm{Center})\times S_{\mathrm{code}}\times S_{\mathrm{row}}
$$

这里 $\mathrm{Center}=32347/256$， $S_{\mathrm{code}}\approx 0.01878815$， $S_{\mathrm{row}}=0.02734375$。前两个窗口的解码结果如下。

![Window 0 的 5D9F38B9 经过整数哈希得到 182、152、134、26，减去 Center 再乘两个 Scale，得到 4 个重建权重。](pics/uzu-decode.svg)

| Window | 4 个整数                  | 重建后的 4 个权重                              |
| ------ | ---------------------- | --------------------------------------- |
| 0      | `[182, 152, 134, 26]`  | `[0.02859, 0.01317, 0.00393, -0.05156]` |
| 1      | `[134, 157, 238, 155]` | `[0.00393, 0.01574, 0.05736, 0.01472]`  |

有 Fine Bits 时还要[合并每个权重的修正值](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/backends/metal/kernel/common/trellis_tail_biting.h#L30-L63)。

### Part 5. Quantization-aware Distillation

QAT 在训练时考虑量化误差。用 Teacher 的输出指导量化模型继续训练，就是量化感知蒸馏。

- **固定编码时**，调整 [Scale 和 Zero Point](https://trymirai.com/blog/speculative-decoding-in-uzu) 就能改变重建值。Trellis 还可以冻结 Codes，只训练 [Row Scale 和 Norm](https://huggingface.co/trymirai/Qwen3.8-Flash-Next-S-small-experimental)，或在分类任务里一起训练[决策头](https://huggingface.co/trymirai/d3-flash-S)。
- **权重也参与训练时**，[一种做法](https://trymirai.com/blog/quantization)是用直通估计器传递舍入操作的梯度，Muon 更新权重，AdamW 更新 Scale 和 Zero Point。

有些版本[只做 PTQ](https://huggingface.co/trymirai/d3-flash-M)。[Qwen4 的模型卡](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) 确认 PTQ 后还做了蒸馏，没说明更新了哪些参数。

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
