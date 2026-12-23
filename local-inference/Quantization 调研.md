# Summary

给定内存预算，怎么决定每个 Expert 分到多少 bit？位宽定下来之后，怎么用这些 bit 表示原始权重？

**Sushi**

下面根据 Sushi 开源的 Bento，整理 Mistral 5 的位宽分配和 STQ 的量化流程。

| 阶段 | 方法 | 具体怎么做 |
| --- | --- | --- |
| 校准 | 激活统计 | 收集路由权重和 Expert 输出，用各投影的输入激活 $X$ 估计 Hessian（ $X^\top X$ ）。 |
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
| 权重编码 | 分组量化、码本量化、Trellis | 分组共享 Scale，或用编码查表。Trellis 每 4 个权重共用 Coarse Bits，Fine Bits 单独分配。 |
| 舍入与误差补偿 | RTN、Fisher 加权舍入、YAQA | 舍入时可按敏感度给误差加权。YAQA 可利用输入和输出两侧的统计量补偿误差。 |
| 精度恢复 | QAT、Quantization-aware Distillation | 训练时模拟量化误差。蒸馏时对齐 Teacher 的输出，调整 Scale、Norm 或权重。 |
| 推理解码 | Computed Codebook | 按 Expert 的位宽读取编码，用窗口状态和 Scale 重建 Trellis 权重。 |

**lithos-metal**

打包时可以把 BF16 / FP32 权重量化成 INT4、INT8、FP8 或 NVFP4。直接根据权重计算量化参数，不需要额外的校准数据。

**Splash**

目前没找到独立的通用离线量化 Pipeline。Splash 主要对已有的量化权重做 Repack，也会在加载时量化部分浮点权重，推理时还可以量化 Activation 和 KV Cache。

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
| 位宽分配 | 模型卡给出了评估指标，具体搜索算法未知。 |
| 权重量化 | Lalamo 里能看到旋转、量化、残差处理怎么衔接。 |
| Trellis | Uzu 能解码，QTIP Gaussian 只支持加载已有参数。 |

## 1. 怎么判断 Expert 的重要性？

**Routing Weight**

用 $r_{t,e}$ 表示 Router 为 Token $t$ 分配给 Expert $e$ 的权重。对同一层统计每个 Expert 的路由权重占比。Token $t$ 没选中 Expert $e$ 时， $r_{t,e}=0$。

$$
I_e=\frac{\sum_t r_{t,e}}{\sum_t\sum_j r_{t,j}}
$$

这个指标同时考虑了被选中的次数和每次分到的权重。前面 Sushi 的 Fisher Proxy 还考虑了 Expert 输出的能量。Qwen3.8-Flash-Next-S 的 small 实验版用 2,800 万个 Token 统计这个占比。

**KL Divergence**

一个 Expert 经常被选中，降低它的位宽对输出影响有多大？可以比较原始模型和量化模型对下一个 Token 的预测分布 $P$ 和 $Q$。

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_i P(i)\log\frac{P(i)}{Q(i)}
$$

一种比较方法是固定其他权重，只提高某个矩阵的位宽，看 KL 降了多少。KL 降得越多，增加位宽的收益越大。评估单位可以是矩阵、Expert 或一组层。分类任务可以直接比较候选答案的分布。

## 2. 如何在给定内存预算下分配 Bit-width？

#### 分层预算（没有公开完整的分配算法）

先定每层总预算，层内再给 Expert 的 Gate + Up 和 Down 分别选档。
一种做法是第 12–23 层的预算增加 0.15 bpw，第 36–47 层减少 0.15 bpw。

#### 按矩阵选档（没有公开完整的分配算法）

也可以限制权重文件总大小，每个矩阵从 1.5、1.75、2 bpw 里选，对应每 4 个权重新增 6、7、8 bit。初始状态和 Scale 另算。

#### Mixed Precision

位宽还可以细到矩阵里的行。Qwen3.5-9B-Dash 的 Attention 把 K、V 对应的行保留为 INT8。Muse-Glimmer-1.5-30B-S 给高频 Token 的 Embedding 分 4 bit，其余行用 2-bit D4。推理时还可以把当前激活动态量化成 INT8，激活和权重的位宽可以分开选。

#### 从模型文件反推位宽分布（没有公开完整的分配算法）

以 Qwen4-35B-A3B-S 的模型文件为例。40 层，每层 256 个 Routed Experts，每个 Token 选 8 个。Gate + Up 和 Down 各有一个长度为 256 的 `bits_per_weight` 数组，相同下标对应同一个 Expert。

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

Uzu 分别加载 Gate + Up 和 Down，按每个 Expert 的位宽算出 Trellis Codes 的长度，解码时再用到 Code Scale 和 Row Scale。

源码见 [moe.rs 第 202–235 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L202-L235) 和 [第 287–301 行](https://github.com/trymirai/uzu/blob/cce956fc21b9e40b1e31e7b992f70acdc42e8c18/crates/uzu-engine/src/encodable_block/mlp/moe.rs#L287-L301)。

## 3. 给定 Bit-width 后，怎么量化权重？

### Part 1. Incoherence Transform

Incoherence Transform 的目的就是通过正交变换，将这些特别大的值分散到其他维度，同时保持量化前的计算结果不变。

1. **Hadamard Transform** 和 Sushi 一样用来分散 Outlier。同层 Expert 的 Gate + Up 共用输入侧的符号，一个 Token 选中 8 个 Expert，输入侧的 H128 也只用做一次。做误差补偿时，校准统计量也要一起变换。

2. **Kronecker Rotation** 适合维度不是 2 的幂的情况。比如把 2560 维输入排成 $512\times5$，其中 512 是 2 的幂，可以使用 Hadamard Transform。剩下的 5 个维度使用一个小的正交矩阵进行旋转。这样就实现了整个 2560 维向量的旋转，同时不需要显式构造一个 2560×2560 的旋转矩阵。

$$
x'=(H_{512}\otimes Q_5)(s\odot x)
$$

![2560 维向量先翻转符号，再重排成 512 行 5 列。每一列做 512 维 Hadamard 变换，每一行乘 5×5 的正交矩阵 Q，最后展平。](pics/uzu-kronecker-rotation.svg)

### Part 2. 如何表示和存储这些权重？

给定 Bit-width 之后，我们到底能用这几个 bit 表示哪些数？比如同样是 4 bit，INT4 和 FP4 能表示的数有什么区别？

#### 2.1 Group Quantization（分组量化）

用 INT4 时，如果整个矩阵共用一个 Scale，少数几个很大的权重就可能把量化间隔拉大。每组单独算一个 Scale，取值范围小的组就可以用更小的间隔。

那为什么不把组分得更小？下面这几个模型用非对称 INT4，每组还要存 16-bit Scale 和 4-bit Zero Point。组越小，每个权重分摊的开销就越大。

| Group Size | 算上 Scale 和 Zero Point 后的平均位宽 | 代表模型 |
| --- | --- | --- |
| 32 | $4+20/32=4.625$ bpw | Qwen3.5-0.8B-M |
| 64 | $4+20/64=4.3125$ bpw | d3-flash-M、LFM2.5-1.2B-Instruct-M |

分组决定哪些权重共用 Scale。按编码怎么还原成权重，可以再分成 **4 类**。

#### 2.2 Integer Quantization（整数量化）

**分组整数** 用 $q$ 表示整数编码， $s$ 表示 Scale。对称量化时 $q$ 带符号， $\hat w=sq$。非对称量化先减去 Zero Point $z$， $\hat w=s(q-z)$。

假设这一组用 INT4， $s=0.1$， $z=8$。编码 12 对应 $0.1\times(12-8)=0.4$，编码 13 对应 0.5。这两个编码是相邻的，所以这一组里没有介于 0.4 和 0.5 之间的可表示值。

- Qwen3.5-0.8B-L 用对称 INT8，d3-flash-M 的 Transformer 矩阵用非对称 INT4。
- **MLX Affine** 每组存 Scale 和 Bias，解码为 $\hat w=sq+b$，相邻两个值的间隔仍然是 $s$。Qwen3.5-9B-Dash 的 MLP 用 2-bit MLX Affine。Qwen4-35B-A3B-S 的 Speculator 也用这个格式量化 MLP。
- **I3S4** 把 Scale 也压缩了。每个权重用 3 bit，每 64 个权重再存一个 4-bit 索引。用索引从 16 个系数里选一个，乘上 Row Scale 得到这一组的 Scale，再乘 $2q-7$ 还原权重。Qwen3.8-27B-S-6GiB 的输出层用的就是 I3S4。

#### 2.3 Floating-point Quantization（浮点量化）

INT4 在同一组里的取值间隔是固定的。下面两种 FP4 都用 1 个符号位、2 个指数位和 1 个尾数位。乘 Scale 之前，能表示的正数有 $0.5,1,1.5,2,3,4,6$，越靠近 0，取值越密。

- **NVFP4** 每 16 个权重共用一个 FP8 Scale。Uzu 在加载一个投影时，还会为每个 Expert 读取一个 FP32 Global Scale。Inkling-2-Mini-M 第 0–19 层的 Routed Experts 用 NVFP4，第 20–23 层用 INT4。
- **MXFP4** 每 32 个权重共用一个 Scale，8 个 bit 全用来存指数，所以 Scale 只能取 2 的整数次幂。Mirai 之外的一个例子是 OpenAI 的 gpt-oss-20b，它用 MXFP4 量化 MoE 权重。

#### 2.4 Scalar Codebook Quantization（标量码本量化）

如果权重大多集中在 0 附近，能不能在这个范围里多分几个可表示的值？

以 3-bit **Lloyd-Max** 为例，码本里有 8 个数。先把每个样本分给离它最近的那个数，再用分到一起的样本的平均值更新这个数。反复调整后，样本越密集的地方，通常分到的值也越多。

量化后，每个权重存一个 3-bit 索引，解码时查出一个值，再按组缩放。

Lalamo 支持 Lloyd-Max，目前还没确认哪个 Mirai 模型用了它。社区版 varjosoft/Qwen3.6-35B-A3B-TQ3-native 用的是 3-bit 高斯 Lloyd-Max 码本。

把 INT4、FP4 和 3-bit Lloyd-Max 缩放到相同范围，可以看出它们能表示的值怎么分布。

![INT4 的 16 个值等间隔排列，FP4 的值越靠近 0 越密，3-bit Lloyd-Max 的 8 个值由数据分布决定。](pics/uzu-representable-values.svg)

#### 2.5 Vector Codebook Quantization（向量码本量化）

前面一个索引查出一个值。**D4 Lattice** 用一个 8-bit 索引从 256 个四维向量里选一个，一次查出 4 个值，再乘对应的 Scale。只算编码，平均位宽就是 $8/4=2$ bpw。

d3-flash-S 和 Qwen3.8-27B-S-6GiB 的输入 Embedding 都用了 D4。看后一个模型，同样是查表，输入 Embedding 的 D4 查出的是 **4 个权重值**，输出层的 I3S4 查出的是 **1 个缩放系数**。

### Part 3. 舍入与误差补偿

前面的 INT4 例子里，编码 12 对应 0.4，编码 13 对应 0.5。现在有一个权重是 0.43，应该选哪一个，才能让量化对模型输出的影响尽可能小？

1. **RTN** 把权重舍入到最近的可表示值。d3-flash-M 的输入 Embedding 和决策头都用 RTN。

2. **Fisher 加权舍入**用校准时估计的 Fisher 信息矩阵来比较不同的舍入组合，优先选择对模型预测概率分布影响较小的组合。Qwen3.5-2B-S、Qwen3.5-4B-S 和 Qwen3.5-9B-S 都用 Fisher Sketch 给舍入误差加权。具体计算见[附录：如何估计 Fisher 信息矩阵](#fisher-estimation)。

3. **YAQA Error Feedback**

假设我们有一个权重矩阵，每一行对应一个输出维度，每一列对应一个输入维度。

LDLQ 在 Calibration 阶段收集输入激活，计算 $H=X^\top X$，了解不同输入维度之间的相关性。

假设现在量化 $w_{33}$ 产生了误差，LDLQ 可以调整同一行的 $w_{31}$ 和 $w_{32}$ 来补偿，见下图左侧。

但它没有考虑一个问题。如果不同输出维度之间也存在相关性，能不能利用其他行的权重补偿误差？
这就是 YAQA 想解决的问题。

YAQA 同时考虑输入和输出两个方向，见下图右侧。

![w33 产生量化误差后，LDLQ 只能用同一行的 w31、w32 补偿。YAQA 还可以用同一列的 w13、w23，以及交叉方向的其他权重。](pics/uzu-yaqa-feedback.svg)

权重矩阵的每一行对应一个输出维度。假设输入是 1，同一列的两个权重分别是 0.43 和 0.84，下一层把两个输出相加，结果就是 $0.43+0.84=1.27$。

现在先把 0.84 量化成 0.8，产生了 0.04 的误差。那么 0.43 应该量化成多少？

|方法|第一个权重|第二个权重|下一层输出|误差|
|---|--:|--:|--:|--:|
|RTN|0.4|0.8|1.2|0.07|
|YAQA 补偿示例|0.5|0.8|1.3|0.03|

单看 0.43，选 0.4 更近。但如果想补回另一个输出少掉的 0.04，第一个权重的量化目标就变成了 $0.43+0.04=0.47$。这时选 0.5，下一层的输出反而更接近原来的结果。 这就是 Error Feedback。已经量化的权重产生的误差，会改变其他权重的量化目标。

**YAQA 怎么知道该补多少？**

上面两个输出直接相加，所以补偿系数是 1。但是实际系数不会都是 1，而且 Transformer 有很多层。我们可以通过 Calibration 阶段的前向传播和反向传播收集统计量。

| 统计量 | 怎么得到 | 反映什么 |
| --- | --- | --- |
| Input Fisher | 前向传播收集输入激活 | 不同输入维度之间的相关性 |
| Output Fisher | 反向传播收集该层输出的梯度 | 不同输出维度的变化如何共同影响最终预测 |

简化后可以写成

$$
F_{\rm in}\approx \mathbb E[xx^\top],\qquad F_{\rm out}\approx \mathbb E[gg^\top]
$$

其中 $g$ 是模型预测结果的对数概率对该层输出的梯度。

YAQA 利用这两个矩阵近似完整模型 KL Divergence 对当前层权重的 Hessian，从而估计量化误差应该往哪个方向补偿、补偿多少。

后面我们会对两个 Fisher 因子分别做 LDL 分解，得到输入侧的补偿矩阵 $L$ 和输出侧的补偿矩阵 $U$。输入侧取下三角矩阵 $L$，输出侧转置得到上三角矩阵 $U$。用 $E=W-\hat W$ 表示原始权重和量化后重建权重的差，下一轮的量化目标为

$$
W_{\rm target}=W+EL+UE+UEL
$$

- $EL$ 沿水平方向，用同一行其他列的误差做补偿。只考虑输入侧时，就剩下前面 LDLQ 里的 $W+EL$。
- $UE$ 沿垂直方向，用同一列其他行的误差做补偿。上面加回去的 0.04 就来自这一项。
- $UEL$ 是两个方向共同作用的交叉项。

Lalamo 传入校准统计量 `preconditioner` 后，有两种执行方式。

- **Blockwise** 从右下角开始，沿反对角线逐批量化，用已量化 Block 的误差修正后续 Block。用于 Int 和 Lloyd-Max。

- **Fixpoint** 先量化整个矩阵，再反复计算 $E$，按上式更新目标、重新量化。用于 MLX 和 Microfloat。

![左侧为 Blockwise，从右下角开始沿反对角线逐批量化。右侧为 Fixpoint，量化整个矩阵、算误差、更新目标，循环到结果不再变化。](pics/uzu-yaqa-order.svg)

在 d3-flash-M 的 INT4 G64 实验里，Transformer 矩阵从 RTN 改用 YAQA 后，平均 Teacher KL 从 0.07883 降到 0.00938。Qwen3.5-9B-Ambient 的视觉编码器也用 YAQA 做 INT8 量化。Qwen4 是否用了 YAQA 或 LDLQ 还无法确认。

### Part 4. Trellis Quantization

前面 Sushi 已经介绍过 Trellis Quantization 的基本原理。Uzu 同样通过 Sliding Window 复用相邻权重的编码，但在初始状态的存储、位宽的组成以及 Computed Codebook 的实现上有所不同。下面主要介绍这些区别。

初始状态有 **3 种存法**，其中 Tail-biting 在 Uzu 里又有 **2 种编码方式**。推理时用 Computed Codebook 从编码还原权重，离线量化时用 Trellis Search 从权重反过来找编码。

#### 4.1 初始状态怎么存？

从第二个窗口开始，每一步都能复用上一个窗口里的部分 bit。第一个窗口缺的 bit 从哪里来？

| 方法 | 第一个窗口怎么得到 | 代表模型 |
| --- | --- | --- |
| **Continuous（按行连续编码）** | 每行开头存一个完整的 16-bit 窗口，行内后续每步只存新移入的 bit。 | Qwen3.8-Flash-Next-S-small-experimental |
| **Restart（分块重启）** | 每 64 或 128 个权重存一个完整的 16-bit 窗口。每块都能独立解码，但要多存几次初始状态。 | d3-flash-S 和 Flint-S 都用到了 Restart-64 |
| **Tail-biting（首尾相接）** | 和 Sushi 一样，从这段编码的末尾补齐第一个窗口，省掉单独存储初始状态的开销。 | Qwen4-35B-A3B-S、Muse-Glimmer-1.5-30B-S |

![Continuous 每行存一个 16-bit 窗口，Restart 每 64 或 128 个权重存一个，Tail-biting 用编码末尾的 bit 补齐第一个窗口。](pics/uzu-trellis-initial-state.svg)

#### 4.2 每个窗口新增的 bit 怎么分？

Sushi 的 PAIR1 每步解码 2 个权重，Uzu 的 Tail-biting 每步解码 4 个。一个 $16\times16$ 的 Tile 一共需要 64 步。

- **Coarse Bits** 是每步移入窗口的 $C$ 个 bit，4 个权重共用。
- **Fine Bits** 是每个权重单独分到的 $F$ 个 bit，只修正这个权重，不进入窗口。

每步一共存 $C+4F$ 个 bit，解码出 4 个权重，所以编码的平均位宽为

$$
\mathrm{BPW}=\frac{C+4F}{4}=\frac{C}{4}+F
$$

`matmul_b.rs` 里按有没有 Fine Bits 区分这两种编码。Qwen4-35B-A3B-S 第 6 层的 Expert 14 两种都用到了。

| 编码方式 | 每步怎么分配 | 平均位宽 | 对应的权重 |
| --- | --- | --- | --- |
| **Coarse Only**（ $F=0$ ） | 4 个权重共用 8 bit | $8/4=2$ bpw | Gate + Up |
| **Coarse + Fine**（ $F>0$ ） | 共用 6 bit，每个权重再分 2 bit | $(6+4\times2)/4=3.5$ bpw | Down |

![每一步解码 4 个权重。Coarse Bits 移入窗口，由 4 个权重共用；Fine Bits 每个权重各有一份，不进入窗口。](pics/uzu-coarse-fine-bits.svg)

为什么 3.5 bpw 的窗口比 2 bpw 还小？窗口大小只看 $C$。 $C\leq 6$ 时用 24-bit 窗口，否则用 32-bit 窗口。3.5 bpw 每步新增 14 bit，只有 6 bit 移入窗口。

#### 4.3 Computed Codebook 怎么把编码还原成权重？

和 Sushi 一样，Uzu 用固定的函数直接算出码本里的值，省掉整张表的存储空间。

先看 **Coarse Only**。取 Qwen4-35B-A3B-S 第 0 层 Expert 0 的 Gate + Up 的第一个 Tile。它用的是 2 bpw，窗口有 32 bit，每步新增 8 bit。

![Tile 编码以 B9 D3 1D 开头，以 5D 9F 38 结尾。Window 0 由末尾的 5D 9F 38 和开头的 B9 组成，之后窗口每次右移 8 bit，依次读入 D3 和 1D。](pics/uzu-sliding-window.svg)

第一个窗口的 `5D 9F 38` 来自 Tile 末尾，`B9` 来自开头。第二个窗口沿用 `9F 38 B9`，再移入 `D3`。

Uzu 根据当前位置选取一个常数，对窗口做整数哈希。把结果拆成 4 个字节，就得到 4 个整数 $q_i$。

```rust
let h = state.wrapping_mul(HASH[phase]);
return (h & 0x87878787).wrapping_mul(0x11).wrapping_add(h).to_le_bytes();
```

每个 $q_i$ 减去 Center，再乘 Code Scale 和当前行的 Row Scale，就得到旋转后的权重。

$$
\hat w_i=(q_i-\mathrm{Center})\times S_{\mathrm{code}}\times S_{\mathrm{row}}
$$

这里 $\mathrm{Center}=32347/256$， $S_{\mathrm{code}}\approx 0.01878815$， $S_{\mathrm{row}}=0.02734375$。

![Window 0 的 5D9F38B9 经过整数哈希得到 182、152、134、26，减去 Center 再乘两个 Scale，得到 4 个重建权重。](pics/uzu-decode.svg)

| Window | 4 个整数                  | 重建后的 4 个权重                              |
| ------ | ---------------------- | --------------------------------------- |
| 0      | `[182, 152, 134, 26]`  | `[0.02859, 0.01317, 0.00393, -0.05156]` |
| 1      | `[134, 157, 238, 155]` | `[0.00393, 0.01574, 0.05736, 0.01472]`  |

**Coarse + Fine** 多了逐个修正的过程。以 3.5 bpw 为例，窗口先生成 4 个粗略值 $c_i$，每个权重再用自己的 2 个 Fine Bits 选一个修正量，加上 0、4、8 或 12，得到 $q_i$。之后同样用这一档的 Center 和 Scale 还原权重。Qwen4-35B-A3B-S 第 6 层 Expert 14 的 Down 就用这种方式解码。

#### 4.4 Trellis Search 怎么选出这串编码？

离线量化时，已知原始权重，怎么选每步新增的 bit，才能让整段权重的重建误差尽可能小？

**Viterbi Search** 和前面 Sushi 的思路一样。相邻窗口有重叠，这一步怎么选会影响下一步。两条路径在同一步到达相同的窗口状态，后面能选的编码就一样，只需保留累计误差较小的那条。最后从误差最小的终点回溯，得到整串编码。

![两条路径到达同一个窗口状态，后面能选的编码相同，所以保留累计误差 0.05 的路径，丢弃 0.09 的路径。](pics/uzu-viterbi-merge.svg)

为了让首尾相接，QTIP 先把权重序列循环移动半段，跑一次 Viterbi，确定首尾共用的 bit。再恢复原顺序，固定这些 bit 重新搜索。代表模型有 QTIP 团队发布的 Llama-2-7b-QTIP-2Bit。

Qwen4-35B-A3B-S 的模型文件能确认它用了 Tail-biting。Mirai 没有公开这一步的搜索代码，是否也跑了两次 Viterbi 还无法确认。

### Part 5. Quantization-aware Distillation

QAT 在训练时考虑量化误差。用 Teacher 的输出指导量化模型继续训练，就是量化感知蒸馏。

- **固定编码时**，调整 Scale 和 Zero Point 就能改变重建值。Trellis 还可以冻结 Codes，只训练 Row Scale 和 Norm，或在分类任务里一起训练决策头。
- **权重也参与训练时**，一种做法是用直通估计器传递舍入操作的梯度，Muon 更新权重，AdamW 更新 Scale 和 Zero Point。

有些版本只做 PTQ。Qwen4 的模型卡 确认 PTQ 后还做了蒸馏，没说明更新了哪些参数。

# lithos-metal

lithos-metal 采用 Weight-only Post-Training Quantization（PTQ），直接根据权重本身的数值分布计算量化参数，不需要额外的 Calibration Dataset。

## 1. Quantization Pipeline

![lithos-metal 打包时先选格式和要量化的矩阵，再分组、算 Scale 和 Bias、舍入截断，最后打包。被 --quantize-keep 排除的矩阵保留原精度。](pics/lithos-quantization-pipeline.svg)

## 2. 支持哪些量化方法？

| 量化方法 | Group Size | Scale |
| --- | ---: | --- |
|INT4 Affine|默认 64|BF16 Scale + BF16 Bias|
|INT8|32|FP16 Scale|
|FP8 E4M3|整个矩阵|FP32 Scale|
|NVFP4|16|FP8 Group Scale + FP32 Global Scale|

![NVFP4 每 16 个权重一组，INT8 每 32 个一组，INT4 Affine 默认每 64 个一组，FP8 E4M3 整个矩阵共用一个 Scale。](pics/lithos-quantization-groups.svg)

lithos-metal 允许用户通过两个参数指定量化策略。

- `--quantize` 指定目标量化格式。
- `--quantize-keep` 指定哪些矩阵保留原始精度。

例如官方发布的 [Qwen3.8-27B-DSpark-NVFP4](https://huggingface.co/LithosAI/Qwen3.8-27B-DSpark-NVFP4)，其中 37 个矩阵使用 NVFP4，Markov W1 保留 BF16，Normalization 和 Confidence 相关参数保留原始精度。

目前在公开代码中没有发现基于 Fisher、KL Divergence 或 Hessian 自动分配位宽的算法，也没有发现类似 LDLQ、YAQA 的误差反馈机制。

# Splash

目前在 Splash 的公开代码里没有找到独立的通用离线量化 Pipeline。和量化相关的实现主要有三部分。

- **Weight Repacking** 重新排列已有量化模型的权重，适配 Metal Kernel。
- **加载时量化** 开启 `--weights auto` 后，部分 BF16 / FP16 权重会转成 Q8_0。DFlash Draft Model 的 BF16 投影矩阵默认就会转成 INT4 Affine，每 64 个权重一组。
- **运行时量化** 部分 Prefill Kernel 会把 Activation 动态量化成 INT8，KV Cache 也可以单独选择量化格式。

![加载权重时，已量化的权重只做 Repack，部分浮点权重转成 Q8_0，Draft 投影矩阵转成 INT4 Affine。推理时 Activation 可以动态量化成 INT8，KV Cache 默认用 INT8。](pics/splash-quantization-stages.svg)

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

<a name="fisher-estimation"></a>

## Fisher Information Matrix 是怎么得到的？

假设给量化前的模型（Teacher）一道二选一的题，它给 A 的概率是 80%，给 B 的概率是 20%。我们关心的是：**如果把几个权重稍微改一点，模型给 A 和 B 的概率会变多少？**

先看 A。对 $\log p_A$ 做一次反向传播，就能得到一组梯度 $g_A$。其中每个数对应一个权重，绝对值越大，说明单独微调这个权重时，A 的对数概率变化越大。对 B 也做一次，就得到了 $g_B$。

接下来，把每个答案的梯度写成列向量，乘以它自己的转置，再按 Teacher 给出的概率加权平均：

$$
F=0.8\,g_Ag_A^\top+0.2\,g_Bg_B^\top
$$

为什么要这样乘？看矩阵的**对角线**，每个梯度都被平方了。即使同一个权重让 A 的概率上升、B 的概率下降，这两种影响也不会在平均时相互抵消。**非对角线**则记录两个权重的梯度乘积，能帮我们判断：两个权重一起舍入时，它们对答案概率的影响会相互放大，还是相互抵消？

选项少时，可以像上面这样逐个计算。如果要预测下一个 Token，候选项可能有几万个，就可以按 Teacher 给出的概率抽样，只对抽到的 Token 计算 $g_i g_i^\top$，再对多次抽样和多条校准数据取平均，估计出 Fisher。矩阵太大时，还可以用 Fisher Sketch 压缩这些统计量，用来比较不同舍入组合对模型输出的影响。
