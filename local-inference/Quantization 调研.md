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
