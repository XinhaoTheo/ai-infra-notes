# SGLang-Omni 学习笔记

SGLang-Omni — 基于 [SGLang](https://github.com/sgl-project/sglang) 的全模态（文本 / 图像 / 音频 / 视频）推理框架学习笔记。

## 资料

| # | 类型 | 标题 / 链接 | 笔记 |
|---|------|------|------|
| 1 | 仓库 | [sgl-project/sglang](https://github.com/sgl-project/sglang) | *待补充* |
| 2 | 文档 | [docs.sglang.ai](https://docs.sglang.ai/) | *待补充* |

## 笔记目录

*待补充* —— 后续按主题拆分：

- `overview.md` — 框架总览、与 SGLang 主干的关系
- `scheduler.md` — 调度器 / 请求生命周期
- `multimodal.md` — 多模态输入处理与 encoder 侧
- `stage-config.md` — StageConfig 拓扑与多阶段编排
- `new-model.md` — 新模型接入流程

## 阅读路线（待完善）

1. 先理清框架层（scheduler / relay / payload）与模型层的边界。
2. 跑通最小的单模态例子，对照请求在各 stage 之间的流转。
3. 再看多模态的接入方式与 StageConfig 拓扑。
