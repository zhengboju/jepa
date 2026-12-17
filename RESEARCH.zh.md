# 孙俊涵“解决 JEPA”：证据、可复现部分和未决问题

核查日：2026-12-17，中国标准时间。技术结论以作者原帖、原论文、官方代码和模型卡为先；社区仓库只为**其自身做过什么**提供证据。这里的“没有找到”不等于证明其不存在。未把点赞、截图、模型名猜测或公司估值当技术验证。

## 第一层：作者到底说过什么？

[12 月 13 日 X 原帖](https://x.com/DavidSunok47/status/2132123317746499813)（署名 DavidSunok47，14:39:46 UTC，即北京时间 22:39:46；可用[公开文本镜像](https://api.fxtwitter.com/status/2132123317746499813)核对）。帖文做了三件事：声称已解决 JEPA，联系到多模态，承诺开源。**帖文本身没有定义「解决」、没有指标、模型结构、训练数据、代码版本或权重链接。** 因此，至少要拆成三种可证伪的命题：训练是否抗坍缩；学习的表示能否稳定控制；是否能把此前没见过的语言/模态组合变成正确动作。第一个不能推出后两个。截至本次检索，未核实到与这一整套声明一一对应的作者正式发布包。可继续查 [本人 GitHub](https://github.com/DavidSunok)、[实验室](https://github.com/zju3dv)、[本人 Hugging Face](https://huggingface.co/DavidSunok) 和 [X](https://x.com/DavidSunok47)。

## 第二层：作者团队已经公开了什么？

| 对象 | 技术与可验证资产 | 不能由它得出的结论 |
|---|---|---|
| [INTACT 论文](https://arxiv.org/abs/2607.26056) / [官方代码](https://github.com/zju3dv/INTACT-JEPA) | 从带动作而不带奖励的轨迹学习两种意图：局部实际转移和“当前→未来目标”。同一动作头解释两种意图；Direct 模式不在线搜索，另有带搜索/校验的模式。v2 含 episode-disjoint 与 corrected evaluation 附录。 | 图像目标不是自然语言目标。正向预测指标也不是机器人成功率。 |
| [SADL 论文](https://arxiv.org/abs/2611.21596) / [代码](https://github.com/zju3dv/SADL) / [项目页](https://zju3dv.github.io/SADL/) | 区分编码器输出 H 和投影器输出 Z。Z 看起来正常不代表 H 没有退化。用 Z 的正则满足度和激励定义需求；用 H 的激励和到 Z 的正则化典型相关定义供应。只在供应小于需求时罚 H，需求侧停梯度。作者报告：十个种子的特定设置下，坍缩比例由 50% 降到 0%。 | 不是“任何数据/架构/超参均不坍缩”的证明，更不是开域多模态推理结果。 |
| [HF 已发布权重和数据，固定版本](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156) | 可下载四任务/单任务、INTACT/LeWM、多种子权重、训练配置、动作统计和校验和。此版模型卡四任务 Direct 在 PushT 为 85.7±0.9%，四任务均值 94.8±0.4%；Guarded A 是另一规划器，不混用。 | 此处是作者报告，非本机实测。不要把其他论文表格、其他判分协议或模拟器与这个值横比。 |
| [CLEAR-LeWM](https://github.com/zju3dv/CLEAR-LeWM) | 为 LeWM 兼容模型提供可审计评测；应锁定目标、历史动作可见性、初始状态、判分口径，区分 official/moderate/strict。 | 不等于新训练算法。仅公布最高成功率而不给评测版本不可核验。 |

**官方设置与资源。** 核对[官方入口](https://github.com/zju3dv/SADL/blob/main/train.py)及[固定版训练配置](https://huggingface.co/DavidSunok/SADL/blob/d44b6a05eeebe8e6c3440f038cb549b058c8c156/checkpoints/intact/four_task/seed3072/pusht/training_config.json)：4 GPU × 64 窗口、全局 batch 256、8 帧、帧间隔 5、224×224、latent 192、BF16、学习率 5e-4。官方入口拒绝只传两个 GPU ID，且共享归一化统计；直接梯度累积不是等价替换。官方四个 HDF5 合计约 260 GB 十进制（约 242 GiB；仅文件，不含缓存），PushT 单文件约 46.3 GB。本机跑的是另一份公开的 Push-T 示范集，不冒充原设置。

## 第三层：开源社区怎么解释，证据有多强？

| 一手对象 | 这份材料真正支持的内容 | 主要陷阱 |
|---|---|---|
| [hhxpoint/solved-jepa](https://github.com/hhxpoint/solved-jepa) | 中文时间线、讨论截图、相关论文对照和核验清单；作者标注其调查截至 12 月 14 日。 | 资料归档不是模型。截图中关于 SOTA 的说法不能补上缺失的定义、训练集和评测。 |
| [vanwayplus/open_solved_jepa，12-16 固定版本](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523) | 第三方把所谓“Platonic INTACT”解释成先学视觉－动作，再用冻结语言特征对齐**视觉潜变量的变化方向**（中心化 CKA / cosine）。报告其 20-shot LIBERO-40 的该变体 46.7%，静态帧对齐 17.5%；同时报告单向示范不足以支持反义动作。 | 论文作者未在原帖确认这套配方。仓库中的“泄露配置”、18M、H200 时延以及对原方案的归因不作事实采信。转述结果未经本地独立复测；检索/余弦好不保证闭环成功。 |
| [RoboTwin 独立实验，12-16 固定版本](https://github.com/sudomarcma/jepa-flow-robotwin/tree/cf2973dfb1e3b075429ddf81bb0eb7fa8df7777d) | 其项目介绍报告冻结 V-JEPA 2 + flow matching，在 RoboTwin 双臂任务中 easy 48%、hard 6%（0-aug，合计 200 回合）。 | 不同视觉骨干、任务和训练算法，是泛化压力测试，不是原作者配方的验证。 |
| [Roll-JEPA，12-17 固定版本](https://github.com/teee000/Roll-JEPA/tree/511aa34d191219a7b58aa67f7926df131a60f659) | 另一团队报告时间分解潜变量预测，LIBERO 40 任务最佳检查点 1934/2000 成功。推理使用腕部图像、末端位姿和任务 ID；预测器只用于训练。 | 明确给 task ID，不等于陌生自然语言指令泛化。最佳检查点不是所有种子的均值。不能拿这个 96.7% 与上一行或本文实验排名。 |

**相关但不是同一工作。** [LeJEPA](https://arxiv.org/abs/2511.08544) 可作端点正则参考；[LeWorldModel](https://github.com/lucas-maes/le-wm) 可作动作条件前向模型及规划参考；[Platonic Reasoning](https://arxiv.org/abs/2611.41696) 可作跨模态表示对齐参考。它们不是孙俊涵十二月方案的公开规格。

## 我们确实训练了哪部分？

[训练代码](train.py)、[数据准备](prepare.py)、[闭环评测](rollout.py)，本机结果见 [README](README.md)。从零训练视觉、动作与表示模型；算法实现覆盖 SADL 论文第 3 节公式的供需门控和 INTACT 风格共享动作头，但用方差目标替代 SIGReg、CNN 替代作者骨干、缩短窗口。没有语言训练、没有官方共享 BN，也没有声称得到论文成绩。

**预先建议的验收顺序：**（1）优先用官方权重在相同数据和评测器建立正对照，确认观测/动作方向、历史因果性和 success 判分；（2）给同种子同数据的 BC、无 supply、有 supply 模型做配对闭环，至少三个训练种子，每种子至少 100 个固定初始状态，报告每种子结果；（3）模型能控制之后，才接语言支路，使用真正含多任务、双向操作和指令的示范，按任务组合而非随机帧留出；比较正确指令/打乱指令、静态对齐/位移对齐、是否提供 task ID。只把**没见过的指令真的改变闭环行为**视为语言接入证据；任务成功不能用相关性指标替代。
