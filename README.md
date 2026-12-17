# Push-T JEPA：双 H20 训练实验

一个从零训练的视觉–动作模型和两个对照：`sadl`、`no-supply`、`bc`。INTACT 风格的动作头结合下一状态潜变量预测，SADL 版加入供需正则，采用方差 demand 而非原论文的 SIGReg。不是孙俊涵团队官方代码，不含语言训练。参见[证据与社区调研](RESEARCH.zh.md)。

## 首次运行：两张 GPU，各做 100 步离线短测

在已分配两张 GPU 的 Linux Bash 环境运行。建议 Python 3.11；主环境需要可用的 CUDA PyTorch 和 NumPy。

```bash
git clone https://github.com/zhengboju/jepa.git
cd jepa
bash smoke.sh
```

脚本保持当前 GPU 可见性，先检查两卡和 CUDA 线性代数，再准备数据。首次需要访问 [Push-T 原始仿真示范](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)（约 31 MB，校验 SHA-256）；若缺少解码依赖，脚本用 `venv` 在本目录安装，不重装系统的 PyTorch。只发布代码，不托管上游数据。无外网时：可用 `DATA=/已准备的数据目录 bash smoke.sh`（其中应有 `images.npy, actions.npy, ends.npy, split.json`，此前短测包中的 `data/` 即可）；或预置 `data/pusht.zip` 并使 `cv2`、`numcodecs` 在解释器中可导入。工作目录至少预留 0.5 GB。

卡 0 跑 `sadl`，卡 1 跑 `no-supply`，两者相同随机种子 7、相同采样和训练步数。输出在每次新建的 `smoke.XXXXXX/` 下；`SMOKE_OK` 表示两个作业都写出了 `best.pt` 和 `results.json`，不等于取得闭环成功。用 `tail -f smoke.XXXXXX/sadl.log` 查看对应作业。

## 在无显示器容器里评估已有短测权重（不重训）

```bash
bash evaluate_smoke.sh smoke.XXXXXX   # 替换为已有的短测目录
```

脚本创建独立的 `.venv-rollout-headless`，继承已有的 PyTorch、锁住当前 NumPy 版本，不清理旧 venv 或基础 conda 环境。使用 headless OpenCV 替代 gym-pusht 元数据中声明的 GUI 发行包；首次需能访问 pip 源。`HEADLESS_OK` 表示已确认 OpenCV 无 GUI 且模拟器能 reset/step。一旦环境通过检查，脚本用 CPU 回放专家动作，再跑两个模型各 30 回合，结果写到短测目录内新的 `eval.XXXXXX/` 中。

## 正式实验（可选，短测通过之后）

```bash
bash setup_rollout.sh
source .venv-rollout-headless/bin/activate
SEEDS='7 19 31' STEPS=8000 BATCH=128 WIDTH=32 RUNS=./gpu_runs bash run_h20.sh
```

每个种子先并行两种联合训练，再补行为克隆基线；每个模型另做 100 回合闭环评测。两卡是两个独立实验，不是一个 DDP 模型。换配置请用新 `RUNS` 目录，避免覆盖已有结果。必要时使用平台提供的持久化工作目录。

## 数据和自检

206 个仿真示范、25,650 帧，按**完整轨迹**固定分为 164/21/21。动作统计仅取训练轨迹；验证选择检查点，测试窗口与训练轨迹不重合。控制策略输入当前图和目标图，输出四步连续动作。

```bash
python -m unittest -v test_model
# 用自己的权重复测（替换路径）
python train.py --data data --out smoke.XXXXXX/sadl --eval-only
```

CPU 先导实验（1 个训练种子、600 步）中，SADL 测试动作 RMSE 25.65，无 supply 为 26.78，行为克隆为 25.59；三个模型在相同 30 个随机初态上均未达到 95% 目标覆盖阈值。不要把离线误差等同于闭环成功率。
