# 面向大模型 Agent 的机器人执行接口

[![tests](https://github.com/YanK1n9/robot-agent-runtime/actions/workflows/tests.yml/badge.svg)](https://github.com/YanK1n9/robot-agent-runtime/actions/workflows/tests.yml)

让大模型通过少量带类型的技能控制机械臂，并在动作失败时告诉它**为什么失败**。物体由两台仿真 RGB-D 相机识别定位。项目在 LIBERO（MuJoCo）和 Isaac Lab（GPU 并行）两个仿真后端上检验两件事：这种反馈能否让模型从物体移位、掉落和定位误差中恢复；遇到规则难以穷举的任务时，大模型是否强于人写规则。在此基础上，用仿真自动标注的数据微调了一个小型视觉语言模型，检查 Agent 是否误报完成。

![物体中途掉落后，Agent 用相机重新定位并完成任务](media/camera-sheet.png)

[演示视频](media/camera-dropped.mp4)：罐头在搬运中掉落，Agent 收到 `lost_object` 后重新观察，先放好另一件物品，再捡回罐头。右侧是两台相机的识别结果。

## 完成检查：微调小型视觉语言模型

开放任务中，大模型最主要的失败是事情没做对却宣布完成。这一轮给它加一个独立检查：Agent 调用 `done` 时，检查器看两张相机图片和对话，逐个物体判断“用户要不要”和“在不在篮子里”，由代码比对两列答案。不一致就退回，并列出下一步该做什么，最多退回两次。

**数据与训练** 在 Isaac Lab 中随机摆放物体，等物理稳定后由仿真器给出标签，共 4000 个训练场景、400 个验证场景，每个场景两张图片。用 LoRA（秩 16，冻结视觉部分）微调 Qwen3-VL-2B，1000 步，约 73 分钟，显存上限 5 GB。训练只用随机场景，没有用机器人运行记录；训练指令不含“饮料”和“乳制品”两类说法；事后检查发现，约 0.2% 的合成文本物品名里带有相关词，未清除。

**留出对照** Qwen3-30B-A3B 作 Agent，2 个物体组合 × 10 个新布局 × 5 类任务，指令说法也是新的，每种方法 100 回合，共 400 回合。

| 方法 | 语义 | 受阻 | 称重 | 备选 | 改口 | 成功 | 误报完成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 不检查 | 13 | 20 | 12 | 20 | 15 | 80/100 | 20 |
| 30B 自查，不用微调模型 | 12 | 19 | 6 | 11 | 18 | 66/100 | 31 |
| 只用微调模型检查 | 10 | 20 | 16 | 20 | 20 | 86/100 | 8 |
| **分工检查** | 14 | 20 | 12 | 20 | 19 | **85/100** | **11** |

分工检查：篮中物品始终由微调模型判断；用户点名物体时，意图也由它判断，没有点名时（如“所有乳制品”）交给 30B。

- **成功率没有明确提高** 这是预先指定的主要比较：分工检查比不检查高 5 个百分点（95% 区间 −1–10），7 胜 2 负，p = 0.18。
- **误报完成减少** 从 20 次降到 11 次，差 9 个百分点（3–16），p = 0.02。这是次要指标，未做多重比较校正。
- **微调有必要** 让 30B 自查反而有害，成功率比不检查低 14 个百分点（4–24）：它常把做对的结果判错，Agent 随后把篮子改坏。
- **分工没有胜过单用微调模型** 两者总成绩接近（85 对 86，区间 −7–5）。分工在语义类多 4 个，称重类少 4 个。
- **瓶颈转到了补救** 分工检查首次检查时，18 个错误场景全部查出，82 个正确场景只误判 1 个。但查出后只补救成功 3 个。其余 15 个中，8 个是放错的物体在篮子里找不到抓法，5 个是放置动作报告成功、物体却没进篮，2 个是目标够不着或相机没认出。剩下的 11 次误报都发生在两次退回之后，Agent 仍坚持宣布完成。若此时改为上报“未完成”，这 11 次都能避免；这是事后分析，没有单独实验。

**离线验证**（400 个未见场景）

| 检查器 | 判断准确率 | 误判正确场景 | 漏掉错误场景 |
| --- | ---: | ---: | ---: |
| Qwen3-VL-2B 原始模型 | 43.8% | 81.7% | 25.7% |
| 30B 读相机识别结果 | 69.0% | 44.6% | 18.4% |
| 相机识别结果 + 已知正确目标 | 91.5% | 14.5% | 2.9% |
| **微调后的 2B** | **99.0%** | 1.6% | 0.5% |

若全部意图都交给 30B、只让微调模型看篮子，在前 100 个场景上准确率为 69.0%，误判 55.1% 的正确场景，[数据](runs/checker/split-a-100.json)。问题出在意图：30B 只在 49% 的场景中给出完全正确的物品清单。因此点名物体的请求仍由微调模型判断。

**没有解决的泛化问题** 微调模型学会了看篮子，却没有学会没训练过的类别词。遇到“饮料”“乳制品”，三个版本给出完全正确物品清单的比例都不超过 8%；加入 30B 生成的类别训练文本（版本 A，即正式实验所用），或让它先描述物体再判断（版本 B），都没有改善。分工方案就是看到这一结果后设计的，因此“饮料”和“乳制品”对它不算从未见过的测试类别。

**运行记录** 实验中断过三次，协议、技能、提示词和评分都没有改：190 回合时一个环境的物理发散，拖垮整批，之后加入环境隔离（[改动](runs/isaac-checker/resume.patch)）；358 回合时有 42 个回合因模型服务超时而没有结果；补跑又因服务变慢而中止，重启服务后补齐。修代码时已看到前 190 回合的中途结果。

## 迁移到 Isaac Lab

同一套技能、提示词、评分代码和识别网络，换到 Isaac Lab 3.1 的 GPU 并行后端上重做对照。两轮都用相机定位，布局没有在开发中用过，物体沿用 LIBERO 的网格、贴图和碰撞形状。**LIBERO 上的主要结论都复现了。**

![Isaac Lab 中并行执行的开放任务](media/isaac-sheet.png)

演示视频：[九个开放任务并行](media/isaac-open.mp4)

**扰动恢复**（Qwen3-8B，3 个任务 × 8 个布局，每格 24 回合，共 432 回合）：

| 方法 | 无扰动 | 抓取前物体被移走 | 搬运中掉落 | 相机总计 | 仿真定位总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 一次性计划，不看结果 | 24/24 | 0/24 | 0/24 | 24/72 | 24/72 |
| **闭环，反馈失败原因** | 24/24 | 22/24 | 20/24 | **66/72** | 69/72 |
| 一次性计划 + 人写的重试规则 | 23/24 | 21/24 | 16/24 | 60/72 | 62/72 |

- **闭环 vs 一次性计划**（预先指定的主要比较）有扰动时高 87.5 个百分点（95% 区间 79.2–95.8），42 胜 0 负。
- **闭环 vs 人写规则** 有扰动时高 10.4 个百分点（−2.1–22.9），差异不明确。
- **相机 vs 仿真定位** 闭环低 4.2 个百分点（−9.7–1.4），未见明显差异；样本量不足以证明两者等同。

**规则难以穷举的任务**（Qwen3-30B-A3B，每格 20 回合，受阻类 19，共 396 回合）：

| 方法 | 语义 | 受阻 | 称重 | 备选 | 改口 | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 一次性计划 + 重试规则 | 12 | 0/19 | 5 | 10 | 0 | 27/99 |
| 同上，并会挪开障碍物（专家规则） | 12 | 17/19 | 5 | 10 | 0 | 44/99 |
| **大模型逐步决策** | 10 | 19/19 | 19 | 20 | 18 | **86/99** |
| 混合：规则处理失误，大模型分批规划 | 10 | 17/19 | 14 | 20 | 18 | 79/99 |

- **逐步决策 vs 专家规则**（预先指定的主要比较）高 42.4 个百分点（34.3–50.0），44 胜 2 负。LIBERO 上是 45 个百分点。
- **混合 vs 专家规则** 高 35.4 个百分点（26.0–44.4）。混合比逐步决策低 7.1 个百分点（−13.0–0.0），12 负 5 胜，方向与 LIBERO 相同，但证据较弱。
- **优势不在语义理解** 语义类四种方法成绩接近。逐步决策的 13 次失败中，8 次是漏掉黄油这种乳制品，模型却宣布完成。
- **少了一个场景** 一个受阻布局生成失败，四种方法都没有启动，因此计 99 个场景而不是 100 个。若把它对所有方法都算作失败，主要差距为 42 个百分点。

**识别网络零样本迁移** 网络只用 LIBERO 渲染图训练，直接用于 Isaac Lab 的画面：48 个未用过的布局、384 个物体无漏检，误检 2 次，水平误差中位数 2.2 mm，最大 6.9 mm。两边的网格和贴图相同，只有渲染器和灯光不同；灯光是在开发布局上选的，过亮或过暗时会漏检或误检。

**迁移中解决的问题** 薄盒子会穿过 4 cm 厚的桌面，改为实心桌体；扁平盒子在指间打滑翻转，对齐 LIBERO 的夹持力、指垫摩擦和扭转摩擦后解决；手臂资产自带的关节摩擦过大，使运动超时，按 LIBERO 调低。

更早的一轮 432 回合使用仿真定位和简化的方块、圆柱物体，且带有前两个问题：有扰动时闭环 61/72，一次性计划 0/72，人写规则 59/72；无扰动时闭环 24/36，低于规则的 31/36，失败集中在含高瓶和高盒的两个物体组合。[报告](runs/isaac-heldout/report.json)

## 实验三：规则难以穷举的任务

前两组实验里，人写规则已经足够，大模型没有优势。这一组换成需要理解语义、边做边获取信息或中途改变目标的任务。

5 类任务 × 2 个场景 × 10 个留出初始状态，每格 20 回合，共 400 回合。模型为 Qwen3-30B-A3B，物体由相机定位，指令说法与开发时不同。篮中物品必须与要求完全一致才算成功。

| 方法 | 语义 | 受阻 | 称重 | 备选 | 改口 | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 一次性计划 + 重试规则 | 11 | 2 | 3 | 10 | 0 | 26/100 |
| 同上，并会挪开障碍物（专家规则） | 11 | 13 | 4 | 10 | 0 | 38/100 |
| **大模型逐步决策** | 13 | 20 | 14 | 19 | 17 | **83/100** |
| 混合：规则处理失误，大模型分批规划 | 5 | 20 | 8 | 20 | 20 | 73/100 |

任务示例：语义“我渴了，把能喝的都装进来”；受阻，即目标被旁边的物体挡住；称重“两盒中有一盒是空的，只要没空的”；备选“拿不到黄油就拿牛奶”；改口“不要牛奶了，换成番茄酱”。实际指令为英文。

- **混合 vs 专家规则**（预先指定的主要比较）高 35 个百分点（95% 区间 26–44），43 胜 8 负。
- **逐步决策 vs 专家规则** 高 45 个百分点（37–53），46 胜 1 负。
- **混合 vs 逐步决策** 低 10 个百分点（−18 到 −2）。混合方案没有达到预期。
- **优势有一部分来自任务设计** 专家规则执行的是没有条件分支的一次性计划，天然无法处理改口，称重和备选也只能靠猜。若允许计划带分支，差距会缩小。
- **语义任务没有优势** 混合方案在这一类反而输给专家规则（5 比 11）。

混合方案的 27 次失败全是判断错误，没有一次是执行失败：12 次把称出来是空的盒子也放进篮子，9 次漏掉黄油这种乳制品，6 次把番茄酱当成饮料。它还有 25 次误报完成，有时明明把空盒放进了篮子，却说留在桌上。逐步决策的 17 次失败中，3 次是动作报告成功但物体没有留在正确位置，其余也是判断错误。

事后用已知答案的脚本跑同一批场景，成功 91/100，其中受阻类 13/20，低于两种大模型方法的 20/20。它使用固定的清障顺序，因此只是参考，不是上限。

演示视频：[用户改口](media/open-change.mp4) · [拿不到时换备选](media/open-fallback.mp4) · [先挪开障碍物](media/open-blocked.mp4)

## 实验一：相机定位下的闭环

13 个任务 × 3 个留出初始状态，每格 39 回合，共 936 回合。模型为 Qwen3-8B，成功与否由 LIBERO 官方判据决定。下表为相机定位的结果，末列是同一批场景改用仿真定位的总数。

| 方法 | 无扰动 | 抓取前物体被移走 | 搬运中掉落 | 相机总计 | 仿真定位总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 一次性计划，不看结果 | 39/39 | 2/39 | 2/39 | 43/117 | 41/117 |
| **闭环，反馈失败原因** | 39/39 | 37/39 | 36/39 | **112/117** | 114/117 |
| 一次性计划 + 人写的重试规则 | 39/39 | 37/39 | 37/39 | 113/117 | 115/117 |
| 同上，并检查物体是否进篮 | 39/39 | 37/39 | 37/39 | 113/117 | 115/117 |

- **闭环 vs 一次性计划**（预先指定的主要比较）两种扰动合计成功率高 88.5 个百分点（95% 区间 80.8–94.9），69 胜 0 负。
- **相机 vs 仿真定位** 闭环成功率低 1.7 个百分点（−5.1–1.7），未见明显差异；样本量不足以证明两者等同。
- **闭环 vs 人写规则** 0 胜 1 负，大模型仍未超过规则。
- **识别误差** 留出场景的 273 个物体无漏检、无误检，水平误差中位数 2.3 mm，最大 4.9 mm。

闭环在相机定位下失败 5 次：3 次是第一件物品掉落后先放第二件，随后忘记捡回第一件就宣布完成；1 次是牛奶盒没有进篮却误报完成；1 次是手臂反复到不了抓取位姿。

## 实验二：哪种反馈有用

使用仿真定位加噪声，另一组留出初始状态。

13 个任务 × 3 个留出初始状态 × 4 种条件，每组 39 回合，共 624 回合。

| 方法 | 无扰动 | 定位噪声 10 mm | 抓取前物体被移走 | 搬运中掉落 | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 一次性计划，不看结果 | 39/39 | 30/39 | 0/39 | 1/39 | 70/156 |
| 闭环，只反馈成功或失败 | 39/39 | 33/39 | 13/39 | 2/39 | 87/156 |
| **闭环，反馈失败原因** | 39/39 | 39/39 | 39/39 | 37/39 | **154/156** |
| 一次性计划 + 人写的重试规则 | 39/39 | 39/39 | 39/39 | 38/39 | 155/156 |

三种扰动合计 117 个相同场景的配对比较：

- **反馈失败原因 vs 一次性计划** 成功率高 71.8 个百分点（95% 区间 66.7–76.9），84 胜 0 负。这是预先指定的主要比较。
- **反馈失败原因 vs 只反馈成败** 高 57.3 个百分点（50.4–63.2），67 胜 0 负。
- **反馈失败原因 vs 人写规则** 低 0.9 个百分点（−2.6–0），0 胜 1 负。**在这些任务上，大模型没有超过简单规则**，而且每回合平均多用约 4.5 次模型调用。

只看成败时，典型失败是：物体掉落后，模型重新观察，却不重新抓取，反复尝试放置。它在 156 回合中有 38 次误报完成；反馈原因后降到 2 次。

剩余两次失败都在“奶酪和黄油放进篮子”的掉落条件下。一次是模型没有捡回奶酪就宣布完成；另一次是奶酪落在邻近物体旁，找不到无碰撞抓法。

## 结构

```text
大模型 ──工具调用──> agent.py     校验参数，维护对话，执行前两组实验的方法
                     hybrid.py    开放任务的四种方法，混合调度
                        │
                     skills.py    look / pick / place / put_down：抓取规划、避碰、称重、失败判定
                        │
                     control.py   20 Hz 末端位姿控制，受力停止，掉落检测
                        │
                     perception.py  两台 RGB-D 相机：分割网络认物体，深度图算位姿
                        │
                     sim.py       LIBERO / MuJoCo，故障注入，官方判据
                     isaac_world.py  Isaac Lab / Newton，同一接口，多环境共用一个 GPU 进程
                        │
                     challenges.py  开放任务的场景、指令和判据

checker.py           完成检查的提问、答案解析和比对
checker_data.py      在 Isaac Lab 中生成带标签的图片
checker_train.py     LoRA 微调与离线评测；checker_server.py 提供推理服务
```

- **接口** 失败时返回错误码、说明和测量值，例如 `lost_object`、`nothing_grasped`、`blocked`、`no_clear_grasp`。
- **抓取规划** 在 15° 间隔的朝向中，用分离轴检查手指和手掌与邻近物体的间隙；被挡时沿物体长轴平移抓取点。
- **执行** 底层用 robosuite 的操作空间阻抗控制器。下降时腕部受力超过 12 N 即停止并退回。
- **相机识别** 约 250 万参数的小型 U-Net 从零训练，数据是 3008 张自动标注的随机场景渲染图，另留 320 张测试，各类物体交并比 0.89–0.98。深度带噪声和缺失点，两视角点云融合后拟合水平外接矩形。
- **信息隔离** 相机模式下，技能只能读相机结果和本体传感；物体真值只用于注入故障和最终评分。测试会在技能读取真值时直接报错。
- **两个仿真后端** Isaac Lab 中每个环境一个线程，所有环境逐步同步推进；某个环境等大模型回答时，手臂保持原位，其他环境继续。力矩 100 Hz，物理 200 Hz。
- **模型服务** `llm_server.py` 提供兼容 OpenAI 格式的接口，支持批处理和前缀缓存，可在纯 CPU 上运行。

## 并行仿真

GPU：Isaac Lab，单张 RTX 6000 Ada，不渲染，环境内有机械臂、桌面、篮子和 7 件物体，手臂跟踪随机目标。

| 环境数 | 64 | 256 | 1024 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 控制步／秒 | 2480 | 9365 | 34199 | 80070 | 89169 |
| 显存（GB） | 1.3 | 1.4 | 1.6 | 2.5 | 3.8 |

测量时物体还是简化的方块和圆柱，每种规模只测一次。换成 LIBERO 碰撞形状后尚未重测。

CPU：LIBERO，不渲染，双路 Xeon 6530（128 个逻辑核），测量时机器上还有其他任务。

| 进程数 | 1 | 4 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 控制步／秒 | 87 | 347 | 1400 | 2838 | 5283 |
| 相对线性扩展 | 100% | 100% | 101% | 102% | 95% |

两者的控制频率相同，但物理步长和接触模型不同，只能作量级参考。

## 复现

依赖：LIBERO、robosuite 1.4.0、MuJoCo 3.3.7、PyTorch、transformers 4.57.6。以下命令在 Linux 上、项目根目录中运行，`LIBERO_ASSETS` 指向 LIBERO 资源目录。

相机渲染需要 OSMesa（Ubuntu 上为 `libosmesa6`）。若库不在系统路径中，把所在目录加入 `LD_LIBRARY_PATH`；缺少它时相机相关的测试和实验会报错。

前两组实验所用的代码与当前版本不同，复现时先切换到对应标签：相机实验用 `camera-results`，反馈实验用 `heldout-results`。实验三和 Isaac Lab 两轮实验的冻结代码在各自目录的 `code.tar.gz`。

```bash
export LIBERO_ASSETS=/path/to/libero-assets PYTHONPATH=. MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1
python -m pytest tests
python tests/rescore.py    # 用逐回合记录重算所有报告，并与已发布的报告比对

OMP_NUM_THREADS=32 python -m robot_agent.llm_server /path/to/Qwen3-8B &
export LLM_BASE_URL=http://127.0.0.1:8123/v1 LLM_MODEL=Qwen3-8B
python -m robot_agent.evaluate runs/heldout --workers 20    # 已完成的回合会跳过
python -m robot_agent.score runs/heldout
python -m robot_agent.throughput --output runs/throughput.json

# 相机识别：渲染数据、训练网络、测量误差、留出实验（仓库已带训练好的权重）
python -m robot_agent.render_training data/train.npz --jobs 52 --scenes 32
python -m robot_agent.segmenter data/train.npz models/segmenter.pt
python -m robot_agent.measure_perception 20 23 runs/camera-heldout/perception.json
python -m robot_agent.evaluate runs/camera-heldout --workers 28
python -m robot_agent.score runs/camera-heldout

# 开放任务：Qwen3-30B-A3B 的 FP8 权重先转成 bf16（约 57 GB），再启动服务
python -m robot_agent.dequantize /path/to/Qwen3-30B-A3B-FP8 /path/to/Qwen3-30B-A3B
OMP_NUM_THREADS=32 python -m robot_agent.llm_server /path/to/Qwen3-30B-A3B --batch-size 16 &
export LLM_MODEL=Qwen3-30B-A3B
python -m robot_agent.evaluate runs/open-heldout --workers 28
python -m robot_agent.score runs/open-heldout
```

每次推送时，GitHub Actions 会运行不依赖仿真的测试，并重算所有报告。`test_sim.py` 和 `test_isaac.py` 需要仿真环境，只能手动运行。

换用其他兼容 OpenAI 格式的服务时，设置 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`，并把协议中的 `model` 改成同名。目前只实测过本地 Qwen3-8B 和 Qwen3-30B-A3B。

### Isaac Lab

使用独立的 Python 3.12 环境，不需要安装 Isaac Sim。版本锁定在 `requirements-isaac.txt`；若镜像站没有 `ovstorage`，从 PyPI 官方源安装。资源文件由脚本生成或下载，不随仓库分发。

```bash
# 在 LIBERO 环境中导出物体；在 Isaac Lab 环境中下载机械臂
python -m robot_agent.export_objects assets/objects
pip install -r requirements-isaac.txt
python -m robot_agent.fetch_panda assets/franka

export PYTHONPATH=. CUDA_VISIBLE_DEVICES=0
python -m pytest tests/test_isaac.py
LLM_MODEL=Qwen3-8B python -m robot_agent.isaac_evaluate runs/isaac-camera --envs 96
LLM_MODEL=Qwen3-30B-A3B python -m robot_agent.isaac_evaluate runs/isaac-open --envs 64
python -m robot_agent.score runs/isaac-camera
python -m robot_agent.score runs/isaac-open --unbuildable isaac-1-58-blocked
python -m robot_agent.isaac_measure 60 68 perception.json
python -m robot_agent.isaac_throughput 1024
python -m robot_agent.isaac_demo open.mp4 --open --arm loop
```

`LLM_BASE_URL` 可用逗号分隔多个服务地址。

完成检查：数据生成在 Isaac Lab 环境中运行，其余在 LIBERO 所用的环境中运行。

```bash
python -m robot_agent.checker_data data/checker 100000 4000    # 训练场景
python -m robot_agent.checker_data data/checker 200000 400     # 验证场景
python -m robot_agent.checker_categories runs/checker/categories.json    # 需要先启动 30B 服务
python -m robot_agent.checker_train /path/to/Qwen3-VL-2B-Instruct data/checker runs/checker/adapter-a.pt \
    --epochs 2 --categories runs/checker/categories.json
python -m robot_agent.checker_server /path/to/Qwen3-VL-2B-Instruct runs/checker/adapter-a.pt &
export CHECKER_URL=http://127.0.0.1:8130 LLM_MODEL=Qwen3-30B-A3B
python -m robot_agent.isaac_evaluate runs/isaac-checker --envs 16
python -m robot_agent.score runs/isaac-checker
```

微调权重约 70 MB，没有放进仓库；正式实验所用版本的摘要记录在 `runs/isaac-checker/frozen.sha256`。

### 证据

完成检查证据：[协议](runs/isaac-checker/protocol.json) · [报告](runs/isaac-checker/report.json) · [逐回合记录](runs/isaac-checker/episodes) · [代码摘要](runs/isaac-checker/frozen.sha256) · [中途改动](runs/isaac-checker/resume.patch) · [离线验证与训练曲线](runs/checker)

Isaac Lab 证据：扰动恢复 [协议](runs/isaac-camera/protocol.json) · [报告](runs/isaac-camera/report.json) · [识别误差](runs/isaac-camera/perception.json) · [逐回合记录](runs/isaac-camera/episodes) · [代码摘要](runs/isaac-camera/frozen.sha256)；开放任务 [协议](runs/isaac-open/protocol.json) · [报告](runs/isaac-open/report.json) · [逐回合记录](runs/isaac-open/episodes) · [代码摘要](runs/isaac-open/frozen.sha256)；[吞吐数据](runs/isaac-throughput.json)

实验三证据：[冻结协议](runs/open-heldout/protocol.json) · [评分报告](runs/open-heldout/report.json) · [逐回合记录](runs/open-heldout/episodes) · [冻结时的代码摘要](runs/open-heldout/frozen.sha256) · [事后脚本检查](runs/open-heldout/posthoc_scripted.txt)

实验一证据：[冻结协议](runs/camera-heldout/protocol.json) · [评分报告](runs/camera-heldout/report.json) · [识别误差](runs/camera-heldout/perception.json) · [逐回合记录](runs/camera-heldout/episodes) · [冻结时的代码与权重摘要](runs/camera-heldout/frozen.sha256) · [网络测试](models/segmenter.json)

实验二证据：[冻结协议](runs/heldout/protocol.json) · [评分报告](runs/heldout/report.json) · [逐回合记录](runs/heldout/episodes) · [冻结时的代码摘要](runs/heldout/frozen.sha256) · [吞吐数据](runs/throughput.json)

## 局限

- **识别范围窄** 网络只认识训练过的 11 种物体，且每种只有一件；测试的物体和背景与训练相同，只是摆放不同。不能说明它能识别新物体或适应真实相机。相机标定视为准确。
- **只在仿真中验证** 没有真机，接触和摩擦误差未评估。
- **任务范围窄** 只有抓取、放入篮子和放回桌面。扰动只有三种，每回合最多一次；开放任务只有五类，语义类只有两种指令，场景只有两个。
- **模型少** 前两组只测了 Qwen3-8B，第三组只测了 Qwen3-30B-A3B，均为每个场景一次、贪心解码、关闭思考模式。两者任务不同，不能比较模型大小的影响。
- **反馈未细分** “失败原因”同时包含错误码、说明和测量值，没有分别测试哪一部分起作用。
- **Isaac Lab 部分** 物理用 Newton 后端，没有用 PhysX，也没有安装 Isaac Sim。任务是按 LIBERO 重建的，成功判据由本项目实现，不是官方判据。只用了与 LIBERO-10 相同的三个物体组合；开发中另外三个含高盒或高瓶的组合经常因第二件叠在第一件上而失败。GPU 物理不能逐位复现。开放任务的指令说法已在实验三用过，只有布局是新的。
- **完成检查** 只有两种语义指令，物体、相机和背景与训练相同；检查器不认识新物体，也没有在真实图片上测过。分工靠指令中是否出现“the 物体名”来判断，换一种说法就可能选错。
- **未覆盖** 策略训练、双臂和力控装配。

- **已知缺陷** 牛奶盒的顶部可能挂在手指上被带出篮子，放置动作仍报告成功。

运行记录：实验二在 400/624 回合时因进程池卡死而中断。之后只改了进程调度并续跑，协议、技能、提示词和评分代码未变，修改已附在代码摘要文件末尾。

## 许可证

[MIT](LICENSE)
