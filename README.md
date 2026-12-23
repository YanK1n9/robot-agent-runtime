# 面向大模型 Agent 的机器人执行接口

让大模型通过少量带类型的技能控制机械臂，并在动作失败时告诉它**为什么失败**。物体由两台仿真 RGB-D 相机识别定位。项目在 LIBERO 中验证：这种反馈能否让模型从物体移位、中途掉落和定位误差中恢复。

![物体中途掉落后，Agent 用相机重新定位并完成任务](media/camera-sheet.png)

[演示视频](media/camera-dropped.mp4)：罐头在搬运中掉落，Agent 收到 `lost_object` 后重新观察，先放好另一件物品，再捡回罐头。右侧是两台相机的识别结果。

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
大模型 ──工具调用──> agent.py     校验参数，维护对话，执行四种对照方法
                        │
                     skills.py    look / pick / place：抓取规划、避碰、失败判定
                        │
                     control.py   20 Hz 末端位姿控制，受力停止，掉落检测
                        │
                     perception.py  两台 RGB-D 相机：分割网络认物体，深度图算位姿
                        │
                     sim.py       LIBERO / MuJoCo，故障注入，官方判据
```

- **接口** 失败时返回错误码、说明和测量值，例如 `lost_object`、`nothing_grasped`、`blocked`、`no_clear_grasp`。
- **抓取规划** 在 15° 间隔的朝向中，用分离轴检查手指和手掌与邻近物体的间隙；被挡时沿物体长轴平移抓取点。
- **执行** 底层用 robosuite 的操作空间阻抗控制器。下降时腕部受力超过 12 N 即停止并退回。
- **相机识别** 约 250 万参数的小型 U-Net 从零训练，数据是 3008 张自动标注的随机场景渲染图，另留 320 张测试，各类物体交并比 0.89–0.98。深度带噪声和缺失点，两视角点云融合后拟合水平外接矩形。
- **信息隔离** 相机模式下，技能只能读相机结果和本体传感；物体真值只用于注入故障和最终评分。测试会在技能读取真值时直接报错。
- **模型服务** `llm_server.py` 提供兼容 OpenAI 格式的接口，支持批处理和前缀缓存，可在纯 CPU 上运行。

## 并行仿真

CPU 物理仿真，不渲染，双路 Xeon 6530（128 个逻辑核），测量时机器上还有其他任务。

| 进程数 | 1 | 4 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 控制步／秒 | 87 | 347 | 1400 | 2838 | 5283 |
| 相对线性扩展 | 100% | 100% | 101% | 102% | 95% |

## 复现

依赖：LIBERO、robosuite 1.4.0、MuJoCo 3.3.7、PyTorch、transformers 4.57.6。以下命令在 Linux 上、项目根目录中运行，`LIBERO_ASSETS` 指向 LIBERO 资源目录。

相机渲染需要 OSMesa（Ubuntu 上为 `libosmesa6`）。若库不在系统路径中，把所在目录加入 `LD_LIBRARY_PATH`；缺少它时相机相关的测试和实验会报错。

两组实验所用的代码与当前主分支不同，复现时先切换到对应标签：相机实验用 `camera-results`，反馈实验用 `heldout-results`。

```bash
export LIBERO_ASSETS=/path/to/libero-assets PYTHONPATH=. MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1
python -m pytest tests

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
```

换用其他兼容 OpenAI 格式的服务时，设置 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`，并把协议中的 `model` 改成同名。目前只实测过本地 Qwen3-8B。

实验一证据：[冻结协议](runs/camera-heldout/protocol.json) · [评分报告](runs/camera-heldout/report.json) · [识别误差](runs/camera-heldout/perception.json) · [逐回合记录](runs/camera-heldout/episodes) · [冻结时的代码与权重摘要](runs/camera-heldout/frozen.sha256) · [网络测试](models/segmenter.json)

实验二证据：[冻结协议](runs/heldout/protocol.json) · [评分报告](runs/heldout/report.json) · [逐回合记录](runs/heldout/episodes) · [冻结时的代码摘要](runs/heldout/frozen.sha256) · [吞吐数据](runs/throughput.json)

## 局限

- **识别范围窄** 网络只认识训练过的 11 种物体，且每种只有一件；测试的物体和背景与训练相同，只是摆放不同。不能说明它能识别新物体或适应真实相机。相机标定视为准确。
- **只在仿真中验证** 没有真机，接触和摩擦误差未评估。
- **任务范围窄** 只有把物体抓起放进篮子，扰动也只有三种，且每回合最多注入一次。
- **只测了一个模型** 每个场景一次，贪心解码。
- **反馈未细分** “失败原因”同时包含错误码、说明和测量值，没有分别测试哪一部分起作用。
- **未覆盖** GPU 并行仿真（Isaac Lab）、双臂和力控装配。

- **已知缺陷** 牛奶盒的顶部可能挂在手指上被带出篮子，放置动作仍报告成功。

运行记录：实验二在 400/624 回合时因进程池卡死而中断。之后只改了进程调度并续跑，协议、技能、提示词和评分代码未变，修改已附在代码摘要文件末尾。

## 许可证

[MIT](LICENSE)
