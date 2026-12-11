# SU17 Agent

SU17 Agent 是一个基于多模态大模型（VLM）的具身无人机巡检与对话智能体：通过机载 RGB-D 相机实时观察环境、与用户多轮自然语言交互，并安全调度飞控完成探索、核查、测距与避障。

**核心设计原则**：模型负责视觉理解、空间推理、主动追问与汇报；确定性程序内核负责工具契约校验、三维避障与净空保护、飞控回执核对以及审计留痕。

> 当前在 **Isaac Sim 5.0 + PX4 v1.14.3 + Pegasus Iris** 写实仓库仿真环境（`warehouse_rich_photoreal_v4`）中完成端到端闭环验证，尚未接入阿木 SU17 实机。真机硬件与接口规格以阿木实验室[官方文档](https://docs.amovlab.com/su17/#/)为准。

---

## 核心能力

- **A5 飞行安全与避障保护**
  - **前向避障**：基于机载深度图构建局部滚动 3D 占用栅格，前进前与飞行中持续监测安全净空；遇障自动刹停、补拍新图并用红框标出障碍区域（`obstacle_roi`），支持立刻测距。
  - **上下方净空保护**：13 射线旋翼覆盖范围多区 ToF 测距阵列（中心 + 0.18 m 四点 + 0.36 m 八点，覆盖 0.28 m 桨尖半径，盲区 fail-closed），防止升降撞顶梁或压到下方货垛。
- **E3 连续多轮对话与中途播报**
  - 区分 `report`（中途播报阶段进展但不结束本轮，紧接着继续执行动作）与 `speak(stop_reason)`（明确标记 `completed` / `need_user_choice` / `blocked_or_limit` 结束本轮）。
- **E5 轻量空间场景记忆（Scene-Memory v2）**
  - 单步结构化输出附带 0–3 个可见物体短语 `seen`（零额外检测模型开销），结合 3D `range` 测距锚点与 `scan.views` 实时 Global-to-Ego 相对转向提示，并采用 3D-Mem 风格的方位多样性关键帧保留策略（在 6 图上下文窗口内同时留住近帧与全景关键帧）。
- **E6 主动具身消歧**
  - 面对缺少方位或编号的模糊指代（如多辆同类设备、多个同类货区），拒绝贪心结题：先环视排查周围候选，确认存在真实歧义后列出各候选方位与特征，通过 `speak(stop_reason="need_user_choice")` 请用户拍板。
- **A4 自动化多卡评测与带字幕视频渲染**
  - 配套 15 题贴近真实仓库巡检业务的考题库（[eval/exam_bank.json](eval/exam_bank.json)），覆盖通道巡检、货位盘点、高空/窄道/下方净空保护、防幻觉核查、中途播报、双轮主动消歧等能力；支持多卡并发实飞、确定性硬规则 + 真值锚定语义判分，以及每场自动渲染带对话字幕的 `demo.mp4`。

---

## 可用工具契约

| 类别 | 工具 | 说明 |
| --- | --- | --- |
| 视觉与测距 | `look` / `zoom` / `range` | 拍当前朝向新图 / 裁剪放大历史原图（`[0,0,1,1]` 可重看旧帧）/ 测量最新图中 `roi` 表面斜距与水平方位 |
| 机控运动 | `turn` / `forward` / `climb` | 原地转向（±170°）/ 沿当前航向前进（0.02–0.50 m）/ 原地升降（±0.02–0.50 m）；每次动作后自动回传新图与状态 |
| 安全控制 | `hover` | 立即停止运动并等待飞控确认定点悬停（不降落） |
| 用户交互 | `report` / `speak` | `report` 中途汇报并继续执行；`speak` 带 `stop_reason` 结束当前回合 |

> 无人机不提供左右横移或倒退接口；所有转向均以实际罗盘航向（NED）和 `scan.views` 相对转向角为准。

---

## 仓库目录结构

```text
su17-agent/
├── su17_agent/          # 智能体核心：对话循环、Qwen 客户端、工具契约、空间记忆、深度测距
├── integrations/        # Isaac Sim / PX4 SITL 桥接、13 射线 ToF、写实仓库生成、渲染与同步脚本
├── scenes/              # 写实仓库布局（warehouse_rich.json）与基础障碍物真值配置
├── eval/                # 15 题评测题库（exam_bank.json）、硬/语义判分器、多卡自动考场与离线 L1 验证
├── tests/               # 本地 CPU 单元测试（覆盖代理循环、记忆、碰撞、判分、桥接等）
└── docs/                # 设计文档、超参数清单、踩坑记录与考题说明
```

---

## 快速开始

### 1. 本地 CPU 单元测试与离线校验（无需 GPU / Isaac / PX4）

要求 Python 3.10+（桥接测试复用 NumPy / SciPy / Pillow）：

```bash
# 运行全部核心单元测试与 SITL 桥接测试
PYTHONPATH=integrations:. python -B -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=integrations:. python -B -m unittest integrations/test_sitl_bridge.py -v

# L1 离线测距与语义回归干跑
python -B eval/l1_offline.py --exports ../exports --dry-run
```

### 2. 同步代码到 GPU 服务器并运行自动化考试

项目支持一键将当前 Git `HEAD` 打包并同步至 `5090` / `5000pro` / `A800`：

```bash
# 打包并同步当前干净提交到目标服务器（如 5090 / 5000pro / A800）
python -B integrations/sync_server.py --host 5090
```

在服务器端查看空卡（`nvidia-smi`）后启动 L2 冒烟（4 题）或 L3 全量回归（15 题），加 `--render --stride 2` 会为每场生成带字幕的 `demo.mp4`：

```bash
# 示例（5090，GPU 3 跑 Qwen3.5-27B，GPU 4/5 并发跑仿真与渲染）
/data3/haowen/isaac-stack/py311/bin/python -B \
  /data3/haowen/px4-pegasus/runs/su17-agent-stage-<SHORT>/eval/run_exam.py \
  --stage-src /data3/haowen/px4-pegasus/runs/su17-agent-stage-<SHORT> \
  --suite l2 --repeats 1 --batch smoke \
  --qwen-gpu 3 --sitl-gpus 4,5 --render --stride 2 \
  --out-dir /data3/haowen/px4-pegasus/runs/su17-agent-exam-smoke-summary
```

### 3. 交互式对话 CLI（单场实飞调试）

```bash
python -B -m su17_agent \
  --exchange /path/to/private/mailbox \
  --audit /path/to/new-conversation.jsonl \
  --endpoint http://127.0.0.1:18035/v1 \
  --allow-motion
```

- 终端中一行一条自然语言消息，支持随时输入打断；`/stop` 立即悬停，`/quit` 退出。
- 单轮默认上限 36 步 / 900 秒，全过程实时写入 JSONL 审计日志；切勿对同一 `mailbox` 并发启动两个 CLI。

---

## 相关文档

- [Isaac Sim / PX4 仿真接入与安全约束](integrations/ISAAC_PX4.md)
- [Qwen 推理服务部署与联跑说明](integrations/QWEN_5090.md)
- [全部超参数与成对约束](docs/hyperparameters.md)
- [历次踩坑与经验教训](docs/lessons.md)
- [12 月 Demo 计划与阶段目标](docs/demo-plan.md)
- [历史演示（v0.2.0）](docs/demo/demo.mp4)｜早期受控双任务演示，模型权重、密钥与大体积原始运行数据不纳入 Git 版本管理。
