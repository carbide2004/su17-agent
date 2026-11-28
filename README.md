# SU17 Agent

SU17 Agent 是一个用多模态大模型与人连续对话、通过机载相机观察并请求飞控动作的无人机助手。**模型负责看图、决策、追问和汇报；程序只负责工具校验、安全授权和飞控回执核对。**

> 当前接入的是仓库 SITL 仿真中的 **Pegasus Iris**，尚未连接阿木 SU17 真机。真机硬件与接口以阿木实验室[官方文档](https://docs.amovlab.com/su17/#/)为准。

## 快速启动（对话 CLI）

```sh
python -B -m su17_agent \
  --exchange /path/to/private/mailbox \
  --audit /path/to/new-conversation.jsonl \
  --endpoint http://127.0.0.1:18089/v1
```

- **交互方式**：一行一条消息，终端中可随时输入新消息打断；管道输入按行依次执行。
- **控制命令**：`/stop` 立即请求停止并等待飞控悬停回执；`/quit` 退出。
- **常用参数**：`--allow-motion` 开启移动（需仿真端同步加 `--move`）；`--input-source proxy` 标记代操作员输入。
- **运行约束**：单轮默认上限 36 步 / 900 秒；实时写 JSONL 审计（重启不自动恢复会话）；**不要在同一个 mailbox 同时运行两个 CLI**。

## 工作机制与可用工具

模型看到完整的多轮对话及**最近 6 张图**（更早的图可用 `zoom` 重看）。输出普通文字（`speak`）即向用户汇报并结束本轮，不代表任务已完成。

| 类别 | 工具 | 说明 |
| --- | --- | --- |
| 观察 | `look` / `zoom` / `range` | 拍新图 / 放大已有原图 / 用深度测最新图中目标的斜距与方位 |
| 移动 | `turn` / `forward` / `climb` | 原地转向（±170°）/ 沿当前航向前进（0.02–0.50 m）/ 原地升降（±0.02–0.50 m）；动后自动附新图 |
| 悬停 | `hover` | 立即停止运动并确认定点悬停（不降落） |

> 没有左右平移和后退。前进由**局部滚动占用地图**检查避障（被拦时自动补拍并画红框）；升降由上下各一个**单点 ToF 测距仪**检查净空。

## 相关文档

- [Isaac / PX4 仿真接入与安全约束](integrations/ISAAC_PX4.md)
- [Qwen 推理服务部署与联跑验收](integrations/QWEN_5090.md)
- [全部超参数与成对约束](docs/hyperparameters.md)
- [历次踩坑与经验教训](docs/lessons.md)
- [12 月 Demo 计划与 W1 采血清单](docs/demo-plan.md) · [本地进度看板](docs/progress.html)

## 本地 CPU 测试

核心依赖 Python 3.10+，桥接测试复用 Isaac 已有的 NumPy、SciPy、Pillow（不启动 Isaac、PX4 或 Qwen）：

```sh
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```

## 历史演示（v0.2.0）

[![两项任务的历史演示](docs/demo/demo.png)](docs/demo/demo.mp4)

[查看 MP4（32 秒）](docs/demo/demo.mp4)｜早期受控双任务演示（测叉车斜距 **6.65 m** / 方位 **−27.3°**；原地左转 **19.71°** 后 0.460 仿真秒采新图），**不是**当前连续对话与避障版本的验收结果。旧版设计见 [design.html](docs/design.html)；模型权重、密钥与原始运行数据不入库。
