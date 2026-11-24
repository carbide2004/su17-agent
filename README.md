# SU17 Agent

SU17 Agent 是一个能连续对话、用相机观察和请求飞控动作的 Agent。模型决定看什么、是否追问和何时交回轮次；程序只校验工具、授权和飞控回执。现在接入的是仓库 SITL 里的 Pegasus Iris，未连接阿木 SU17 真机。

## 对话

```sh
python -B -m su17_agent --exchange /path/to/private/mailbox   --audit /path/to/new-conversation.jsonl --endpoint http://127.0.0.1:18089/v1
```

一行一条用户消息。模型看到的是完整的多轮对话：用户的话、自己说过的话、工具结果，以及最近 6 张图（更早的可用 `zoom` 重看）。它说普通文字就是对用户说话并交回轮次，调用工具就是行动。`spoken` 只表示说完了，不代表任务完成。

动作有前进 `forward`、升降 `climb`、转向 `turn` 和悬停 `hover`；没有左右平移和后退。前三种动过后自动附一张新图。另有拍照 `look`、放大 `zoom` 和测距 `range`。移动需要启动仿真时加 `--move`，并给 CLI 加 `--allow-motion`。前进会查前方深度，上升会查朝上的单点测距仪，下降只能回到本次飞行到过的高度。

终端里可在执行中输入新消息打断；管道里的普通行依次执行。`/stop` 请求停止并等待飞控回执，`/quit` 退出。每轮默认最多 36 步、900 秒。`--input-source proxy` 标记代操作员输入。CLI 实时写 JSONL 审计，日志不自动恢复为会话。不要在同一个 mailbox 同时运行两个 CLI。

- [Isaac/PX4 接入](integrations/ISAAC_PX4.md)
- [5090 推理服务与交互验收](integrations/QWEN_5090.md)
- [超参数](docs/hyperparameters.md)

## CPU 测试

```sh
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```

核心需要 Python 3.10+；桥接测试复用 Isaac 已有的 NumPy、SciPy 和 Pillow。CPU 测试不启动 Isaac、PX4 或 Qwen。

## 历史演示（v0.2.0）

[![两项任务的历史演示](docs/demo/demo.png)](docs/demo/demo.mp4)

[播放或下载 MP4](docs/demo/demo.mp4) · 32 秒，按真实工具调用和飞控回执剪辑。旧版联跑测得叉车可见表面斜距 **6.65 m**、相对相机方位 **−27.3°**；原地左转 **19.71°**，转向完成后 **0.460 仿真秒**采集新图。这不是当前版本平移或连续对话的验收结果。

[旧版设计](docs/design.html) 保留用于回看；旧版审计核对和演示渲染脚本在提交 `10273c1` 及更早的历史里。模型权重、密钥和原始运行数据不进仓库。
