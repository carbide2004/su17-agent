# SU17 Agent

SU17 Agent 是一个能连续对话、用相机观察和请求飞控动作的 Agent。模型决定看什么、是否追问和何时交回轮次；程序只校验工具、授权和飞控回执。现在接入的是仓库 SITL 里的 Pegasus Iris，未连接阿木 SU17 真机。

## 对话

```sh
python -B -m su17_agent --exchange /path/to/private/mailbox \
  --audit /path/to/new-conversation.jsonl \
  --endpoint http://127.0.0.1:18089/v1 --no-thinking --constrained-json
```

一行一条用户消息；模型每步调一个工具或发言。发言会交回轮次，`spoken` 只表示模型说完了，不代表任务完成。终端里可在执行中输入新消息打断；管道里的普通行依次执行。两种用法都支持 `/stop` 请求停止并等待回执，以及 `/quit` 退出。`--task '...'` 用于单轮调用。CLI 会实时写 JSONL；它区分模型原话、工具回执和用户输入。`--input-source proxy` 专门标记代操作员输入。连续对话保留在当前进程内；日志不自动恢复为会话。

`--action-reasoning` 开启后，模型在受约束的动作 JSON 里先写一两句判断。客户端丢弃这段判断，不把它发给用户、写入审计或当作证据。`--image-notes` 是独立的实验开关：模型看图时先写一句与任务相关的观察，程序把它和原图编号、裁剪范围一起写入审计，并在本轮后续步骤提供最近的简记。简记可能有误，不能作为独立证据，也不会跨轮保留。两项默认关闭。

工具可以获取新画面、放大已有图像、测量可见表面、回看历史画面、读状态、原地转向、相对移动和停止。`look` 不收参数；新图回执会关联同一位姿基准下最近一次确认动作。模型能看到同一定位参考系内，本轮和历史帧分别覆盖了哪些航向角度。这个范围来自曝光前最近的有效 PX4 实测航向和相机水平视场，不代表整片空间都检查过。模型也能看到：只算本轮最近一次确认平移之后的照片，直接拍摄或先左、右转再拍摄各预计增加多少水平角度。这只是帮助选视角，不是路线指令或避障结果。每轮只有模型步数和墙钟总上限，模型可以看到剩余预算；不会因为某个工具调用次数多而隐藏它。放大需要已有 Pillow。平移按机体前、右、上给米数；启用需在 SITL 启动时给活动盒，并为 CLI 显式加 `--allow-motion`。飞控未确认停止时，程序不会报告已停。不要在同一个 mailbox 同时运行两个 CLI 或验收客户端。

- [Isaac/PX4 接入与手动动作验收](integrations/ISAAC_PX4.md)
- [5090 推理服务与交互验收](integrations/QWEN_5090.md)

## CPU 测试

```sh
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```

核心需要 Python 3.10+；桥接测试复用 Isaac 已有的 NumPy、SciPy 和 Pillow。CPU 测试不启动 Isaac、PX4 或 Qwen。

## 历史演示（v0.2.0）

[![两项任务的历史演示](docs/demo/demo.png)](docs/demo/demo.mp4)

[播放或下载 MP4](docs/demo/demo.mp4) · 32 秒，按真实工具调用和飞控回执剪辑。旧版联跑测得叉车可见表面斜距 **6.65 m**、相对相机方位 **−27.3°**；原地左转 **19.71°**，转向完成后 **0.460 仿真秒**采集新图。这不是当前版本平移或连续对话的验收结果。

[旧版设计](docs/design.html)、[旧版审计核对脚本](integrations/verify_task_pair.py) 和 [旧版演示渲染](scripts/render_demo.py) 保留用于回看。模型权重、密钥和原始运行数据不进仓库。
