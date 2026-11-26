# 超参数

数值以代码为准，本表对应 2026-11-24 的工作区。「仿真秒」按仿真时钟，「墙钟秒」按主机时钟；5090 上测过约 0.337 倍实时，两者不能混用。改之前看「成对约束」。

## 最常调的

| 参数 | 值 | 位置 | 作用 |
| --- | --- | --- | --- |
| `TAKEOFF_ALT_M` | 2.0 m | `integrations/sitl_yaw_link.py` | PX4 起飞高度参数。1.2 m 时实测悬停 1.01–1.04 m；2.0 m 时 1.86 m。 |
| `MOVE_LIMIT_M` | 0.50 m | `tools.py`、`sitl_motion.py` | 单次前进上限。 |
| `TURN_LIMIT_DEG` | 170° | `tools.py` | 单次转向上限。 |
| `MAX_IMAGES` | 6 | `qwen.py` | 发给模型的最近图片数。服务端 `--limit-mm-per-prompt` 也是 6。 |
| `model_calls` | 36 | `runtime.py` `Limits` | 每轮模型请求数（上限 50），最后一次只能说话。 |
| `task_seconds` | 900 墙钟秒 | 同上 | 每轮总时限。 |
| `SYSTEM_PROMPT` | — | `qwen.py` | 系统提示词。 |

## 模型与对话

| 参数 | 值 | 位置 | 说明 |
| --- | --- | --- | --- |
| `temperature` | 0 | `qwen.py` | |
| `enable_thinking` | False | `qwen.py` | 用 JSON 里的 `thought` 代替。 |
| `_OUTPUT_TOKENS` | 1000 | `qwen.py` | 单次输出上限。 |
| `_PROMPT_TOKENS` / `_IMAGE_TOKENS` | 2000 / 1000 | `qwen.py` | 估算上下文用的预留，不是测量值。 |
| `_DEFAULT_MAX_RESPONSE_BYTES` | 1 MiB | `qwen.py` | 响应体上限。 |
| `--context-tokens` | 32768 | CLI | 要与服务端相同。 |
| `BAD_REPLY_LIMIT` | 3 | `runtime.py` | 连续无效回复到第 3 次，本轮失败。 |
| `KEPT_FRAMES` | 12 | `runtime.py` | 可供 `zoom`、`range` 的原图数。 |
| `_text` | 1–2000 字符 | `runtime.py` | 用户单条消息长度。 |
| 输入队列 / 待处理 | 16 / 32 行 | `__main__.py` | |
| `model_seconds` | 120 墙钟秒 | `Limits` | |
| `body_seconds` | 20 墙钟秒 | `Limits` | 读状态、拍照。 |
| `action_seconds` | 60 墙钟秒 | `Limits` | 一次动作或停止。 |

服务端（`serve_5090_qwen.sh`）：`--max-num-seqs 1`；`gpu-memory-utilization` 5090 为 0.92、5000pro 为 0.45；启动要求利用率 0%、剩余 ≥ 30720 MiB；2700 墙钟秒后停止。

## 裁图与测距（`observation.py`）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 裁图放大 | 长边至 640 px，最多 4 倍 | JPEG 质量 90。 |
| `_MIN_DEPTH_SAMPLES` | 4 | 最少有效深度数。 |
| 有效深度比例 | ≥ 50% | |
| 分层间隔 | max(5 cm, 较近 Z 的 3%) | |
| 最近层支持 | ≥ 4 个且 ≥ 10% | 少于此当孤立点跳过。 |
| 前景占比 | ≥ 60% | 否则拒绝为有歧义。 |
| 前景窗口 | 中位 Z ± max(5 cm, 5%) | 窗口内须占有效点 60% 以上，只用窗口内的点；只能测最新一张图。 |
| `_MAX_SIDE` / `_MAX_PIXELS` / `_MAX_JPEG_BYTES` | 4096 / 1920×1080 / 16 MiB | 输入大小上限。 |
| `_RIGID_TOL` | 1e-6 | 位姿矩阵校验。 |

## 前进与转向（`sitl_motion.py`、`sitl_mailbox.py`）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 最小前进 | 0.02 m | `tools.py` 为 `MOVE_MIN_M`，桥接里是字面值。 |
| `SETPOINT_SPEED_MPS` | 0.25 m/仿真秒 | 位置目标推进速度。 |
| `SETPOINT_LEAD_M` | 0.16 m | 目标最多领先实测。 |
| `SETPOINT_DECEL_MPS2` | 0.14 | 接近终点减速。 |
| 转向目标速度 | 45°/仿真秒 | `setpoint()` 字面值。 |
| `YAW_LIMIT_DEG` | 172° | 比工具上限多 2° 采样余量。 |
| `MAX_SPEED_MPS` | 0.42 | 超过刹停。 |
| `MAX_OVERSHOOT_M` / `MAX_CROSS_TRACK_M` | 0.15 / 0.16 m | 超过刹停。 |
| `MAX_YAW_OVERSHOOT_DEG` | 7° | 超过刹停。 |
| `HOLD_DRIFT_LIMIT_M` | 0.35 m | 悬停、转向、查深度时漂移超过，撤权并降落。 |
| `HEIGHT_LIMIT_M` | 0.35 m | 偏离首次悬停高度，撤权并降落。 |

### 到位与停稳

| 场景 | 位置 | 速度 | 航向 / 角速度 | 持续（仿真） |
| --- | --- | --- | --- | --- |
| 悬停、转向 | `POSITION_TOL_M` 0.20 m | `SPEED_TOL_MPS` 0.18 | 3° / 5°/s | 350 ms |
| 前进 | `MOVE_POSITION_TOL_M` 0.04 m（极短动作不超过行程一半） | `MOVE_SETTLE_SPEED_MPS` 0.035 | 3° / 5°/s | 500 ms |
| 刹车阶段 | — | `MOTION_SPEED_TOL_MPS` 0.07 | — / 5°/s | 160 ms |
| 刹住后 | `STOP_POSITION_TOL_M` 0.08 m | 0.07 | 3° / 5°/s | 350 ms |

开始前进还要求速度 ≤ 0.07 m/s、距悬停目标 ≤ 0.08 m。

## 前进检查：局部滚动地图（`sitl_local_map.py`）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `VOXEL_M`、`SHAPE` | 0.10 m，7.2×7.2×4.4 m | 随飞机滚动，离中心超过 `SHIFT_M` 0.8 m 才移。 |
| `RANGE_M`、`STRIDE` | 4.5 m，每 4 像素取一个 | |
| `HIT`、`MISS`、`TOP` | 4、1、12 | 看到表面立即算占用；连续看穿 4–12 帧才清除。 |
| `HALF_WIDTH_M`、`HALF_HEIGHT_M` | 0.50、0.30 m | 通道半宽、半高，按体素中心比较，含半格和位姿误差。0.40 起能拦住 p14 的擦碰。 |
| `AHEAD_M` | 0.60 m | 终点外的余量。 |
| `MAX_UNCONFIRMED` | 5% | 通道里相机看得到的体素，本帧没看穿的超过此比例就拒绝。 |
| `OBSTACLE_DEPTH_M` | 0.30 m | 拒绝时只把最近占用体素往后这么深的部分算作拦路障碍，给出外框和图上的红框。 |
| `DEPTH_PERIOD_NS` | 80 ms | 前进时取深度间隔。 |
| `TURN_DEPTH_PERIOD_NS` | 160 ms | 转向时取深度，只填地图。 |
| `DEPTH_MAX_AGE_NS` | 220 ms | 深度过期即刹停。 |
| `DEPTH_WAIT_NS` | 750 ms | 首张深度等待。 |

旧的带内 0.1%、带外 5% 未知像素门槛已随前方深度检查一起删除。

## 升降与上下测距仪（`sitl_mailbox.py`、`sitl_rangefinder.py`）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 单次升降 | 0.02–0.50 m | 与前进共用 `MOVE_LIMIT_M`、`MOVE_MIN_M`。 |
| `MAX_HEIGHT_M` | 4.5 m | 离起飞点的机体高度上限。 |
| `RANGE_PERIOD_NS` / `RANGE_MAX_AGE_NS` | 80 / 220 ms | 测距间隔；过期即刹停。 |
| `MARGIN_M` | 上 0.50、下 0.60 m | 净空要超过剩余行程加此值。 |
| 量程 / 噪声 | 0.1–12 m / 3 cm | 名义值，没有对应具体型号。 |
| `ORIGIN_IN_BODY_M` | 上 (−0.05, 0, 0.215)、下 (0, 0, −0.10) m | 假设的安装位置。 |

## 反馈、时限与就绪

| 参数 | 值 | 位置 | 说明 |
| --- | --- | --- | --- |
| `FEEDBACK_NS` | 220 ms | `sitl_mailbox.py` | PX4 位置、姿态有效期。 |
| `VIO_NS` | 250 ms | 同上 | Basalt 位姿有效期。 |
| 心跳 / 估计器与空中状态 | 1.8 / 0.8 s | `sitl_yaw_link.py` | |
| 位姿对齐 | 0.40 m；建立 5°，静止 10°，运动 18° | `VisionAlignment` | 建立需 500 ms。 |
| 首次悬停判稳 | 400 ms | `sitl_yaw_link.py` | |
| Offboard 预发 | 1.5 仿真秒 | `isaac_px4_sitl.py` | |
| `STATUS_NS` | 40 ms | `sitl_mailbox.py` | 状态与请求轮询。 |
| `WALL_STALL_NS` | 5 墙钟秒 | 同上 | 仿真停滞即撤权。 |
| 桥接动作限期 | 拍照 4、前进和升降 9、转向 4 + 角度/30、停止 5 | 同上 | 仿真秒；超时后刹停再给 5。 |
| `_SIM_TIMEOUT_NS` | 拍照 5、转向 16、前进和升降 16、停止 6 | `sitl.py` | 客户端仿真秒限期。 |
| `poll` / `stale` / `stall` | 0.035 / 3 / 5 墙钟秒 | `sitl.py` | 轮询、状态过期、时钟停滞。 |
| 回执起点/状态一致 | 0.25 m、5° | `tools.py` | 回执与独立读数对照。 |
| 起飞 / 接管 / 就绪期限 | 6 / 17 / 30 仿真秒 | 外部工具、`isaac_px4_sitl.py` | |
| `LANDING_RESERVE_S` / `LANDING_GRACE_S` | 8 / 30 仿真秒 | `isaac_px4_sitl.py` | |
| 仿真 / 墙钟上限 | 45–900 仿真秒；1740 墙钟秒，外层 1920 | `run_5090_sitl.sh` | 谁先到谁生效。 |
| 仿真启动显存 | 空卡 24576 MiB；共享 8704 MiB、均载 < 75% | 同上 | |

频率（`tools/vio_sitl_static.py`，共享，不在本仓库）：物理 250 Hz、双目 30 Hz、Offboard 25 Hz、双目 848×480。

## 成对约束

- `tools.py` 与桥接的前进上限、高度限值、前进和停止到位容差必须相同；桥接转向上限要大于工具上限。由 `test_agent_and_bridge_limits_agree` 检查。
- 客户端仿真限期要大于「桥接限期 + 5 秒刹停」：前进和升降 16 > 14，转向 16 > 14.7，停止 6 > 5。改桥接限期要一起改。
- `action_seconds` 要大于最坏动作的墙钟时间：0.337 倍实时下，170° 转向最坏 14.7 仿真秒，约 43.6 墙钟秒。
- `MAX_IMAGES` 要与服务端图片上限相同；`--context-tokens` 要与服务端上下文相同。
- 改起飞高度要重新看深度检查、落地时间和就绪期限；`HEIGHT_LIMIT_M` 相对首次悬停高度，不用跟着改。
- 800 仿真秒在 0.337 倍实时下约需 2374 墙钟秒，会先碰到 1740 墙钟秒上限；按此倍率启动时填约 580 仿真秒。
