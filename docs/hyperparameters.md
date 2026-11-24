# 超参数

数值以代码为准，本表对应 2026-11-24 的工作区。「仿真秒」按仿真时钟，「墙钟秒」按主机时钟；5090 上测过约 0.337 倍实时，两者不能混用。改之前看「成对约束」。

## 最常调的

| 参数 | 值 | 位置 | 作用 |
| --- | --- | --- | --- |
| `TAKEOFF_ALT_M` | 2.0 m | `integrations/sitl_yaw_link.py` | PX4 起飞高度参数。1.2 m 时实测悬停 1.01–1.04 m；2.0 m 未飞过。 |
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
| 前景厚度 | ≤ max(10 cm, 中位 Z 的 10%) | |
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

## 前方深度检查

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 检查面 | 1.25 m 起，且 ≥ 终点 + 0.45 m | 入不了画就移远。 |
| `DEPTH_MAX_SCAN_M` | 2.0 m | 最远检查面。 |
| 检查带余量 | 横向 ±0.32 m，纵向 ±0.23 m | `forward_clear` 字面值。 |
| 后方容差 | 0.15 m | 点在相机后方超过此值即拒绝。 |
| `DEPTH_PERIOD_NS` | 80 ms | 取深度间隔。 |
| `DEPTH_MAX_AGE_NS` | 220 ms | 深度过期即刹停。 |
| `DEPTH_WAIT_NS` | 750 ms | 首张深度等待。 |
| `MAX_BAND_UNKNOWN` | 0.1% | 每条检查带内未知像素超过此比例才拒绝。 |
| `MAX_OUTSIDE_UNKNOWN` | 5% | 带外、射线可能碰到路径的像素里，未知的超过此比例才拒绝。 |

## 升降与 Mid360（`sitl_mailbox.py`、`sitl_mid360.py`）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 单次升降 | 0.02–0.50 m | 与前进共用 `MOVE_LIMIT_M`、`MOVE_MIN_M`。 |
| `MAX_HEIGHT_M` | 4.5 m | 离起飞点的机体高度上限。 |
| `TRACK_RADIUS_M` / `TRACK_STEP_M` | 0.25 / 0.05 m | 下降允许的水平范围；轨迹采样间隔和高度容差。 |
| `LIDAR_PERIOD_NS` / `LIDAR_MAX_AGE_NS` | 100 / 300 ms | 扫描间隔；过期即刹停。 |
| `CLIMB_RADIUS_M` | 0.45 m | 头顶检查的最小半径。 |
| `CLIMB_BELOW_M` / `CLIMB_MARGIN_M` | 0.30 / 0.35 m | 检查范围向下、向上多留的余量。 |
| `BLIND_RING_M` | 0.15 m | 盲锥外圈宽度。 |
| `MIN_RETURN_FRACTION` | 20% | 有效回波太少即拒绝。 |
| 视场 / 量程 / 测距噪声 | −7°～52° / 0.1–40 m / 2 cm | Livox 公布值。 |
| `RAYS_PER_SCAN` | 4000 | 实机每帧约 20000 点。 |
| `BASE_IN_BODY_M` / `ORIGIN_ABOVE_BASE_M` | (−0.05, 0, 0.215) / 0.047 m | 假设的安装位置和点云原点高度。 |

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
| 桥接动作限期 | 拍照 4、前进和升降 6、转向 4 + 角度/30、停止 5 | 同上 | 仿真秒；超时后刹停再给 5。 |
| `_SIM_TIMEOUT_NS` | 拍照 5、转向 16、前进和升降 12、停止 6 | `sitl.py` | 客户端仿真秒限期。 |
| `poll` / `stale` / `stall` | 0.035 / 3 / 5 墙钟秒 | `sitl.py` | 轮询、状态过期、时钟停滞。 |
| 回执起点/状态一致 | 0.25 m、5° | `tools.py` | 回执与独立读数对照。 |
| 起飞 / 接管 / 就绪期限 | 6 / 17 / 30 仿真秒 | 外部工具、`isaac_px4_sitl.py` | |
| `LANDING_RESERVE_S` / `LANDING_GRACE_S` | 8 / 30 仿真秒 | `isaac_px4_sitl.py` | |
| 仿真 / 墙钟上限 | 45–900 仿真秒；1740 墙钟秒，外层 1920 | `run_5090_sitl.sh` | 谁先到谁生效。 |
| 仿真启动显存 | 空卡 24576 MiB；共享 8704 MiB、均载 < 75% | 同上 | |

频率（`tools/vio_sitl_static.py`，共享，不在本仓库）：物理 250 Hz、双目 30 Hz、Offboard 25 Hz、双目 848×480。

## 成对约束

- `tools.py` 与桥接的前进上限、高度限值、前进和停止到位容差必须相同；桥接转向上限要大于工具上限。由 `test_agent_and_bridge_limits_agree` 检查。
- 客户端仿真限期要大于「桥接限期 + 5 秒刹停」：前进和升降 12 > 11，转向 16 > 14.7，停止 6 > 5。改桥接限期要一起改。
- `action_seconds` 要大于最坏动作的墙钟时间：0.337 倍实时下，170° 转向最坏 14.7 仿真秒，约 43.6 墙钟秒。
- `MAX_IMAGES` 要与服务端图片上限相同；`--context-tokens` 要与服务端上下文相同。
- 改起飞高度要重新看深度检查、落地时间和就绪期限；`HEIGHT_LIMIT_M` 相对首次悬停高度，不用跟着改。
- 800 仿真秒在 0.337 倍实时下约需 2374 墙钟秒，会先碰到 1740 墙钟秒上限；按此倍率启动时填约 580 仿真秒。
