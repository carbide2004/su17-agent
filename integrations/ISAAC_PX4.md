# 仓库 SITL 仿真接入（Isaac + Basalt + PX4）

桥接层在本进程内复用 `tools/vio_sitl_static.py`，**不修改 `tools/`、机体模型或仓库场景**。

## 1. 运行目录准备

每次联跑新建 `0700` 权限的私有运行目录 `$run`，预先放入：
- `su17-agent/` 中的 `integrations/`、`su17_agent/`
- `tools/` 中的 6 个文件：`vio_sitl_static.py`、`vio_sitl_motion.py`、`vio_d435i_mount.py`、`vio_px4_odometry.py`、`vio_offline.py`、`vio_stream_client.py`
- `isaac-models/assets/sensors/d435i/d435i.usda`

> 不要预先创建 `mailbox/`、`test/` 或 `state/`。

## 2. 启动仿真与无模型测试

### 选卡要求
先核对服务器主机、账号、空闲 GPU 及未占用的 PX4 实例（脚本兼容 `5090`、`5000pro` 和 `A800`；A800 根目录为 `/nvme3/haowen/px4-pegasus`，其 `bin/pegasus-headless.kit` 已设 `ngx.enabled = false` 以规避 GA100 上 DLSS/NGX 初始化崩溃）：
- 默认需要利用率 0% 且显存充足的空卡。
- 仅在明确获批共享时加 `--allow-light-load`：选平均负载最低、低于 75%、且连续 4 次采样（间隔 2 s）剩余显存 ≥ 8.5 GiB 的卡（为仿真约 6.5 GiB 占用留出 ≥ 2 GiB 余量）。启动后若影响他人任务，立即停止。

### 启动命令

```sh
# 在保持连接的终端启动；末尾带 --move 才允许前进和升降
bash integrations/run_5090_sitl.sh "$run" "$gpu" "$instance" 120 --move
```

### 不用模型单测动作

```sh
python -B integrations/drive_sitl.py "$run/mailbox" look climb:0.4 climb:-0.4 forward:0.3
```

### 正常降落与核查

对话结束后，通过创建降落请求文件让仿真正常落地（**不要直接断 SSH**）：

```sh
(set -o noclobber; : > "$run/land.request")
```

- 仿真时限前 8 仿真秒或内部墙钟上限到达时也会自动降落；桥接最多等 30 仿真秒确认上锁，外层看门狗另留 180 秒。
- **判断落地唯一标准**：`isaac.log` 出现 `SITL_DISARMED`，且 `test/report.json` 中 `land_exit == 0`、`disarmed_at_end == true`（看门狗强杀不等于已降落）。
- 复核日志：`isaac.log`、`test/clearance-checks.csv`、`test/px4-motion.csv`、`test/hold-setpoints.csv`、`test/px4.log` 与 PX4 ULog。

## 3. 演示视频录制（飞后重渲染）

飞行中开启额外渲染相机会导致 Basalt 漂移，因此采用「飞时记位姿 + 飞后重渲染」：

1. 启动仿真时默认在 `--move` 后追加 `--record`（仅把真值位姿写入 `test/poses.csv`，零渲染开销）；若加载丰富仓库场景，可同时传 `--scene-manifest scenes/warehouse_rich.json`（及可选 `--scene-preset ...`，脚本会自动把场景参数记到 `scene-args.txt`）：
   ```sh
   bash integrations/run_5090_sitl.sh --scene-manifest scenes/warehouse_rich.json "$run" "$gpu" "$instance" 120 --move --record
   ```
2. 飞完后一条命令重渲染并自动合成 `demo.mp4`（兼容 `demo.jsonl` 与 `conversation.jsonl`；加 `--stride 2` 按 15 Hz 抽帧重渲染可提速 2 倍且保持原播放节奏）：
   ```sh
   bash integrations/render_flight.sh --compose demo.mp4 "$run" "$gpu" video --stride 2
   ```

## 4. 运动与安全约束

### 基础控制
- **支持动作**：仅支持原地转向、沿起始航向前进和原地升降（无侧移、无后退）。
- **单次步长与限速**：前进与升降均为 `0.02–0.50 m`；目标推进速度 ≤ `0.25 m/仿真秒`，最多领先 PX4 实测 `0.16 m`，临近终点减速。
- **到位判稳**：误差 ≤ `0.04 m`（极短动作不超过行程一半）、速度 ≤ `0.035 m/s`，连续满足 `0.50` 仿真秒。
- **定高与起飞**：桥接在 `sitl_yaw_link.py` 中将起飞参数设为 `2.0 m`（实测悬停约 `1.86 m`；`tools/` 原值为 `1.2 m`）。前进保持上次悬停/升降高度，实测偏离超 `0.35 m` 即停止并降落。

### 前进避障：局部滚动地图（`sitl_local_map.py`）
- 前进、转向、拍照产生的深度（与 Basalt 位姿配对，有效期 ≤ `220 ms`）持续写入内存中的局部滚动地图（不落盘、不做回环）。
- **拦截规则**：前进通道内有占用体素（含已移出画面的记忆障碍），或相机可见通道内本帧未看穿体素超 `5%`，立即拒绝或刹停。
- **障碍红框**：遇障时桥接返回最近 `0.3 m` 内占用体素的局部 NED 外框 `obstacle_box_m`，Agent 自动补拍并在图上投影画出红框（`obstacle_roi`；不在视野内则为 `null`）。
- **已知盲区**：机身两侧及从未进入过相机视野的格子（`unseen`）不做检查。

### 升降避障：上下单点测距仪（`sitl_rangefinder.py`）
- 上升上限离起飞点 `4.5 m`。上下各用一条 PhysX 射线模拟 ToF 测距仪（名义量程 `0.1–12 m`、噪声 `3 cm`，按 Basalt 姿态修正倾角，有效期 ≤ `220 ms`）。
- 净空需大于剩余行程加余量（上 `0.50 m`、下 `0.60 m`）；无读数或途中不足即拒绝/刹停。
- **已知局限**：仅测 PhysX 碰撞体且各只有一条射线，**旋翼上下方和旁边的物体会漏掉**。

### 通信、感知与回执
- **原子协议**：通过 `request.json` / `status.json` 一次一请求；`stop` 可随时抢占并等飞控低速悬停后锁位。
- **刹停区分**：错误回执附带 `commanded` 字段——已发过移动指令报 `stopped_early`（附实际位移、原因与新图），未动过报 `rejected`（不拍新图，除非有障碍红框）。回执不完整一律视为未验证并触发停止。
- **帧与坐标**：`capture` 返回同帧 RGB-D（行优先 float32，光学 Z 轴，无效为 NaN）与 Basalt 位姿，使用固定安装外参和启动对齐转换到 PX4 NED，不取仿真机体真值。
- 每次前进和升降检查均记录在 `test/clearance-checks.csv`。完整阈值见 [hyperparameters.md](../docs/hyperparameters.md)。

### 正常降落与故障收尾

收到 land.request 或达到时间预算时，桥接先锁住新请求并通过 stop 确认悬停，再用模拟下视传感器检查降落区。
原有 13 条射线外，降落额外采样半径 0.60 / 0.90 m 的两圈，检查覆盖、高差及与 PX4 起飞基准的高度一致性。
检查结果写入 SITL_LANDING_CHECK 和 report.json 的 landing_check。缺测、地面起伏或悬停超时会终止本次仿真并判失败，
不会自动横移找落点。已有飞控故障的紧急处置独立于正常收尾，不能记为正常降落。
这是静态仓库的仿真保护，离线轨迹碰撞检查仍须独立通过。

## 5. 桥接 CPU 测试

```sh
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```
