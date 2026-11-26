# 仓库 SITL：Isaac、Basalt 和 PX4

桥接复用 `tools/vio_sitl_static.py`，只在本进程内接入，不改 `tools/`、机体模型或场景。隔离后的运行目录包含 `integrations/`、`su17_agent/`、`tools/`、`d435i.usda`；`tools/` 只需预先复制 `vio_sitl_static.py`、`vio_sitl_motion.py`、`vio_d435i_mount.py`、`vio_px4_odometry.py`、`vio_offline.py`、`vio_stream_client.py`。资产来自 `isaac-models/assets/sensors/d435i/d435i.usda`。这些文件须位于本次新建的 `0700` 运行目录内，不要预建 `mailbox/`、`test/` 或 `state/`。

## 启动与验收

在 5090 核对主机和账号，选择利用率为 0% 且剩余显存充足的 GPU，以及未占用的 PX4 实例。只有明确得到共享许可时才加 `--allow-light-load`；在满足显存余量的卡里选择平均负载最低的一张。启动脚本以两秒间隔采样四次，每次须至少剩余 8.5 GiB，平均负载须低于 75%。该显存门槛为上次仓库仿真实测约 6.5 GiB 留出至少 2 GiB。启动后还要复查，若影响现有作业，停止本次仿真。末尾带 `--move` 才允许前进和升降。机身两侧的近处不在前视深度里，没有检查。

```sh
# 在一个保持连接的终端启动，脚本会在结束时正常进入降落阶段。
bash integrations/run_5090_sitl.sh "$run" "$gpu" "$instance" 120 --move
```

不用模型也能验证动作：`python -B integrations/drive_sitl.py "$run/mailbox" look climb:0.4 climb:-0.4 forward:0.3`。它逐个执行并打印回执；除了被拒绝且仍保持悬停的情况，出错就停止后续动作。

做演示视频：启动时在 `--move` 后加 `--record`，只把仿真真值位姿写入 `test/poses.csv`，不渲染也不进 Agent（飞行中开额外相机时 Basalt 漂移过）。飞完用 `bash integrations/render_flight.sh "$run" "$gpu" video` 按位姿重渲染，再用 `python -B integrations/compose_demo.py "$run" "$run/video" demo.mp4` 合成，对话日志须叫 `demo.jsonl`。

`isaac.log`、`test/clearance-checks.csv`、`test/px4-motion.csv`、`test/hold-setpoints.csv`、`test/px4.log` 和本次 PX4 ULog 可用于复核。

对话退出后，在本次私有目录中执行 `(set -o noclobber; : > "$run/land.request")` 请求正常降落，不要用断开 SSH 代替。即使没有操作员请求，桥接也会在仿真时限前 8 仿真秒或内部墙钟时限到达时开始降落。桥接最多再等 30 仿真秒确认解除武装；外层看门狗给墙钟降落和清理另留 180 秒。如果仿真卡住，看门狗仍会终止进程，但这不等于已降落。以 `isaac.log` 里的 `SITL_DISARMED`、`test/report.json` 里的 `land_exit` 和 `disarmed_at_end` 为准。

## 约束与时间

- 平移只有沿起始航向前进和原地升降，其他请求会被拒绝。前进的目标高度是首次悬停或上次升降后的高度，实测偏离（升降时为偏离升降区间）超过 0.35 m 就停止并降落。单次位移为 0.02–0.50 m；位置目标每仿真秒最多推进 0.25 m，沿程领先 PX4 实测位置达到 0.16 m 后暂停推进，并在接近终点时降速。确认到位要求误差不超过 0.04 m（极短动作不超过行程一半）、速度不超过 0.035 m/s，连续满足 0.50 仿真秒。前移另需同次请求、与 Basalt 位姿配对的新深度（不超过 220 ms），它先写入局部滚动地图（`sitl_local_map.py`），再由地图判断：通道里有占用体素就拒绝或刹停，移出画面的障碍仍算；通道里相机看得到的部分，本帧没看穿的超过 5% 也拒绝，所以深度失效时不能靠旧记忆放行。看不到、也从没看到过的机身近旁不检查，数量记在 `unseen`。转向时和拍照时的深度也写入地图。地图不落盘，不做回环。前移结果的 `depth_check` 记录占用、未确认、可见、没见过的体素数，有障碍时附最近距离 `nearest_m`、左右，以及最近 0.3 m 内占用体素的局部 NED 外框 `obstacle_box_m`。Agent 收到带外框的拒绝或刹停时补拍一张图，把外框投影成 `obstacle_roi` 并在给模型的图上画红框；外框不在画面里时 `obstacle_roi` 为 null。
- 上升单次 0.02–0.50 m，离起飞点最高 4.5 m，需要朝上单点测距仪的新读数（不超过 220 ms），且净空大于剩余升高量加 0.50 m。下降同理，用朝下的测距仪，余量 0.60 m（从传感器算）。途中变化即刹停，没有读数也拒绝。**两个测距仪各只测一条线，旋翼上下方和旁边的物体会漏掉**。
- 测距仪各用一条 PhysX 射线模拟（`sitl_rangefinder.py`），打的是碰撞体而不是渲染表面。仿真真值只用来放射线，判断用 Basalt 姿态修正倾斜。安装位置、量程 0.1–12 m 和噪声 3 cm 是名义值。
- 每次前进地图检查和升降测距检查写入 `test/clearance-checks.csv`。
- 起飞高度参数由桥接在本次启动脚本里改为 2.0 m（`sitl_yaw_link.py` 的 `TAKEOFF_ALT_M`），`tools/` 仍是 1.2 m。实际悬停会低一些：参数 1.2 m 时在线实测为 1.01–1.04 m，2.0 m 时为 1.86 m。
- 动作刹停后，`error` 回执带实测 `motion`，其中 `commanded` 表示是否已向目标发过指令。工具把已动的报为 `stopped_early`（实际位移、原因、新图），没动的报为 `rejected`（不拍新图）。刹停后的回执不完整时仍按未验证动作处理，请求停止。
- `capture` 返回同帧 RGB-D 和 Basalt 位姿。深度单位为米，按 D435i Color 光学 Z 轴测量，行优先小端 float32，无效样本用 NaN。将相机坐标变换到 PX4 NED 时使用 Basalt 位姿、固定安装外参及启动时的两估计系对齐，不取仿真机体真值。捕获回执给出 `frame` 的标定、时间戳和 `pose_epoch`。
- `request.json` 原子更新，一次一个请求，`status.json` 按 `request_id` 返回 `pending`、`ok` 或 `error`。`stop` 可以打断旧请求；飞控低速稳定后才锁到实际停下的位置。`yaw`、`move_body` 和 `stop` 的成功回执记录 PX4 实测终点和 `finished_ns`，目标与测量分开。动作限期和稳定窗口按仿真时间算，通信或时钟停滞按墙钟算。

桥接 CPU 测试（不启动 Isaac 或 PX4）：

```sh
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```
