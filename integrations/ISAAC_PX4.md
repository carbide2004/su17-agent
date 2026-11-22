# Isaac/PX4 SITL：RGB-D 和原地转向

这个入口复用仓库已有的 `tools/vio_sitl_static.py`。它只在当前进程里给该工具增加几个接入点，不修改工具源文件，不启动额外的网络服务。现有 Isaac 环境、Pegasus、PX4 SITL、Basalt 可执行文件及仓库场景都须事先准备好。

## 启动

可直接引用 checkout 里的文件。若只暂存本次运行所需文件，`--tools-dir` 下需要 `vio_sitl_static.py`、`vio_sitl_motion.py`、`vio_d435i_mount.py`、`vio_px4_odometry.py`、`vio_offline.py`、`vio_stream_client.py`。`--asset` 使用 `isaac-models/assets/sensors/d435i/d435i.usda`。入口和 `sitl_mailbox.py`、`sitl_yaw_link.py`、`sitl_color.py` 放在同一目录。如果工具源码变动，入口遇到不匹配的接入点会停止，不会启动仿真。

在本机已配置好的 Linux Isaac Python 环境中，选用已分配的 GPU 和未占用的 PX4 SITL instance。`$run` 应是当前用户拥有的 `0700` 目录，`mailbox` 和 `test` 都不要预建：

```sh
MAVLINK20=1 python -B "$checkout/iris-agent/integrations/isaac_px4_sitl.py" \
  --tools-dir "$checkout/tools" --run-dir "$run/mailbox" --output "$run/test" \
  --seconds 120 --gpu "$gpu" --instance "$instance" \
  --scene "$scene" --asset "$checkout/isaac-models/assets/sensors/d435i/d435i.usda" \
  --experience "$experience" --px4 "$px4" --basalt-stream "$binary" \
  --basalt-template "$release/data/euroc_ds_calib.json" \
  --basalt-config "$release/data/euroc_config.json"
```

`--seconds` 是仿真时间预算（45–900 秒），包含起飞和预留 8 秒降落的时间。Kit 参数（如 `--portable-root`）可以原样附在命令后。辅助工具须先等 `mailbox/` 创建，再连接并等待 `status.json` 的 `ready: true`，所以无需用 runtime 推进 Isaac。控制指令和状态都通过同用户私有目录交换。

## 文件协议

- Runtime 原子替换 `request.json`，同一时刻只发一个请求。每次用新的安全 ID，例如 `uuid4().hex`。支持 `{"id":"…","op":"capture","after_ns":123,"pose_epoch":"…"}`、`{"id":"…","op":"yaw","yaw_deg":-20}` 和 `{"id":"…","op":"hold"}`。新的 `hold` 可以覆盖未完成的操作。
- SITL 原子替换 `status.json`。`ready` 表示已成功建立过稳定的 Offboard hold，`mode: "airborne_hold"` 才表示当前仍稳定。另有共同仿真时间 `stamp_ns`、`pose_valid`、`pose_epoch`、`yaw_deg`、`position_m`、`position_hold_confirmed` 和 `action_authorized`。根据相同的 `request_id` 读取 `state`（`pending`、`ok`、`error`）和 `error`。转向完成使用 `finished_ns` 和反馈的 `yaw_deg`，不用目标角冒充实测角。
- 仅在 `capture` 成功后读取 `frames/<id>/rgb.jpg`、`frames/<id>/depth.f32le`。`status.json` 的 `frame` 含 `id`、`stamp_ns`、`pose_epoch`、`width`、`height`、`fx`、`fy`、`cx`、`cy` 和 `camera_to_local`。深度栅格行优先、每样本小端 float32，从 Color 光学系按 Z 轴测量，单位米，无效样本用 NaN。矩阵左乘齐次列向量，从 Color 的右/下/前轴转换到 PX4 本地 NED。

## 同步与限制

- Physics 以 250 Hz 步进。原调度器保留每仿真秒 30 对红外图，按实际 tick 打时间戳。需要 RGB-D 时临时启用 D435i Color render product；同一次静止渲染同时获取 RGB、Color 的 `distance_to_image_plane` 和一对红外帧。RGB-D 是仿真渲染结果，不是估计的物理 D435i 深度。JPEG 编码和深度文件写入不在主循环等待。
- 相机变换只用该曝光时间的 Basalt 估计姿态以及固定的 D435i 安装外参。启动后在稳定悬停时，用 PX4 的估计位置和航向确定 Basalt LOCAL_FRD 到 PX4 NED 的固定偏航和原点偏移。桥接持续核对两个估计系，不逐帧用 PX4 或 USD 真值替换 Basalt 位姿。定位/Offboard 丢失会撤销授权并更换 `pose_epoch`。内部测试范围保护可读取仿真真值；它不会写出真值姿态或将其用于几何。
- 起飞后从新鲜 PX4 `LOCAL_POSITION_NED` 获取一次固定 XYZ；没有平移接口。以 25 Hz 发送同一 XYZ 和绝对 yaw，航向目标最多约 45° 每请求，变化限制在每仿真秒 45°。PX4 的 `ATTITUDE` 测得航向和角速度，配合位置和速度持续稳定至少 0.35 仿真秒，才报告完成。`hold` 用当时估计的航向覆盖待执行转向，同一 XYZ 不变。转向超时、定位或 Offboard 丢失时停止发送 Offboard setpoint 并请求降落。
- `test/stereo-capture.csv`、`test/basalt/stream_report.json` 和 `test/odometry-sent.csv` 可用现有 `tools/vio_verify_camera_rate.py` 核对完整仿真预算的实际曝光和 Basalt/PX4 吞吐。`test/hold-setpoints.csv` 记录固定位置和 yaw setpoint。PX4 实际状态和融合证据以本次运行的 ULog 为准。

本地协议和调度测试（不需 Isaac/PX4）：

```sh
python -B -m unittest discover -v -s iris-agent/integrations -p test_sitl_bridge.py
```
