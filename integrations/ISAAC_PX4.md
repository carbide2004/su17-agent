# 仓库 SITL：Isaac、Basalt 和 PX4

桥接复用 `tools/vio_sitl_static.py`，只在本进程内接入，不改 `tools/`、机体模型或场景。隔离后的运行目录包含 `integrations/`、`su17_agent/`、`tools/`、`d435i.usda`；`tools/` 只需预先复制 `vio_sitl_static.py`、`vio_sitl_motion.py`、`vio_d435i_mount.py`、`vio_px4_odometry.py`、`vio_offline.py`、`vio_stream_client.py`。资产来自 `isaac-models/assets/sensors/d435i/d435i.usda`。这些文件须位于本次新建的 `0700` 运行目录内，不要预建 `mailbox/`、`test/` 或 `state/`。

## 启动与验收

在 5090 核对主机和账号，选择利用率为 0% 且剩余显存充足的 GPU，以及未占用的 PX4 实例。只有明确得到共享许可时才加 `--allow-light-load`；在满足显存余量的卡里选择平均负载最低的一张。启动脚本以两秒间隔采样四次，每次须至少剩余 8.5 GiB，平均负载须低于 75%。该显存门槛为上次仓库仿真实测约 6.5 GiB 留出至少 2 GiB。启动后还要复查，若影响现有作业，停止本次仿真。没有活动盒参数时平移关闭；带六个正米数时才开启。六个数是离首次稳定悬停点的北、南、西、东、下、上范围，每侧须大于 0.15 m 且不超过 1.00 m。轴固定在 PX4 本地 NED，不随转向转动。活动盒不是测出来的空域；操作者必须确认盲区净空。以下数值只用于仓库 SITL 的验收示例，不是真机配置。

```sh
# 在一个保持连接的终端启动，脚本会在结束时正常进入降落阶段。
bash integrations/run_5090_sitl.sh "$run" "$gpu" "$instance" 120 .70 .70 .70 .70 .40 .40

# 另一个终端在同一 run 目录运行，勿同时启动其他 mailbox 客户端。
PYTHONPATH=. /usr/bin/python3 -B integrations/check_motion.py "$run/mailbox" --try-forward > manual-motion.jsonl
```

验收覆盖不同距离的横移、后退和升降，确认转向后才取新帧，检查活动盒的边界余量，并在横移中请求停止。启用 `--try-forward` 时，只有明确收到起步前深度受阻或未知的回执才转向尝试另一视角；未通过净空检查就如实报告。手动验收脚本不依赖仿真真值。`isaac.log`、`manual-motion.jsonl`、`test/px4-motion.csv`、`test/hold-setpoints.csv`、`test/px4.log` 和本次 PX4 ULog 可用于复核。

对话退出后，在本次私有目录中执行 `(set -o noclobber; : > "$run/land.request")` 请求正常降落，不要用断开 SSH 代替。即使没有操作员请求，桥接也会在仿真时限前 8 仿真秒或内部墙钟时限到达时开始降落。桥接最多再等 30 仿真秒确认解除武装；外层看门狗给墙钟降落和清理另留 180 秒。如果仿真卡住，看门狗仍会终止进程，但这不等于已降落。以 `isaac.log` 里的 `SITL_DISARMED`、`test/report.json` 里的 `land_exit` 和 `disarmed_at_end` 为准。

## 约束与时间

- 平移使用起始航向，把机体前、右、上单位米转换到本地 NED。单次位移为 0.02–0.50 m；位置目标每仿真秒最多推进 0.25 m，沿程领先 PX4 实测位置达到 0.16 m 后暂停推进，并在接近终点时降速。确认到位要求误差不超过 0.04 m（极短动作不超过行程一半）、速度不超过 0.035 m/s，连续满足 0.50 仿真秒。目标距活动盒边至少 0.15 m。前移另检查同次请求、与 Basalt 位姿配对的新深度。固定 1.25 m 的检查面容不下完整区域时，检查面移到能完整入画的最近距离（不超过 2 m）。原检查面在画面内的部分继续用于拒绝未知深度或近回波。全图仍检查侵入前移区域的近回波。即便两条检查带内都有读数，若带外缺读数像素在检查距离内也可能挡在前移路径里，仍拒绝前移。相机在路径横截面内时，画面边缘缺读数也可能拒绝前移。画面以外的近场盲区仍依赖操作者确认的活动盒。前移结果的 `depth_check` 记录实际检查距离、像素边界、全图和各检查带的未知像素数及拒绝原因。后、侧、上、下方向没有额外传感器保证，依赖明确授权的活动盒。原外部工具的仿真范围保护不变，它不参与控制或避障。
- `capture` 返回同帧 RGB-D 和 Basalt 位姿。深度单位为米，按 D435i Color 光学 Z 轴测量，行优先小端 float32，无效样本用 NaN。将相机坐标变换到 PX4 NED 时使用 Basalt 位姿、固定安装外参及启动时的两估计系对齐，不取仿真机体真值。捕获回执给出 `frame` 的标定、时间戳和 `pose_epoch`。
- `request.json` 原子更新，一次一个请求，`status.json` 按 `request_id` 返回 `pending`、`ok` 或 `error`。`stop` 可以打断旧请求；飞控低速稳定后才锁到实际停下的位置。`yaw`、`move_body` 和 `stop` 的成功回执记录 PX4 实测终点和 `finished_ns`，目标与测量分开。动作限期和稳定窗口按仿真时间算，通信或时钟停滞按墙钟算。

桥接 CPU 测试（不启动 Isaac 或 PX4）：

```sh
python -B -m unittest discover -s integrations -p test_sitl_bridge.py -v
```
