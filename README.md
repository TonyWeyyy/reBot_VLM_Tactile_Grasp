# rebot_vlm_tactile_grasp (v2.0)

面向 **Seeed Studio reBot Arm B601-RS（6-DoF 无抱闸力控臂） + 新一代 V13.1 Stealth-Slim CH343P 双指 4×8 DFRobot SEN0705 触觉阵列 + Orbbec Gemini 2 RGB-D** 的**独立完整版**多轮大模型交互触觉抓取与放置系统。

> **v2.0 硬件与方案三升级亮点**：
> - 原生适配 **WCH CH343P Type-C USB-to-TTL 模块（`1a86:55d3` / `/dev/ttyACM*`）** 与 **V13.1 Stealth-Slim 防外翻超薄软指**，支持 CH343P/CP2102 自动识别、Ubuntu `ModemManager` 自动屏蔽、CLI 硬件探测与 Web Console 实时遥测（完全兼容老款 CP2102 `/dev/ttyUSB*`）。
> - **全新接入方案三（VLM 物理先验 `GraspPrior` + `GraspPreset.AUTO` 无极自动感知 + 机械臂差分关节力矩重力前馈）**：配合 `rebot_tactile` 方案一/二（柔顺微压探针、薄壁屈曲识别、80–100 Hz 帧去重前兆滑移与连续 PI 防滑伺服），可在无需手选档位的情况下自动完成“视觉先验 → 微压探针自感知 → +2 cm 试抬差分称重重力前馈 → 记忆闭环复用”。

<p align="center">
  <img src="docs/assets/web_console_preview.png" alt="reBot VLM Tactile Studio — 实时五联监控与多轮大模型交互网页控制台" width="100%" />
</p>

> 上图：`reBot VLM Tactile Studio` 实时五联监控网页控制台（RGB 识别叠加 + RGB-D 伪彩深度图 + 双指 4×8 触觉热力图与力曲线 + 夹爪与 6-DoF 末端位姿 + 实时 AnyGrasp 3D 点云与候选夹爪位姿 + 右侧多轮大模型交互与安全确认卡片）。

---

## 1. 系统架构与核心亮点

```mermaid
flowchart LR
    U["Web Console 操作员\n多轮自然语言对话"] --> VLM["多轮 VLM 后端\nLocal Qwen3-VL-32B / DashScope / Gemini / Mock"]
    CAM["Orbbec Gemini 2\nRGB-D + YOLOE-26L-seg"] --> VLM
    MEM["GraspMemoryStore\n真实刚度与滑移记忆"] --> VLM
    VLM --> POL["ForcePolicyMapper\n6 级安全护栏 + GraspPrior 先验融合 + AUTO 模式"]
    CAM --> PLAN["6-DoF 规划器\nSideCup 斜侧抱抓 / AnyGrasp / 智能杯口避让放置"]
    PLAN --> PC["3D 点云与抓取叉可视化\nPerspective + BEV"]
    POL --> CTRL["rebot_tactile v2.0.0\nCH343P/CP2102 + AUTO 微压探针 + 50–100Hz 前兆防滑 + 连续 PI 伺服"]
    CTRL --> ARM["reBot Arm B601-RS\nMIT 力控 + Pinocchio IK + Safe-Home"]
    ARM --> GFF["ArmGravityPayloadEstimator\n+2cm 试抬差分力矩称重 -> 重力前馈"]
    GFF --> CTRL
    GFF --> MEM
    CTRL --> MEM
```

### 核心特性

1. **完全独立自包含，零权重重复占用（整项目仅 ~1.5 MB）**
   - 机械臂控制、Pinocchio 链式 IK、Orbbec/RealSense 相机驱动、YOLOE、AnyGrasp/GraspNet、SideCup 斜侧抱抓与容器放置规划均已封装进 `src/rebot_vlm_tactile_grasp/robot_runtime/` 与 `configs/robot_hardware.yaml`。
   - 所有大体积模型权重、编译型 SDK、手眼标定均通过配置文件路径或软链接直接复用本地资源，不重复拷贝硬盘空间：

   | 外部大文件 / SDK | 配置位置 | 默认引用路径 |
   | --- | --- | --- |
   | Qwen3-VL-32B-AWQ（19 GB） | `configs/vlm_grasp.yaml` | 本机 vLLM `http://127.0.0.1:8000/v1`（HuggingFace 缓存） |
   | YOLOE-26L-seg（79 MB） | `configs/robot_hardware.yaml` → `yolo.model_name` | `../rebot_grasp/models/yoloe-26l-seg.pt` |
   | MobileCLIP-2（243 MB） | 项目根目录软链接 `mobileclip2_b.ts` | `../wrc/models/mobileclip2_b.ts`（或指向任意本地已下载权重） |
   | AnyGrasp SDK + Checkpoint + License | `configs/robot_hardware.yaml` → `anygrasp.sdk_root` | `../rebot_grasp/sdk/anygrasp_sdk` |
   | reBotArm B601-RS SDK & URDF | `configs/robot_hardware.yaml` → `robot.repo_root` | `../rebot_grasp/sdk/reBotArm_control_py` |
   | 手眼标定 `hand_eye.npz` | `configs/robot_hardware.yaml` → `calibration.calibration_dir` | `../rebot_grasp/config/calibration` |

2. **五联实时监控 + 多轮大模型交互网页控制台（Web Console）**
   - **RGB 实时相机画面**：叠加 `[#id]` Set-of-Mark 检测框、3D 尺寸、规划抓取投影与放置十字标（点击物体标签可快捷填入对话）。
   - **RGB-D 深度图画面**：Turbo 伪彩深度图 + 距离标尺 + 中心与目标深度。
   - **双指 4×8 触觉热力图画面**：左右指 4×8 阵列热力图、CH343P/CP2102 硬件识别标签与序列号提示、压力中心 CoP 十字准星、L↔R 均衡条、实时力曲线 Sparkline、L1–L6 快捷档位栏。
   - **夹爪与 6-DoF 末端位姿看板**：TCP `X/Y/Z` 与 `R/P/Y`、J1–J6 关节角、夹爪开合（mm）/ 转角（rad）/ 力矩（Nm）/ 持物状态，以及规划 `pregrasp / grasp / retreat / pre_place / place` 目标位姿。
   - **实时 AnyGrasp / SideCup 3D 点云与候选夹爪窗口（`/stream/pointcloud`）**：纯无头实时 MJPEG 流（~8 FPS），双视图呈现（**左：3D 斜视彩色点云；右：5 cm 网格俯视 BEV**），实时叠加 Top-20 评分渐变候选夹爪（蓝→黄→红）与亮绿色最优抓取叉、黄色放置十字，支持网页端 **「实时 AnyGrasp」开关** 与 **左转 / 右转 / 俯视 / 重置** 视角旋转。

3. **多轮上下文交互与安全控制**
   - 支持 7 类动作：`chat`（纯看图问答）、`grasp`、`pick_and_place`、`place`（含容器自动避让杯口高度与“放回原位”）、`release`、`move_ready`、`safe_home`。
   - 支持显式力度覆盖：当操作员明确说「力度再轻一点」/「用 ultra_fragile 抓」时，自动绕过旧的高力记忆覆盖，严格尊重人工指令。
   - 硬件安全护栏：默认开启**动作前确认卡片**、支持随时切换 **Dry-Run**、顶部常驻 **「安全归位」** 与 **「安全停机退出」** 按钮（自动执行 `controller.safe_home(max_vel=0.5)` 平滑归零后再断电机使能）。

---

## 2. 六级实机标定触觉力控谱系（V13.1 防外翻软指 + CH343P 实测配平：`left_gain=0.8561`, `right_gain=1.1681`）

| 档位 | 名称 | 目标合力 (`ADC`) | 单点防捏爆上限 | `kp_scale` | 典型适用物体 |
| --- | --- | ---: | ---: | ---: | --- |
| L1 | `ultra_fragile` | 320 | 350 | 0.60 | 草莓、豆腐、极软包装 |
| L2 | `fragile` | 510 | 520 | 0.70 | 空纸杯、鸡蛋、薄壳物体 |
| L3 | `soft` | 1550 | 870 | 0.85 | 香蕉、海绵、装物纸杯、毛绒玩具 |
| L4 | `standard` | 4710 | 1460 | 1.00 | 积木、塑料空瓶、日常刚性物体 |
| L5 | `heavy` | 6920 | 1600 | 1.00 | 陶瓷杯、半满水瓶、较重物品 |
| L6 | `firm` | 10160 | 1760 | 1.00 | 满水瓶、金属工具、光滑刚性圆柱 |

> 抓稳后自动触发 **+20 mm 试探性微抬**；若抬起或搬运回位途中检测到 2D CoP 滑移或力骤降，离散模式自动逐级升档补夹，`AUTO` 模式边抬边运行连续 PI 防滑伺服（受 RS-00 电机力矩护栏硬限制）。

### 方案三：VLM 物理先验 + 无极 `AUTO` 感知 + 差分关节力矩重力前馈

1. **`GraspPrior` 语义先验融合（`ForcePolicyMapper.build_grasp_prior`）**：自动把 VLM 的脆弱度（`1..5`）、刚度、摩擦系数与历史记忆转化为 `rebot_tactile.GraspPrior`；对于**不透明且脆弱的容器**（`contents_uncertain=True` 且 `fragility>=4`），在首次抓取时自动省略质量先验避免盲目过压，改由后续称重补强。
2. **差分关节力矩重力称重前馈（`ArmGravityPayloadEstimator`）**：基于 `reBotArm_control_py` 正向重力补偿符号约定，在 +2 cm 试抬前后采样静态关节角与电机力矩，按 $\hat{W} = (J_z \cdot \Delta\tau_{\text{payload}}) / \|J_z\|_2^2$ 估计真实负载重量（N）并调用 `grasp_driver.apply_gravity_feedforward()` 自动补强握力。
3. **经验记忆闭环回写（`GraspMemoryEntry`）**：自动持久化 `measured_weight_n`、`buckling_detected` 与 `firmness_score`；二次抓取同一物体时直接向 VLM 提示与 `GraspPrior` 注入真实重量与屈曲标记。

```bash
# 离线体验方案三完整闭环（空纸杯屈曲保护 + 不透明重水瓶称重前馈 + 二次记忆复用）
python3 examples/03_scheme3_vlm_auto_gravity_demo.py

# CLI 直接开启无极 AUTO 模式与模拟重力前馈
rebot-vlm-grasp demo --backend mock --instruction "抓取水瓶" --stepless-auto --simulate-weight-n 4.5
```

> 默认保持 `policy.stepless_auto_mode: false` 以兼容原有 6 档预设行为；可在 `configs/vlm_grasp.yaml` 开启，或在 Web Console 触觉面板点击 **`AUTO`** 按钮实时切换（亦支持在对话中直接说「用无极自动感知模式抓取…」）。

---

## 3. CH343P 触觉硬件绑定与快速启动指南

### 准备步骤（首次换装 CH343P 模块必做）

1. **接线核对**：CH343P 正面 5 针排针顺序为 `TX / RX / GND / 3V3 / 5V`——**第 4 针 `3V3` 空置不接，红色 `5V` 线接第 5 针**，背面黄色跳线帽插在 `VIO–3V3` 档。
2. **扫描并永久锁定双指 `/dev/ttyACM*` 串口**（自动写入 `ID_MM_DEVICE_IGNORE="1"` 屏蔽 Ubuntu `ModemManager` 抢占）：
   ```bash
   rebot-tactile scan --probe
   rebot-tactile udev-rules --left-port /dev/ttyACM2 --right-port /dev/ttyACM3 \
     | sudo tee /etc/udev/rules.d/99-rebot-tactile.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger && sudo udevadm settle

   # 一键体检 VLM 后端 + CH343P 双指 SEN0705 固件与串口绑定
   rebot-vlm-grasp check --probe-tactile
   ```
   > 若未配置 udev 软链接，`configs/robot_hardware.yaml` 默认开启 `tactile.auto_discover_ports: true`，启动时会自动跳过 USB 相机并优先发现 CH343P `/dev/ttyACM*` 触觉串口。

### 第一步：启动本地 Qwen3-VL-32B 大模型服务（终端 1）
```bash
conda activate vllm-vlm
bash scripts/start_local_qwen3_vl_32b.sh vllm
```
等待日志出现 `Application startup complete` 并监听 `127.0.0.1:8000`（可在任意目录启动）。

### 第二步：启动交互式网页控制台（终端 2）

- **真机模式（推荐）**：
  ```bash
  conda activate rebotarm
  python3 scripts/run_vlm_web.py --backend local --port 8088
  ```
- **真机 Dry-Run 预演模式（看实时画面、点云与位姿规划，不驱动机械臂）**：
  ```bash
  conda activate rebotarm
  python3 scripts/run_vlm_web.py --backend local --dry-run --port 8088
  ```
- **无硬件纯模拟模式（零硬件体验全部 5 联画面与多轮抓放）**：
  ```bash
  python3 scripts/run_vlm_web.py --mock --backend mock --port 8088
  ```

浏览器访问：**http://127.0.0.1:8088**

### 第三步：安全退出
- **推荐**：直接点击网页顶部红色 **「安全停机退出」** 按钮（自动平滑归零、断开使能、关闭触觉与相机并停止服务）。
- 或在终端按一次 `Ctrl+C`（自动执行同样的安全归零清理流程）。

---

## 4. 常用配置微调与排障

- **夹爪左右/前后/高低微调**：编辑 `configs/robot_hardware.yaml` → `calibration.hand_eye_compensation_m`（单位米，基座系 `+X` 向前、`+Y` 从底座往前看向左、`+Z` 向上；每次建议调 `±0.005 ~ ±0.008 m`）。
- **YOLO 识别灵敏度与开放词表**：编辑 `configs/robot_hardware.yaml` → `detection.conf_threshold` 与 `yolo.custom_classes`。
- **切换云端大模型后端**：直接在网页顶部「VLM 后端」下拉框一键切换 `local` / `dashscope`（需 `DASHSCOPE_API_KEY`）/ `gemini`（需 `GEMINI_API_KEY`）/ `mock`。
- **偶发 `Modbus exception response: code=0x08` 日志**：RS-485 50 Hz 高频轮询下偶尔出现的单帧总线忙/校验异常，`rebot_tactile` 会自动在下一帧（20 ms 后）重试恢复，不影响力控与防滑。
- 更多 Web API 与操作细节请参阅 [docs/WEB_CONSOLE_GUIDE.md](docs/WEB_CONSOLE_GUIDE.md)。

---

## 5. 开发与测试

```bash
# 安装可编辑包（含 rebot-vlm-grasp 与 rebot-vlm-web 命令）
pip install --no-build-isolation --no-deps -e .

# 运行全量单元测试
python3 -m pytest -v tests
```
