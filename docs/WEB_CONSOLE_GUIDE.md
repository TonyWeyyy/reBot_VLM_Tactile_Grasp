# Web Console 操作与 API 指南

本文档说明 `reBot VLM Tactile Studio` 网页控制台（`scripts/run_vlm_web.py` / `rebot-vlm-web`）的界面功能、多轮对话范式、3D 点云可视化与 HTTP 接口。

![reBot VLM Tactile Studio Web Console](assets/web_console_preview.png)

---

## 1. 界面功能总览

| 区域 | 内容 | 交互能力 |
| --- | --- | --- |
| **顶部状态栏** | 硬件模式、运行状态、VLM 在线/离线状态灯、FPS、后端选择器、Dry-Run 开关、动作前确认开关 | 一键切换 `local/dashscope/gemini/mock`、切换安全模式、**安全归位**、**安全停机退出** |
| **RGB 实时画面** | 实时摄像头流 + `[#id]` Set-of-Mark 检测框 + 规划抓取投影 + 放置十字标 | 点击下方检测标签自动填入对话框 |
| **RGB-D 深度图** | Turbo 伪彩深度流 + 距离色标 + 目标中心距离（cm） | 直观核验深度质量与有无黑洞 |
| **双指 4×8 触觉热力图** | 左右指 4×8 压力热力图 + **CH343P/CP2102 芯片与串口序列号标签** + CoP 十字准星 + L↔R 均衡条 + 力曲线 | 点击 **`AUTO`** / L1–L6 实时切换无极自动感知或 6 级预设；悬停硬件标签查看左/右指串口与 SN |
| **夹爪与 6-DoF 位姿** | TCP XYZ/RPY、J1–J6 关节角、夹爪开合 mm / 转角 / 力矩 / 持物状态、规划位姿表 | 一键 **回准备位** / **松开夹爪** |
| **3D 点云与抓取姿态** | **左**：3D 斜视彩色点云；**右**：5 cm 网格俯视 BEV；绿叉=最优抓取，灰叉=候选，黄叉=放置点 | 每次规划自动更新；点击 **刷新点云** 可随时查看当前场景点云 |
| **右侧多轮对话区** | 连续多轮上下文对话、动作审批卡片、快捷指令、经验记忆管理、实时日志抽屉 | 自然语言问答、抓取、抓放、力度追问微调、一键确认/取消 |

---

## 2. 推荐多轮对话范例

1. **先观察再决策**：
   - 你：`看看桌子上有哪些物体？` → VLM 返回 `action="chat"`，仅描述物体、尺寸与建议，不动臂。
2. **抓取 + 自动试抬防滑**：
   - 你：`轻轻拿走纸杯` → VLM 结合历史记忆选择 `fragile`/`soft` + `upright_side_grasp`，预规划 SideCup 6-DoF 位姿并刷新 3D 点云窗口 → 你点 **「确认执行」**。
3. **持物放置到容器（自动避让杯口高度）**：
   - 你：`把玩具放到纸杯中` → 系统自动中英文匹配 `#0 cup`，根据纸杯 3D 点云顶部高度自动抬升释放高度 `z_rim + 3.5 cm`，避免碰撞杯口。
4. **放回原位 / 相对偏移放置**：
   - 你：`放下纸杯`（无指定容器）→ 自动放回上次抓取位置上方 `1.5 cm` 轻放。
   - 你：`放到左边 10 厘米处` → 自动按基座系 `dy = +0.10 m` 规划放置。
5. **力度显式覆盖**：
   - 你：`力度再轻一点抓取玩具` → 自动关闭旧高力记忆覆盖，严格按本次降档力度执行。

---

## 3. HTTP / MJPEG 接口列表

| 路径 | 方法 | 说明 |
| --- | --- | --- |
| `/` | `GET` | Web Console 主页面 |
| `/stream/rgb` | `GET` | RGB 检测与规划叠加 MJPEG 实时流 |
| `/stream/depth` | `GET` | Turbo 伪彩深度图 MJPEG 实时流 |
| `/stream/tactile` | `GET` | 双指 4×8 触觉热力图 MJPEG 实时流 |
| `/stream/pointcloud` | `GET` | AnyGrasp / SideCup 3D 点云与抓取叉流 |
| `/snapshot/{rgb,depth,tactile,pointcloud}.jpg` | `GET` | 获取单帧最新 JPEG 图像 |
| `/api/state` | `GET` | 获取全部实时遥测（版本、位姿、关节、夹爪、触觉及 `tactile.hardware` / `tactile.stepless_auto` / `tactile.probe` / `tactile.payload_estimate`、检测、规划、对话、点云元数据） |
| `/api/chat` | `POST` | 发送多轮对话 `{"message": "..."}`，返回 VLM 回复与预规划动作 |
| `/api/chat/clear` | `POST` | 清空当前多轮对话上下文 |
| `/api/plan/approve` | `POST` | 确认执行待审批动作 `{"plan_id": "..."}` |
| `/api/plan/cancel` | `POST` | 取消待审批动作 |
| `/api/pointcloud/refresh` | `POST` | 立即按当前 RGB-D 帧重新渲染 3D 点云预览 |
| `/api/robot/action` | `POST` | 直接动作：`{"action": "move_ready" | "release" | "safe_home"}` |
| `/api/backend` | `POST` | 运行时切换 VLM 后端 `{"backend": "local|dashscope|gemini|mock"}` |
| `/api/settings` | `POST` | 更新运行设置 `{"dry_run": bool, "require_confirmation": bool, "preset": "auto"|"ultra_fragile".."firm"}` |
| `/api/memory` / `/api/memory/clear` | `GET` / `POST` | 查询或清空触觉经验记忆库 |
| `/api/system/shutdown` | `POST` | 安全归零机械臂、关闭传感器并优雅退出 Web 服务 |
