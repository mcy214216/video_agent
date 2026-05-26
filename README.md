# 🎯 Real-Time Skeleton Overlay + Qwen-VL Action Analysis

基于 **YOLOv8-Pose + OpenCV + 通义千问 Qwen-VL（DashScope）** 的实时视频流人体姿态分析系统。

系统从 **RTSP 视频流** 中实时读取画面，对人体进行：

- 姿态检测（Pose Estimation）
- 人体区域覆盖
- 动态骨骼绘制
- 动作识别
- 场景理解
- 日志记录

支持通过 **视觉大模型（VLM）** 对骨骼动作进行语义分析，实现传统视觉 + 多模态模型融合。

---

# ✨ 功能特点

## 1. 实时 RTSP 视频流处理
支持：

- RTSP 摄像头
- 本地转推流
- 网络监控视频流

示例：

```text
rtsp://127.0.0.1:25544/input
```
> 打开视频流：
> 启动Easy Darwin 服务
> 把视频文件保存在ffmpeg 缓存目录，在文件中打开终端
> 然后运行：ffmpeg -re -stream_loop -1 -i 视频文件 -c copy -f rtsp rtsp://127.0.0.1:25544/input

---

## 2. YOLO Pose 人体骨骼检测

使用：

```text
YOLO11-Pose
```

自动识别：

- 头部
- 双肩
- 双肘
- 双腕
- 双髋
- 双膝
- 双踝

共：

```text
17 Keypoints
```

并进行实时骨骼连接。

---

## 3. 动态人体覆盖

检测人体后：

- 将人体区域覆盖为灰色背景
- 保留骨骼信息
- 消除人物外观影响

实现：

```text
人物 → 骨骼动画
```

效果：

```text
原视频
↓

人体遮挡

↓

骨骼运动分析
```

---

## 4. 通义千问 Qwen-VL 动作理解

每隔指定帧数：

```python
VLM_INTERVAL_FRAMES = 60
```

自动调用：

```text
Qwen-VL-Max
```

输出：

- 动作类别
- 场景描述
- 行为分析

示例输出：

```text
人物正在行走，场景为室内正式环境。

站立，双手自然下垂。

站立，握手。
```

---

## 5. 异步推理

采用：

- 多线程
- 队列缓存
- 异步调用

线程：

```text
Capture Thread
↓

Pose Thread

↓

VLM Thread

↓

Display Thread
```

避免：

- 推理阻塞
- 视频卡顿
- 模型等待

---

# 🏗 系统架构

```text
RTSP Stream
     │
     ▼

Video Capture Thread
     │
     ▼

YOLO Pose Detection
     │
     ▼

Skeleton Overlay
     │
     ├──────────► Display
     │
     ▼

Qwen-VL Analysis
     │
     ▼

Action Log
```

---

# 📦 环境要求

Python：

```text
Python >= 3.10
```

依赖：

```bash
pip install ultralytics
pip install opencv-python
pip install dashscope
pip install numpy
```

或：

```bash
pip install -r requirements.txt
```

---

# 📁 requirements.txt

```txt
ultralytics
opencv-python
dashscope
numpy
```

---

# ⚙ 配置

修改代码顶部参数：

```python
RTSP_URL="rtsp://127.0.0.1:25544/input"
```

模型：

```python
YOLO_POSE_MODEL="yolo11n-pose.pt"
```

通义千问：

```python
DASHSCOPE_MODEL="qwen-vl-max"
```

API：

```python
DASHSCOPE_API_KEY="YOUR_KEY"
```

---

# 🚀 运行

启动：

```bash
python main.py
```

窗口：

```text
Dynamic Skeleton + Qwen-VL Analysis
```

快捷键：

| 按键 | 功能 |
|------|------|
| q | 退出 |
| g | 灰度模式 |

---

# 📷 输出示例

显示内容：

```text
Frame 2101

Action:
站立，握手

VLM:
人物正在站立，双手自然下垂
```

日志：

```text
video_log.txt
```

记录：

```text
[Frame 61]
人物正在行走

[Frame 181]
站立，握手
```

---

# 🧠 动作识别逻辑

系统先通过：

```text
YOLO Pose
```

获得：

```text
(17 × 3)
[x,y,confidence]
```

再交由：

```text
Qwen-VL
```

分析：

```text
骨骼位置
↓

动作推理

↓

自然语言结果
```

支持：

- 行走
- 挥手
- 举手
- 跑步
- 坐下
- 跳跃
- 站立
- 弯腰

---

# 📂 项目结构

```text
project/

├── main.py
├── video_log.txt
├── requirements.txt
└── README.md
```

---

# 🔥 性能优化

已实现：

✅ 多线程读取

✅ 队列限流

✅ 跳帧推理

✅ 异步 VLM

✅ 动态问题生成

可进一步优化：

- TensorRT 加速
- GPU 推理
- ONNX 部署
- WebSocket 实时显示
- 多人跟踪
- 动作分类模型融合

---

# ⚠ 注意事项

## DashScope Key

替换：

```
DASHSCOPE_API_KEY
```

获取：

阿里云百炼控制台

---

## RTSP 延迟优化

建议：

```python
MAX_QUEUE_SIZE=2
```

减少缓存。

---

## GPU

推荐：

```text
RTX 3060+
CUDA 12+
```

---

# 📈 实验效果

测试场景：

- 单人站立
- 行走
- 握手
- 多人检测
- 外交新闻视频

平均：

```text
YOLO FPS：
20~35

VLM：
每 60 帧分析一次
```

---

# 📄 License

MIT License  

本项目仅用于学习、研究与学术交流。  
给我点个小星星吧，谢谢了！

---
