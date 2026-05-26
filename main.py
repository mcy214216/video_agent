"""
视频流实时处理 - YOLOv8-pose 动态骨骼覆盖人体 + 视觉大模型实时分析（通义千问 Qwen-VL）
使用阿里云 DashScope 官方 SDK
RTSP 地址: rtsp://127.0.0.1:25544/input
按 q 退出，按 g 切换灰度模式
"""

import cv2
import numpy as np
import base64
import time
from threading import Thread, Lock
from queue import Queue, Empty

from ultralytics import YOLO
import dashscope

# ========== 配置 ==========
RTSP_URL = "rtsp://127.0.0.1:25544/input"

# YOLO 姿态模型
YOLO_POSE_MODEL = "yolo11n-pose.pt"   # 自动下载，也可用 yolov8s-pose.pt
YOLO_CONF_THRESH = 0.5
YOLO_INPUT_SIZE = (640, 640)

# 显示配置
TARGET_FPS = 30
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# 骨骼覆盖样式
BONE_BG_COLOR = (200, 200, 200)    # 淡灰色背景覆盖人体
BONE_COLOR = (0, 0, 255)           # 红色骨骼
BONE_THICKNESS = 2
JOINT_RADIUS = 3
JOINT_COLOR = (0, 255, 255)        # 黄色关节点

# VLM 配置（通义千问 Qwen-VL，使用 DashScope）
ENABLE_VLM = True
VLM_INTERVAL_FRAMES = 60           # 每60帧调用一次 VLM
# ⚠️ 请替换为您的 DashScope API Key（从阿里云百炼控制台获取）
DASHSCOPE_API_KEY = ""
DASHSCOPE_MODEL = "qwen-vl-max"    # 可选: qwen-vl-plus, qwen-vl-max
VLM_QUESTION = "基于图中人体骨骼姿态，判断人物正在做什么动作（如行走、挥手、站立、坐下等），并描述场景。只输出短句。"
ACTION_LOG_FILE = "video_log.txt"  # 动作分析日志文件

# 其他
APPLY_GRAY = False
MAX_QUEUE_SIZE = 2
SKIP_FRAMES_FOR_PROCESS = 1        # 跳帧，1表示每帧都处理
# ===========================

# 设置 DashScope API Key
dashscope.api_key = DASHSCOPE_API_KEY

# 初始化 YOLO Pose
model = YOLO(YOLO_POSE_MODEL)

# COCO 姿态关键点连接关系（根据 YOLOv8-pose 输出）
# 标准 17 个关键点（索引从0开始）：鼻子，左眼，右眼，左耳，右耳，左肩，右肩，左肘，右肘，左腕，右腕，左髋，右髋，左膝，右膝，左踝，右踝
POSE_CONNECTIONS = [
    (5, 6),   # 左肩 -> 右肩
    (5, 7), (7, 9),   # 左肩 -> 左肘 -> 左腕
    (6, 8), (8, 10),  # 右肩 -> 右肘 -> 右腕
    (5, 11), (6, 12), # 左肩 -> 左髋，右肩 -> 右髋
    (11, 12),         # 左髋 -> 右髋
    (11, 13), (13, 15), # 左髋 -> 左膝 -> 左踝
    (12, 14), (14, 16)  # 右髋 -> 右膝 -> 右踝
]

gray_mode = APPLY_GRAY
gray_lock = Lock()

# ---------- 绘制动态骨骼函数 ----------
def draw_skeleton_on_person(image, keypoints, bbox):
    """
    在图像上绘制动态骨骼，并覆盖人体区域。
    image: BGR 图像
    keypoints: 形状为 (17,3) 的 numpy 数组，每行为 (x, y, confidence)
    bbox: (x1, y1, x2, y2) 人体边界框
    """
    # 1. 覆盖人体区域
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), BONE_BG_COLOR, -1)

    # 2. 绘制骨骼连接
    for (start, end) in POSE_CONNECTIONS:
        if start < len(keypoints) and end < len(keypoints):
            conf_start = keypoints[start][2]
            conf_end = keypoints[end][2]
            if conf_start > 0.3 and conf_end > 0.3:  # 置信度阈值
                pt1 = (int(keypoints[start][0]), int(keypoints[start][1]))
                pt2 = (int(keypoints[end][0]), int(keypoints[end][1]))
                cv2.line(image, pt1, pt2, BONE_COLOR, BONE_THICKNESS)

    # 3. 绘制关节点
    for i, (x, y, conf) in enumerate(keypoints):
        if conf > 0.3:
            cv2.circle(image, (int(x), int(y)), JOINT_RADIUS, JOINT_COLOR, -1)

# ---------- VLM 辅助函数 ----------
def parse_vlm_action(text):
    """简单的动作关键词提取"""
    actions = ["行走", "挥手", "站立", "坐下", "跑步", "跳跃", "弯腰", "举手"]
    for act in actions:
        if act in text:
            return act
    return "其他动作"

def frame_to_base64_jpeg(frame_bgr):
    """将 BGR 图像帧编码为 JPEG 并返回 base64 字符串"""
    _, buffer = cv2.imencode('.jpg', frame_bgr)
    return base64.b64encode(buffer).decode('utf-8')

def query_vlm_with_dashscope(image_bgr, question):
    """
    使用 DashScope 的 MultiModalConversation 调用通义千问 VL 模型
    返回模型的回答文本
    """
    try:
        # 将图像转为 base64 data URL 格式
        img_base64 = frame_to_base64_jpeg(image_bgr)
        img_url = f"data:image/jpeg;base64,{img_base64}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": img_url},
                    {"text": question}
                ]
            }
        ]
        response = dashscope.MultiModalConversation.call(
            model=DASHSCOPE_MODEL,
            messages=messages
        )
        # 提取回答内容
        if response.status_code == 200:
            return response.output.choices[0].message.content[0]["text"]
        else:
            return f"[DashScope 错误] code: {response.status_code}, msg: {response.message}"
    except Exception as e:
        return f"[VLM 异常] {str(e)}"

if ENABLE_VLM:
    # 检查 API Key 是否已配置
    if DASHSCOPE_API_KEY == "YOUR_DASHSCOPE_API_KEY":
        print("⚠️ 警告: 请先配置正确的 DASHSCOPE_API_KEY！VLM 功能将不可用。")
        ENABLE_VLM = False  # 关闭 VLM 功能

if ENABLE_VLM:
    vlm_queue = Queue(maxsize=2)   # 限制队列长度避免积压
    vlm_result = {"text": "", "action": "", "frame_id": -1, "timestamp": 0}

    def vlm_worker():
        while True:
            item = vlm_queue.get()
            if item is None:
                break
            frame_id, img, q = item
            ans = query_vlm_with_dashscope(img, q)
            action = parse_vlm_action(ans)
            vlm_result["text"] = ans
            vlm_result["action"] = action
            vlm_result["frame_id"] = frame_id
            vlm_result["timestamp"] = time.time()
            # 写入日志
            with open(ACTION_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[Frame {frame_id}] {ans}\n")
            print(f"✅ VLM 分析完成 Frame {frame_id}: {action}")

    Thread(target=vlm_worker, daemon=True).start()
else:
    vlm_queue = None
    vlm_result = {"text": "", "action": ""}

# ---------- 视频读取线程 ----------
raw_frame_queue = Queue(maxsize=MAX_QUEUE_SIZE)

def capture_thread():
    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print(f"❌ 无法打开 {RTSP_URL}")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 读取流失败，重试...")
            time.sleep(0.1)
            continue
        if raw_frame_queue.full():
            try:
                raw_frame_queue.get_nowait()
            except Empty:
                pass
        raw_frame_queue.put(frame)
    cap.release()

Thread(target=capture_thread, daemon=True).start()

# ---------- 姿态处理线程 ----------
processed_frame_queue = Queue(maxsize=MAX_QUEUE_SIZE)
frame_counter = 0
last_vlm_frame_id = -VLM_INTERVAL_FRAMES if ENABLE_VLM else 0

def process_thread():
    global frame_counter, last_vlm_frame_id
    while True:
        try:
            raw_frame = raw_frame_queue.get(timeout=1)
        except Empty:
            continue

        frame_counter += 1
        current_id = frame_counter

        # 跳帧
        if current_id % SKIP_FRAMES_FOR_PROCESS != 0:
            # 不进行 YOLO 推理，直接转发原帧（但需要确保格式正确）
            display_frame = raw_frame.copy()
            if len(display_frame.shape) == 2:
                display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
            processed_frame_queue.put((display_frame, current_id))
            continue

        # 灰度模式
        proc_frame = raw_frame.copy()
        with gray_lock:
            gray = gray_mode
        if gray:
            proc_frame = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
            proc_frame = cv2.cvtColor(proc_frame, cv2.COLOR_GRAY2BGR)

        # YOLOv8-pose 推理
        results = model(proc_frame, conf=YOLO_CONF_THRESH, verbose=False, imgsz=YOLO_INPUT_SIZE)

        # 绘制骨骼
        display_frame = proc_frame.copy()
        for result in results:
            if result.keypoints is not None:
                keypoints_data = result.keypoints.data.cpu().numpy()  # 形状 (人数, 17, 3)
                boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
                # 遍历每个人
                for i, kpt in enumerate(keypoints_data):
                    if i < len(boxes):
                        x1, y1, x2, y2 = map(int, boxes[i])
                    else:
                        # 如果没有边界框，用关键点计算大致范围
                        valid_kpt = kpt[kpt[:, 2] > 0.3]
                        if len(valid_kpt) > 0:
                            x1 = int(valid_kpt[:, 0].min()) - 10
                            y1 = int(valid_kpt[:, 1].min()) - 10
                            x2 = int(valid_kpt[:, 0].max()) + 10
                            y2 = int(valid_kpt[:, 1].max()) + 10
                        else:
                            continue
                    # 边界保护
                    h, w = display_frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    draw_skeleton_on_person(display_frame, kpt, (x1, y1, x2, y2))

        # 异步 VLM（限制队列长度，避免积压）
        if ENABLE_VLM and (current_id - last_vlm_frame_id >= VLM_INTERVAL_FRAMES):
            last_vlm_frame_id = current_id
            # 可选：根据关键点动态调整问题（示例）
            custom_question = VLM_QUESTION
            if results and len(results) > 0 and results[0].keypoints is not None:
                kpts = results[0].keypoints.data.cpu().numpy()
                if len(kpts) > 0:
                    kpt = kpts[0]
                    left_shoulder_y = kpt[5][1] if kpt[5][2] > 0.3 else None
                    left_elbow_y = kpt[7][1] if kpt[7][2] > 0.3 else None
                    if left_shoulder_y and left_elbow_y and left_elbow_y < left_shoulder_y - 20:
                        custom_question = "图中人物手臂抬起高于肩膀，请判断具体动作（挥手、举手遮挡等）。"
            # 队列未满才提交
            if vlm_queue.qsize() < 2:
                vlm_queue.put((current_id, display_frame.copy(), custom_question))
                print(f"📸 提交第 {current_id} 帧给 VLM，问题：{custom_question[:50]}...")
            else:
                print(f"⚠️ VLM 队列繁忙，跳过第 {current_id} 帧")

        processed_frame_queue.put((display_frame, current_id))

Thread(target=process_thread, daemon=True).start()

# ---------- 显示主线程 ----------
def main_display():
    global gray_mode
    cv2.namedWindow("Dynamic Skeleton + Qwen-VL Analysis", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dynamic Skeleton + Qwen-VL Analysis", DISPLAY_WIDTH, DISPLAY_HEIGHT)

    frame_interval = 1.0 / TARGET_FPS
    last_display_time = time.time()
    last_known_frame = None
    last_known_id = 0

    while True:
        try:
            frame, fid = processed_frame_queue.get(timeout=frame_interval)
            last_known_frame = frame
            last_known_id = fid
        except Empty:
            if last_known_frame is None:
                continue
            frame = last_known_frame
            fid = last_known_id

        # 显示信息
        if ENABLE_VLM and vlm_result["text"]:
            txt = vlm_result["text"]
            action = vlm_result["action"]
            # 显示动作标签（基于解析）
            cv2.putText(frame, f"Action: {action}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # 显示原始 VLM 回答（截断）
            if len(txt) > 70:
                txt = txt[:67] + "..."
            cv2.putText(frame, f"VLM: {txt}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame {fid} (VLM on #{vlm_result['frame_id']})", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        else:
            cv2.putText(frame, f"Frame {fid}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Dynamic Skeleton + Qwen-VL Analysis", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('g'):
            with gray_lock:
                gray_mode = not gray_mode
            print(f"灰度模式: {gray_mode}")

        elapsed = time.time() - last_display_time
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
        last_display_time = time.time()

    cv2.destroyAllWindows()
    if ENABLE_VLM and vlm_queue:
        vlm_queue.put(None)

if __name__ == "__main__":
    main_display()