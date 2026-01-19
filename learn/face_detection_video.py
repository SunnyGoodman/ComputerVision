import cv2
import mediapipe as mp

# -------------------------- 全局参数配置区 (方便修改) --------------------------
VIDEO_PATH = '../files/face_video.mov'
# 检测置信度阈值，越高检测越严格，误检越少
MIN_DETECTION_CONFIDENCE = 0.5
# 绘制的矩形框颜色(BGR) + 线条粗细
RECT_COLOR = (0, 255, 0)
RECT_THICKNESS = 2
# 等待按键的刷新延迟(ms)，1=最快，值越大视频播放越慢
WAIT_KEY_DELAY = 1


def process_image(image, face_detect):
    """
    对单帧图像进行人脸检测 + 绘制检测框
    :param image: opencv读取的BGR格式图像帧
    :param face_detect: mediapipe的人脸检测器实例
    :return: 绘制了检测框的图像帧
    """

    height, width, _ = image.shape
    # 禁止修改原图像，创建副本绘图，避免原数据污染
    img_draw = image.copy()

    # BGR转RGB，mediapipe只支持RGB格式输入
    img_rgb = cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB)
    # 执行人脸检测
    detection_results = face_detect.process(img_rgb)

    if detection_results.detections:
        for detection in detection_results.detections:
            # 获取人脸检测的边框数据
            location_data = detection.location_data
            bbox = location_data.relative_bounding_box

            # 相对坐标(0-1) 转 图像实际像素坐标
            x1 = int(bbox.xmin * width)
            y1 = int(bbox.ymin * height)
            w = int(bbox.width * width)
            h = int(bbox.height * height)

            # 边界值校验，防止检测框坐标超出图像范围出现异常
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x1 + w), min(height, y1 + h)

            # 绘制人脸检测矩形框
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), RECT_COLOR, RECT_THICKNESS)

    return img_draw


def main():
    """主函数：视频读取 + 逐帧检测 + 窗口展示"""
    # 初始化视频读取器 + 健壮性校验，判断视频文件是否能正常打开
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 错误：无法打开视频文件 -> {VIDEO_PATH}")
        return

    # mediapipe检测器参数固化，model_selection=1 适合检测2米内的近距离人脸
    with mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE
    ) as face_detector:
        while True:
            ret, frame = cap.read()
            # 双重退出条件：视频读取完毕 或 读取失败
            if not ret:
                print("✅ 视频播放完毕 / 读取帧失败，程序退出")
                break

            # 处理当前帧
            frame_detected = process_image(frame, face_detector)

            # 显示处理后的帧
            cv2.imshow('MediaPipe Face Detection (Press Q to Exit)', frame_detected)

            key = cv2.waitKey(WAIT_KEY_DELAY) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("✅ 用户手动按下 Q 键，程序退出")
                break
    # 第一步：释放摄像头/视频文件的硬件/文件句柄（高优先级）
    cap.release()
    # 第二步：销毁所有imshow创建的窗口（释放窗口内存）
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()