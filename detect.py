from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO("runs/detect/train15/weights/best.pt")

# 检测单张图片（替换为你的图片名，如test.jpg）
results = model.predict(
    source="001.jpg",  # 图片放在YOLO_Custom_Data目录下
    imgsz=640,
    conf=0.25,  # 置信度阈值，可调整
    show=True,  # 弹窗显示画框结果
    save=True   # 自动保存结果到runs/detect/predict
)

# 检测视频（替换为你的视频名，如test.mp4）
# results = model.predict(source="test.mp4", save=True, imgsz=640, conf=0.25)