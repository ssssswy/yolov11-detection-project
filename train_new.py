from ultralytics import YOLO

if __name__ == '__main__':
    # 加载你之前 train10 训练好的模型（做预训练，提速+提精度）
    model = YOLO("runs/detect/train10/weights/best.pt")

    # 用你新的数据集训练
    model.train(
        data="data.yaml",       # 你刚才发的正确配置文件
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        patience=15,
        mosaic=1.0,
        cache="ram"
    )