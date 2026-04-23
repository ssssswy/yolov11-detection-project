from ultralytics import YOLO

if __name__ == '__main__':

    # 🔥 用你已经训练好的模型，不下载，最稳
    model = YOLO("runs/detect/train10/weights/last.pt")

    model.train(
        data="data.yaml",
        epochs=100,          
        imgsz=1280,         # 超高分辨率，精度大幅提升
        batch=8,
        device=0,
        workers=0,          # Windows 必须 0，否则报错
        
        # 精度提升核心参数
        lr0=0.005,          # 微调用小学习率
        lrf=0.01,           
        momentum=0.937,
        weight_decay=0.0005,
        
        # 损失权重（强化 car 精度）
        box=8.0,           
        cls=0.75,          
        dfl=1.5,           
        
        # 数据增强（全套最强）
        mosaic=1.0,         
        mixup=0.1,          
        copy_paste=0.1,     
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.001,
        flipud=0.0,
        fliplr=0.5,
        
        # 训练策略
        patience=15,        # 早停更长，防止欠拟合
        cache="ram",
        resume=True
    )