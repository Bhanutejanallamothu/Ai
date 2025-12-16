from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data="Car_output",
        epochs=30,
        imgsz=224,
        batch=32,
        device="cpu",
        val=False  
    )

if __name__ == "__main__":
    main()
