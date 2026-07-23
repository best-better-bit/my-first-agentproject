"""一次性脚本：导出YOLOv8n为ONNX格式（需联网，需ultralytics）"""
from ultralytics import YOLO
import shutil
from pathlib import Path


def main():
    model = YOLO("yolov8n.pt")  # 自动下载权重
    model.export(format="onnx", opset=12, imgsz=640)

    # 移动到项目模型目录
    src = Path("yolov8n.onnx")
    dst = Path(__file__).parent.parent / "models" / "yolo" / "yolov8n.onnx"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"[OK] 已导出: {dst}")


if __name__ == "__main__":
    main()