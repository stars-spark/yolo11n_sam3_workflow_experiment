import torch
import cv2
import numpy as np
import os
import sys
from PIL import Image

# === 【关键设置】必须放在 import pyplot 之前！ ===
import matplotlib

matplotlib.use('Agg')  # 强制无头模式，防止 WSL 报错
import matplotlib.pyplot as plt
# ==============================================

from ultralytics import YOLO

# === 导入 SAM3 库 ===
try:
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.box_ops import box_xywh_to_cxcywh
    from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
except ImportError:
    print("❌ 无法导入 SAM3，请确认环境正确。")
    sys.exit(1)

# ================= 1. 路径配置 =================
PROJECT_ROOT = os.getcwd()
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")  # 新建结果文件夹

# 确保结果文件夹存在
os.makedirs(RESULTS_DIR, exist_ok=True)

# 模型与图片路径
YOLO_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "yolo", "yolo11n.pt")
SAM3_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "sam3.pt")
BPE_PATH = os.path.join(PROJECT_ROOT, "assets", "bpe_simple_vocab_16e6.txt.gz")
IMAGE_PATH = os.path.join(PROJECT_ROOT, "assets", "bus.jpg")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print(f"🚀 启动流水线...")
    print(f"📂 结果将保存在: {RESULTS_DIR}")

    # --- 检查文件 ---
    if not os.path.exists(YOLO_PATH) or not os.path.exists(IMAGE_PATH):
        print("❌ 模型或图片缺失，请检查路径。")
        return

    # ================= 2. YOLO 阶段 =================
    print("\n[Step 1] 正在运行 YOLO11n 检测...")
    yolo = YOLO(YOLO_PATH)

    # 运行预测
    results = yolo(IMAGE_PATH, conf=0.5)

    # --- 📸 保存第一张图：YOLO 结果 ---
    # plot() 返回的是 BGR 格式的 numpy 数组，可以直接用 cv2 保存
    yolo_plot = results[0].plot()
    yolo_save_path = os.path.join(RESULTS_DIR, "01_yolo_detection.jpg")
    cv2.imwrite(yolo_save_path, yolo_plot)
    print(f"   ✅ YOLO 结果已保存: 01_yolo_detection.jpg")

    # 获取检测框
    boxes = results[0].boxes.xyxy.cpu().numpy()
    if len(boxes) == 0:
        print("⚠️ 未发现目标，流水线终止。")
        return

    # ================= 3. SAM3 阶段 =================
    print("\n[Step 2] 正在运行 SAM3 分割...")

    # 加载模型
    sam_model = build_sam3_image_model(
        bpe_path=BPE_PATH, checkpoint_path=SAM3_PATH,
        load_from_HF=False, device=DEVICE
    )
    sam_processor = Sam3Processor(sam_model, confidence_threshold=0.5)

    # 预处理图片
    raw_image = Image.open(IMAGE_PATH).convert("RGB")
    width, height = raw_image.size
    inference_state = sam_processor.set_image(raw_image)
    sam_processor.reset_all_prompts(inference_state)

    # 将 YOLO 框喂给 SAM3
    print(f"   正在处理 {len(boxes)} 个目标框...")
    for box in boxes:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        box_xywh = torch.tensor([x1, y1, w, h]).view(-1, 4)
        norm_box = normalize_bbox(box_xywh_to_cxcywh(box_xywh), width, height).flatten().tolist()

        # 添加提示
        inference_state = sam_processor.add_geometric_prompt(
            state=inference_state, box=norm_box, label=True
        )

    # --- 📸 保存第二张图：SAM3 结果 ---
    print("   正在绘制分割结果...")
    plt.figure(figsize=(12, 12))  # 创建大画布
    plot_results(raw_image, inference_state)  # 官方绘图函数

    sam3_save_path = os.path.join(RESULTS_DIR, "02_sam3_segmentation.jpg")
    plt.axis('off')  # 关掉坐标轴，更好看
    plt.savefig(sam3_save_path, bbox_inches='tight', dpi=300)
    plt.close()  # 释放内存

    print(f"   ✅ SAM3 结果已保存: 02_sam3_segmentation.jpg")

    print(f"\n全部完成！请打开结果文件夹查看: {RESULTS_DIR}")


if __name__ == "__main__":
    main()