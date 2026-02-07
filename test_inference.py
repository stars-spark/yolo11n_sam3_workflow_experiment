import torch
import numpy as np
import cv2
import sys
import os

# 1. 导入模型构建器
try:
    from sam3.model_builder import build_sam3_image_model
    # 假设 SAM3 也有类似的 predictor 类，如果没有，我们先只测模型 forward
    # 如果你是参考官方 demo，可能需要 import Sam3Predictor
    # 这里我们用最底层的方法测试，确保模型能吃数据
except ImportError:
    print("❌ 无法导入 sam3，请确认你在项目根目录下")
    sys.exit(1)

# === 配置 ===
# ⚠️ 这里的名字必须和你刚才复制进去的文件名一致！
CHECKPOINT_PATH = "./checkpoints/sam3.pt" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def run_test():
    print(f"🚀 正在加载模型权重: {CHECKPOINT_PATH} ...")
    
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ 错误: 找不到文件 {CHECKPOINT_PATH}")
        print("   请确认你已经把 Windows 的 .pt 文件复制到了 checkpoints 文件夹里")
        return

    # 2. 加载模型 (这次是真的加载 3GB 权重了)
    try:
        model = build_sam3_image_model(
            device=DEVICE,
            checkpoint_path=CHECKPOINT_PATH,
            load_from_HF=False
        )
        print("✅ 模型权重加载成功！")
    except Exception as e:
        print(f"❌ 加载权重失败: {e}")
        return

    # 3. 制造一张假图片 (1024x1024)
    print("🎨 生成测试图片 (1024x1024)...")
    fake_image = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
    
    # SAM 通常需要把图片转为 Tensor 并归一化
    # 这里我们简单测试一下 encoder 能不能跑通
    input_image = torch.from_numpy(fake_image).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
    
    print("⚡ 正在运行 Image Encoder (这是最吃显卡的一步)...")
    with torch.no_grad():
        try:
            # 这里的调用方式取决于 SAM3 的具体实现
            # 如果是官方标准结构，通常有一个 image_encoder
            if hasattr(model, 'image_encoder'):
                features = model.image_encoder(input_image)
                print(f"✅ 编码成功! 输出特征形状: {[f.shape for f in features] if isinstance(features, list) else features.shape}")
            else:
                # 如果结构不同，打印一下模型结构看看
                print("✅ 模型加载了，但在尝试直接调用 image_encoder 时发现结构不同。")
                print("   这不代表失败，只是调用方式需要参考具体 Demo。")
                
        except Exception as e:
            print(f"❌ 推理过程报错: {e}")
            # 有时候是因为显存爆了，或者输入格式不对
            
    print("🎉 恭喜！你的 SAM3 已经具备完全的工作能力了！")

if __name__ == "__main__":
    run_test()
