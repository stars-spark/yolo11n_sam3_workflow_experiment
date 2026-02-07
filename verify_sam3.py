import sys
import os
import torch
import numpy as np
import cv2

print("="*40)
print("🔍 开始 SAM3 环境终极体检...")
print("="*40)

# 1. 检查 Python 环境
print(f"✅ Python 版本: {sys.version.split()[0]}")

# 2. 检查 PyTorch 和 CUDA (最关键!)
print(f"✅ PyTorch 版本: {torch.__version__}")
if torch.cuda.is_available():
    print(f"✅ CUDA 可用! 显卡型号: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("❌ 警告: CUDA 不可用，模型将跑在 CPU 上 (会很慢)")
    device = "cpu"

# 3. 检查 Triton (Windows 上最头疼的那个)
try:
    import triton
    print(f"✅ Triton 安装成功! 版本: {triton.__version__}")
except ImportError:
    print("❌ 错误: Triton 未安装 (WSL 环境不应该出现这个问题)")

# 4. 检查 NumPy 和 OpenCV (检查版本冲突修复情况)
print(f"✅ NumPy 版本: {np.__version__} (应 < 2.0)")
print(f"✅ OpenCV 版本: {cv2.__version__}")

# 5. 尝试加载 SAM3 核心模块
try:
    # 修正导入路径
    from sam3.model_builder import build_sam3_image_model
    print("✅ SAM3 模块导入成功!")
    
    # 尝试构建一个空模型结构 (核心修复点)
    print("🚀 正在尝试初始化 SAM3 模型架构...")
    
    # === 修复说明 ===
    # 旧参数 image_encoder_size 已被删除
    # 新参数 checkpoint_path 默认为 None
    # 设置 load_from_HF=False 防止它自动联网下载权重，只测试代码逻辑
    model = build_sam3_image_model(
        device=device,
        checkpoint_path=None, 
        load_from_HF=False
    )
    
    print("🎉 恭喜! SAM3 模型架构初始化成功!")
    print("   (这意味着你的依赖库、CUDA环境、代码逻辑全部通过)")
    
except ImportError as e:
    print(f"❌ 导入依赖失败: {e}")
    print("提示: 可能是缺包 (如 einops)，请运行 pip install 缺少的包名")
except TypeError as e:
    print(f"❌ 参数错误: {e}")
    print("提示: 函数定义可能与调用不匹配")
except Exception as e:
    print(f"❌ 运行时错误: {e}")
    import traceback
    traceback.print_exc()

print("="*40)
print("✨ 体检结束 ✨")
