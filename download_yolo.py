import os
import requests
import sys

# === 1. 规划文件结构 (整洁之道) ===
PROJECT_ROOT = os.getcwd()  # 获取当前目录
# 目标：~/projects/sam3/checkpoints/yolo/yolo11n.pt
SAVE_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "yolo")
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"

# === 2. 确保目录存在 ===
if not os.path.exists(SAVE_DIR):
    print(f"📂 创建目录: {SAVE_DIR}")
    os.makedirs(SAVE_DIR, exist_ok=True)


# === 3. 下载函数 (带代理检测) ===
def download_model():
    filename = "yolo11n.pt"
    save_path = os.path.join(SAVE_DIR, filename)

    if os.path.exists(save_path):
        print(f"✅ 模型已存在，跳过下载: {save_path}")
        return

    print(f"⬇️  开始下载 YOLO11 Nano 模型...")
    print(f"    URL: {MODEL_URL}")
    print(f"    Proxy: {os.environ.get('https_proxy', '无代理 (可能会失败)')}")

    try:
        # stream=True 必须开启，否则大文件会卡爆内存
        response = requests.get(MODEL_URL, stream=True, timeout=60)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))
        downloaded_size = 0

        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded_size += len(chunk)
                    # 简单的进度显示
                    if total_size > 0:
                        percent = int(downloaded_size * 100 / total_size)
                        sys.stdout.write(f"\r    进度: [{percent}%] {downloaded_size / 1024 / 1024:.2f} MB")
                        sys.stdout.flush()

        print(f"\n✅ 下载完成！模型保存在: {save_path}")

    except requests.exceptions.ProxyError:
        print("\n❌ 代理配置错误！")
        print("   建议：请检查你的 export https_proxy=... IP 是否正确，端口是否为 7890")
    except requests.exceptions.ConnectionError:
        print("\n❌ 连接失败！")
        print("   原因：VPN 未开启、端口错误，或 WSL 无法访问 Windows IP。")
    except Exception as e:
        print(f"\n❌ 发生未知错误: {e}")


if __name__ == "__main__":
    download_model()