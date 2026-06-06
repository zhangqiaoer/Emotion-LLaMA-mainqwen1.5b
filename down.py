import os
import sys

# 1. 设置环境变量，使用国内镜像源 (hf-mirror)
# 这一步非常关键，能大幅提升下载速度
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

def download_model():
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    local_dir = "/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/TinyLlama-1.1B-Chat-v1.0" # 模型将下载到当前目录下的这个文件夹
    
    print(f"🚀 正在从镜像源下载模型: {model_id} ...")
    print(f"💾 保存路径: {local_dir}")
    
    try:
        # 使用 snapshot_download 进行下载，支持断点续传
        snapshot_download(
            repo_id=model_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False, # 避免Windows下的权限问题
            resume_download=True           # 允许断点续传
        )
        print("✅ 下载完成！模型已保存至:", os.path.abspath(local_dir))
        
    except Exception as e:
        print(f"❌ 下载出错: {e}")
        print("💡 提示：请检查网络连接，或尝试使用标准脚本。")

if __name__ == "__main__":
    download_model()