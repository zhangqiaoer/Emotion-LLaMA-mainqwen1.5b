"""下载官方 Qwen3.5-2B，成功后写入完成标记，支持断点恢复。"""
from pathlib import Path
from huggingface_hub import snapshot_download

destination = Path('/home/zy/mywork/pretrainedModels/Qwen3.5-2B')
destination.mkdir(parents=True, exist_ok=True)
snapshot_download('Qwen/Qwen3.5-2B', local_dir=str(destination), max_workers=4)
(destination / 'DOWNLOAD_COMPLETED').touch()
print('DOWNLOAD_COMPLETED', destination, flush=True)
