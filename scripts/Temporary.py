"""手动下载后执行此脚本解压"""
import tarfile
from pathlib import Path

SHERPA_DIR = Path(r"D:\Agent\models\sherpa")

archives = {
    "asr": "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2",
    "kws": "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2",
    "tts": "vits-piper-zh_CN-huayan-medium.tar.bz2",
}

for name, filename in archives.items():
    filepath = SHERPA_DIR / name / filename
    if not filepath.exists():
        print(f"[跳过] {filepath} 不存在")
        continue
    print(f"[解压] {name}: {filename} ...")
    with tarfile.open(filepath, "r:bz2") as tar:
        tar.extractall(path=str(SHERPA_DIR / name))
    filepath.unlink()
    print(f"[OK] {name}")

print("\n[完成] 所有语音模型已就绪")