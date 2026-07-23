"""一次性脚本：下载所有Sherpa-ONNX模型资产（需联网）"""
import subprocess
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models" / "sherpa"

# Sherpa-ONNX官方提供的模型下载脚本
MODELS = {
    "kws": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2",
        "desc": "Zipformer-Tiny KWS (3.3M参数)"
    },
    "asr": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2",
        "desc": "Zipformer-Small Streaming ASR (14M参数)"
    },
    "tts": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-huayan.tar.bz2",
        "desc": "Piper中文女声TTS (VITS)"
    }
}


def download_and_extract(name, info):
    import urllib.request
    import tarfile

    target_dir = MODELS_DIR / name
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = info["url"].split("/")[-1]
    filepath = target_dir / filename

    print(f"[下载] {info['desc']}...")
    urllib.request.urlretrieve(info["url"], str(filepath))

    print(f"[解压] {filename}...")
    with tarfile.open(filepath, "r:bz2") as tar:
        tar.extractall(path=str(target_dir))

    filepath.unlink()  # 删除压缩包
    print(f"[OK] {name} → {target_dir}")


def main():
    for name, info in MODELS.items():
        download_and_extract(name, info)
    print("\n[完成] 所有语音模型已下载至 models/sherpa/")


if __name__ == "__main__":
    main()