"""全局配置 - 所有路径、端口、阈值集中管理"""
from pathlib import Path

# === 项目根目录 ===
PROJECT_ROOT = Path(__file__).parent.parent

# === Ollama LLM ===
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
LLM_MODEL_LIGHT = "qwen2.5:1.5b-instruct"    # 路由/简单任务
LLM_MODEL_MAIN = "qwen2.5:3b-instruct"       # 主力推理
LLM_TEMPERATURE = 0.1                          # Agent场景低温度
LLM_MAX_TOKENS = 1024

# === 语音 ===
SHERPA_KWS_MODEL_DIR = PROJECT_ROOT / "models" / "sherpa" / "kws"
SHERPA_ASR_MODEL_DIR = PROJECT_ROOT / "models" / "sherpa" / "asr"
SHERPA_TTS_MODEL_DIR = PROJECT_ROOT / "models" / "sherpa" / "tts"
KWS_KEYWORD = "小智小智"                       # 唤醒词（需与KWS模型词表匹配）

# === 视觉 ===
YOLO_ONNX_PATH = PROJECT_ROOT / "models" / "yolo" / "yolov8n.onnx"
YOLO_CONF_THRESHOLD = 0.5
YOLO_NMS_THRESHOLD = 0.45
YOLO_INPUT_SIZE = 640
CAMERA_INDEX = 0                               # 默认摄像头

# === 记忆 ===
SQLITE_DB_PATH = PROJECT_ROOT / "data" / "agent.db"
CHROMA_PERSIST_DIR = PROJECT_ROOT / "data" / "chroma"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_CACHE_DIR = PROJECT_ROOT / "models" / "embedding"
SHORT_TERM_WINDOW_SIZE = 10                    # 短期记忆保留最近N轮对话

# === Agent ===
REACT_MAX_ITERATIONS = 5                       # 单次ReAct最大工具调用轮数
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "config" / "prompts" / "system_prompt.txt"

# === UI ===
GRADIO_SERVER_PORT = 7860
GRADIO_SHARE = False                           # 离线环境禁止公网分享