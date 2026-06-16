from pathlib import Path

APP_TITLE = "FSOF Deepfake Detection Dashboard"
APP_SUBTITLE = "FSOF + Mini-Xception · 5-class deepfake detection"

DEFAULT_THRESHOLD = 0.50
DEFAULT_WINDOW_SIZE = 68
DEFAULT_FRAME_STRIDE = 1

APP_DIR = Path(__file__).resolve().parent
TEMP_DIR = APP_DIR / "temp"
