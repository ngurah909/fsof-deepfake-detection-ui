"""Run this script to upload the project to HuggingFace Space.
Usage: python deploy_hf.py
"""
import os
import sys

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    sys.exit("Set the HF_TOKEN environment variable before running this script.")
SPACE_ID = "Bagus-Sutha/fsof-deepfake-detection-ui"
FOLDER   = os.path.dirname(os.path.abspath(__file__))

try:
    from huggingface_hub import HfApi
except ImportError:
    print("Installing huggingface_hub...")
    os.system(f"{sys.executable} -m pip install huggingface_hub --quiet")
    from huggingface_hub import HfApi

print(f"Uploading {FOLDER} to {SPACE_ID} ...")
api = HfApi(token=HF_TOKEN)
api.upload_folder(
    folder_path=FOLDER,
    repo_id=SPACE_ID,
    repo_type="space",
    ignore_patterns=[
        "temp/*", "__pycache__/*", "**/__pycache__/*",
        "*.pyc", "*.pyo", ".env", "*.log",
        "results_history.json", ".git/*", ".gitignore",
        "deploy_hf.py",
    ],
    commit_message="Deploy: real mode only, persistent HF Dataset history",
)
print("Upload complete.")
print(f"Space: https://huggingface.co/spaces/{SPACE_ID}")
