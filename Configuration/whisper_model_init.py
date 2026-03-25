from huggingface_hub import snapshot_download
import os

MODEL_DIR = "D:/AI Models/OpenAI/whisper/base" # Change based on location

# Replace with different model if needed
REPO_ID = "openai/whisper-base"

def whisperModelDownload():
    if not os.path.exists(MODEL_DIR): 
        os.makedirs(MODEL_DIR, exist_ok=True) 
        print(f"Downloading {REPO_ID} to {MODEL_DIR} ...") 
        # Full snapshot download to ensure all files are downloaded, not just model
        snapshot_download(repo_id=REPO_ID, cache_dir=MODEL_DIR) 
        print("Download complete!") 
    else: 
        print(f"Model folder already exists at {MODEL_DIR}. Skipping download.")