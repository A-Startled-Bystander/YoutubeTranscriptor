from Configuration.hug_face_hub import isHuggingFaceHub
from Configuration.whisper_model_init import whisperModelDownload

from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import ffmpeg
import numpy as np
import yt_dlp
import os
import soundfile as sf
import glob


# Function to download YouTube video
def download_youtube_video(youtube_url, output_basename="video"):
    ydl_opts = {
        'format': 'bestvideo+bestaudio/best',
        'outtmpl': f'{output_basename}.%(ext)s',  # preserve actual extension
        'quiet': True
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])

    # Detect the downloaded file (could be .mp4, .webm, etc.)
    possible_files = glob.glob(f"{output_basename}.*")
    if not possible_files:
        raise FileNotFoundError("Downloaded video file not found.")
    
    # Return the first match (usually only one)
    return possible_files[0]

# Function to extract audio from video
def extract_audio(video_path, output_audio_path="audio.wav"):
    (
        ffmpeg
        .input(video_path)
        .output(output_audio_path, format='wav', acodec='pcm_s16le', ac=1, ar='16k')
        .overwrite_output()
        .run(quiet=True)
    )
    return output_audio_path

# Main function
def transcribe_youtube_video(youtube_url):
    # Download video
    video_file = download_youtube_video(youtube_url)
    
    # Extract audio
    audio_file = extract_audio(video_file)
    
    # Load model and processor
    model_name = "openai/whisper-base"
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    
    # Load audio
    audio_input, sr = sf.read(audio_file)
    audio_array = np.array(audio_input, dtype=np.float32)
    
    print("sr:", sr)

    transcription = ""
    chunk_length_sec = 30  # Length of each chunk in seconds
    overlap_sec = 5  # Overlap between chunks in seconds
    chunk_size = chunk_length_sec * sr
    step_size = chunk_size - overlap_sec * sr 

    start = 0
    # Transcribe in chunks (every 30 secs) to handle long audio
    while start < len(audio_array):
        end = start + chunk_size
        chunk = audio_array[start:end] # get current chunk

        # Skip Empty Chunks
        if len(chunk) == 0:
            break

        # Preprocess and generate transcription
        input_features = processor(chunk, sampling_rate=sr, return_tensors="pt").input_features

        # Generate transcription
        with torch.no_grad():
            predicted_ids = model.generate(input_features)

        # Decode transcription
        text_chunk = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        print("----------------------------------------------------------")
        print("TEXT CHUNK", text_chunk)
        print("----------------------------------------------------------")

        transcription += text_chunk + " "
        
        start += step_size  # move to next chunk (with overlap)



    # Preprocess audio
    # input_features = processor(audio_input, sampling_rate=sr, return_tensors="pt").input_features
    
    # # Generate transcription
    # with torch.no_grad():
    #     predicted_ids = model.generate(input_features)
    
    # # Decode transcription
    # transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    
    # Clean up
    # os.remove(video_file)
    # os.remove(audio_file)
    
    return transcription.strip()
    # return "TESTING"


hub_installed = isHuggingFaceHub()
whisperModelDownload()


# Example usage
# youtube_url = "https://www.youtube.com/watch?v=MUh_dOcqgVw&list=PLWv9VM947MKi_7yJ0_FCfzTBXpQU-Qd3K&index=5"  # From playlist, it fetches the first video, not the indexed one
youtube_url = "https://www.youtube.com/watch?v=avm9vN09C0k"
text = transcribe_youtube_video(youtube_url)
print("Transcription:\n", text)