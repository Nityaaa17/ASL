import os
import concurrent.futures
from yt_dlp import YoutubeDL
import sys

# Set path to allow relative imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config

def download_video(video_info):
    url = video_info.get('url')
    video_id = video_info.get('video_id')
    
    if not url:
        return f"Skipped: {video_id} (No URL)"
        
    out_path = os.path.join(config.VIDEO_DIR, f"{video_id}.mp4")
    if os.path.exists(out_path):
        return f"Already exists: {out_path}"

    ydl_opts = {
        'format': 'best',
        'outtmpl': out_path,
        'quiet': True,
        'no_warnings': True,
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return f"Downloaded: {video_id}"
    except Exception as e:
        return f"Error downloading {video_id}: {str(e)}"

def main():
    os.makedirs(config.VIDEO_DIR, exist_ok=True)
    
    videos_to_download = [
        # Example dummy data
        # {'video_id': '001', 'url': 'https://www.youtube.com/watch?v=...'},
    ]

    print(f"Starting parallel download of {len(videos_to_download)} videos...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(download_video, videos_to_download))
        
    for res in results:
        print(res)

if __name__ == "__main__":
    main()
