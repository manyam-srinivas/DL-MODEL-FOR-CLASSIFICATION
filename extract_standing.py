import cv2
import os
import glob

video_folder = "walking_videos"
output_folder = "raw_data/walking"
frames_per_video = 5  # 25 videos x 5 frames = 125 images (gives 25 extra to filter out bad frames)

os.makedirs(output_folder, exist_ok=True)

video_paths = []
for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.MP4", "*.AVI"):
    video_paths.extend(glob.glob(os.path.join(video_folder, ext)))

print(f"Found {len(video_paths)} videos.")
saved_count = 0

for vid_path in sorted(video_paths):
    cap = cv2.VideoCapture(vid_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        print(f"Skipping unreadable video: {vid_path}")
        cap.release()
        continue

    # Pick 5 evenly spaced frames between 10% and 90% of the video
    start = int(total_frames * 0.1)
    end = int(total_frames * 0.9)
    step = max(1, (end - start) // frames_per_video)

    for i in range(frames_per_video):
        frame_idx = start + i * step
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            filename = os.path.join(output_folder, f"walking_{saved_count:03d}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1

    cap.release()

print(f"Done! Saved {saved_count} images to '{output_folder}/'")
