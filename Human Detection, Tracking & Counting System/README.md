# 🎥 Deep Learning Projects

## Human Detection, Tracking & Counting System
Detects people in an image, video or webcam feed, gives each person a persistent ID, counts **entries and exits** across a line and logs **unique people per day** to CSV.

### Features
- YOLOv8 detection on images, video files and live webcam
- Non-max suppression to remove duplicate boxes; copes with partial occlusion
- ByteTrack tracking: each person keeps one ID, so returning people are not double-counted
- Line-crossing counter (IN / OUT)
- Daily record `record_<date>.csv` (`date, unique_people, entered, exited`), appended on repeated runs, autosaved every 30 s
- Annotated output saved to `output/`

### Run
```bash
pip install ultralytics opencv-python numpy pandas
python main.py -v video.mp4     # video
python main.py -i photo.jpg     # image
python main.py -c               # webcam (press q to stop)
```
The ~20 MB YOLO weights download on first run.

### Files
`main.py` · `record_2026-12-13.csv` (sample output) · `PROJECT_DETAILS.pdf`

### Techniques & Tools
Object detection · multi-object tracking · non-max suppression · geometric line-crossing logic · CSV logging
**Python · YOLOv8 (Ultralytics) · ByteTrack · OpenCV · NumPy · pandas · argparse**

### Ideas to Extend
Zone-based occupancy, dwell time, a Streamlit live dashboard, fine-tuning on a custom dataset.
