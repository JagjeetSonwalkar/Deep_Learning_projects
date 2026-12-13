# Human Detection, Tracking & Counting

A Python project that detects people in an image, a video or a live webcam, gives each person an ID, counts how many people **enter and exit** through a line, and saves the **number of unique people per day** in a CSV file.

It uses **YOLOv8** (deep learning) for detection and **ByteTrack** for tracking.

---

## Features

- Detects people in **images, videos and webcam**
- **Non-max suppression** removes duplicate boxes on the same person
- Works better when people **stand behind each other** (partly hidden)
- **Tracking:** every person keeps the same ID while moving
- **Unique count:** the same person is not counted again when they come back
- **Line crossing:** counts people going **IN** and **OUT**
- **Daily record:** saved automatically as `record_<date>.csv`
- **Output saved automatically** in the `output/` folder

---

## Requirements

- Python 3.8 or newer
- A webcam (only for webcam mode)
- Internet on the first run (to download the YOLO model, about 20 MB)

Install the libraries:

```bash
pip install ultralytics opencv-python numpy pandas
```

---

## How to Run

```bash
python main.py -v video.mp4     # use a video file
python main.py -i photo.jpg     # use an image
python main.py -c               # use the webcam
```

Press **q** to stop a video or the webcam.

That is all you need. Everything else is automatic.

---

## What You Get

| Output | Where | Example |
|---|---|---|
| Result video / image | `output/` folder | `output/video_2026-12-13_15-05-39.mp4` |
| Daily record | Same folder as `main.py` | `record_2026-12-13.csv` |

Example of the record file:

```
date,unique_people,entered,exited
2026-12-13,7,3,3
```

- If you run the program many times on the same day, the numbers are **added** to that day's file.
- A **new file** is created automatically for a new day.
- Files are saved every 30 seconds and when you quit, so nothing is lost.

---

## On-Screen Information

| Text | Meaning |
|---|---|
| In frame now | People visible right now |
| Entered | People who crossed the yellow line going down (or right) |
| Exited | People who crossed the yellow line going up (or left) |
| Unique today | Different people counted today |

---

## Optional Settings

You do not need these, but you can use them:

| Option | What it does | Default |
|---|---|---|
| `--model yolov8m.pt` | Use a bigger, more accurate model (slower) | `yolov8s.pt` |
| `--imgsz 960` | Better for far away or partly hidden people (slower) | `640` |
| `--conf 0.4` | Detection confidence (higher = fewer false detections) | `0.25` |
| `--line-pos 0.6` | Move the counting line (0 to 1 of frame size) | `0.5` |
| `--orient vertical` | Use an up-down line instead of a side-to-side line | `horizontal` |
| `--no-save` | Do not save the output video / image | off |
| `--no-display` | Do not open a window | off |
| `-o name.mp4` | Choose your own output file name | auto |

Example:

```bash
python main.py -v video.mp4 --model yolov8m.pt --line-pos 0.6 --orient vertical
```

---

## How It Works

1. **Read** a frame from the image, video or webcam.
2. **Detect** people with YOLOv8 and remove overlapping boxes (non-max suppression).
3. **Track** each person with ByteTrack so they keep the same ID.
4. **Check unique people:** a person is counted after they are seen for a few frames. If a person was hidden and comes back, they are not counted again.
5. **Check the line:** if a person's centre moves from one side of the line to the other, count it as IN or OUT.
6. **Draw** boxes, IDs, the line and the counts on the frame.
7. **Save** the output and update the daily CSV record.

---

## Project Structure

```
project/
├── main.py                      # the whole program
├── README.md                    # this file
├── output/                      # saved videos and images (auto created)
└── record_2026-12-13.csv        # daily record (auto created)
```

---

## Tips for Better Results

- Place the camera **high and tilted down**, so people overlap less.
- Make sure there is **good light**.
- Put the counting line where people **walk across it**, for example at a door.
- For crowded places use `--model yolov8m.pt` or `--imgsz 960`.

---

## Limitations

- If a person is fully hidden for more than about 3 seconds and comes back far from where they disappeared, they may be counted twice.
- People who look very similar can sometimes get their IDs swapped.
- In very crowded scenes, some people will still be missed.
- A CPU can be slow with bigger models. A GPU makes it much faster.

---

## Future Improvements

- Add a person re-identification model for more accurate unique counting
- Show daily and weekly charts from the CSV files
- Support several cameras
- Add a web dashboard to see live counts
- Send an alert when too many people are in an area

---

## Technologies Used

Python, OpenCV, YOLOv8 (Ultralytics), ByteTrack, NumPy, Pandas
