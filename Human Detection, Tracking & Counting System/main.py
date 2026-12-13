"""
Human Detection, Tracking & Counting
------------------------------------
- YOLOv8 (deep learning) person detection
- Non-max suppression to remove overlapping boxes
- ByteTrack tracking so each person keeps an ID, even when partly hidden
- Line-crossing logic (people IN / OUT)
- Daily record of unique people stored in record_<date>.csv (pandas)

Install:
    pip install ultralytics opencv-python numpy pandas

Usage (everything else is automatic):
    python main.py -v video.mp4      # video file
    python main.py -i photo.jpg      # image file
    python main.py -c                # webcam
    python main.py -c --model yolov8m.pt
    python main.py -c --imgsz 960

Automatic behaviour:
    - Result video/image is saved in the  output/  folder
    - Daily counts are saved to  record_<date>.csv  (e.g. record_2026-12-13.csv)
    - Files are created and closed automatically
    - Press 'q' to quit
"""

import argparse
import os
import tempfile
import time
from collections import OrderedDict
from datetime import date, datetime

import cv2
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "t", "yes", "y", "1")


def resize_width(frame, max_width=800):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    new_h = int(h * max_width / w)
    return cv2.resize(frame, (max_width, new_h))


# --------------------------------------------------------------------------
# 1. Detection + tracking (YOLO + ByteTrack, with non-max suppression)
# --------------------------------------------------------------------------
TRACKER_YAML = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.4
track_buffer: 90
match_thresh: 0.8
fuse_score: True
"""


def write_tracker_config():
    """ByteTrack settings tuned for crowds/occlusion (keeps lost tracks for ~90 frames)."""
    path = os.path.join(tempfile.gettempdir(), "human_bytetrack.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(TRACKER_YAML)
    return path


class PersonDetector:
    def __init__(self, model_name="yolov8s.pt", conf=0.25, nms_thresh=0.7, imgsz=640):
        from ultralytics import YOLO  # imported here so the error is clear if missing

        self.model = YOLO(model_name)  # downloads weights on first run
        self.conf = conf
        self.nms_thresh = nms_thresh  # high value keeps people who overlap each other
        self.imgsz = imgsz
        self.tracker_cfg = write_tracker_config()

    def detect(self, frame):
        """Single image: returns a list of (x1, y1, x2, y2) boxes for people."""
        result = self.model(
            frame, classes=[0], conf=self.conf, iou=self.nms_thresh,
            imgsz=self.imgsz, verbose=False
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        # Non-max suppression (lenient threshold so partly hidden people survive)
        boxes_xywh = [
            [int(x1), int(y1), int(x2 - x1), int(y2 - y1)] for x1, y1, x2, y2 in xyxy
        ]
        keep = cv2.dnn.NMSBoxes(
            boxes_xywh, scores.tolist(), self.conf, self.nms_thresh
        )
        keep = np.array(keep).flatten().astype(int) if len(keep) else []
        return [tuple(int(v) for v in xyxy[i]) for i in keep]

    def track(self, frame):
        """Video/camera: returns [(track_id, (x1, y1, x2, y2)), ...] using ByteTrack."""
        result = self.model.track(
            frame, persist=True, tracker=self.tracker_cfg, classes=[0],
            conf=self.conf, iou=self.nms_thresh, imgsz=self.imgsz, verbose=False
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        ids = result.boxes.id.int().cpu().tolist()
        xyxy = result.boxes.xyxy.cpu().numpy()
        return [(tid, tuple(int(v) for v in box)) for tid, box in zip(ids, xyxy)]


# --------------------------------------------------------------------------
# 2. Track registry (unique people logic on top of ByteTrack IDs)
# --------------------------------------------------------------------------
class TrackRegistry:
    """
    Keeps the state of every tracked person and decides who is a NEW unique person.

    - A person is confirmed (counted) only after `min_hits` frames.
    - Tracks are kept for a long time, so a person who is hidden behind someone
      and comes back with the same ID is NOT counted again.
    - If the tracker gives a returning person a NEW ID, the new ID is merged with
      a recently lost track that disappeared nearby (not at the frame edge),
      so the same person is not counted twice.
    """

    def __init__(self, min_hits=3, merge_window=90, merge_distance=120,
                 edge_margin=40, max_disappeared=900):
        self.objects = OrderedDict()  # track id -> state dict
        self.min_hits = min_hits
        self.merge_window = merge_window
        self.merge_distance = merge_distance
        self.edge_margin = edge_margin
        self.max_disappeared = max_disappeared

    def _find_lost_match(self, centroid, w, h):
        best, best_d = None, None
        for obj in self.objects.values():
            if not obj["confirmed"] or obj["claimed"]:
                continue
            if not (1 <= obj["disappeared"] <= self.merge_window):
                continue
            cx, cy = obj["centroid"]
            if (cx < self.edge_margin or cx > w - self.edge_margin or
                    cy < self.edge_margin or cy > h - self.edge_margin):
                continue  # left through the edge: really gone
            d = np.hypot(cx - centroid[0], cy - centroid[1])
            if d <= self.merge_distance and (best_d is None or d < best_d):
                best, best_d = obj, d
        return best

    def update(self, tracks, frame_size):
        """tracks = [(id, box)]. Returns IDs that are new unique people this frame."""
        w, h = frame_size
        newly_confirmed = []
        seen = set()

        for tid, box in tracks:
            seen.add(tid)
            x1, y1, x2, y2 = box
            c = ((x1 + x2) // 2, (y1 + y2) // 2)

            obj = self.objects.get(tid)
            if obj is None:
                obj = {
                    "centroid": c, "prev": None, "box": box, "disappeared": 0,
                    "hits": 0, "confirmed": False, "claimed": False, "side": 0,
                }
                self.objects[tid] = obj
            else:
                obj["prev"] = obj["centroid"]
                obj["centroid"] = c

            obj["box"] = box
            obj["disappeared"] = 0
            obj["hits"] += 1

            if not obj["confirmed"] and obj["hits"] >= self.min_hits:
                obj["confirmed"] = True
                old = self._find_lost_match(c, w, h)
                if old is not None:
                    old["claimed"] = True      # same person came back with a new ID
                    obj["side"] = old["side"]  # keep line-crossing state
                else:
                    newly_confirmed.append(tid)

        for tid in list(self.objects.keys()):
            if tid not in seen:
                self.objects[tid]["disappeared"] += 1
                if self.objects[tid]["disappeared"] > self.max_disappeared:
                    del self.objects[tid]

        return newly_confirmed


# --------------------------------------------------------------------------
# 3. Line crossing
# --------------------------------------------------------------------------
class LineCounter:
    """
    Counts people crossing a line.
    horizontal line: moving down = IN,  moving up   = OUT
    vertical line:   moving right = IN, moving left = OUT
    A small margin (hysteresis) prevents jitter near the line from
    producing false counts.
    """

    def __init__(self, orient="horizontal", position=0.5, margin=8):
        self.orient = orient
        self.position = position
        self.margin = margin
        self.line_value = None

    def set_frame_size(self, w, h):
        self.line_value = int((h if self.orient == "horizontal" else w) * self.position)

    def draw(self, frame):
        h, w = frame.shape[:2]
        if self.orient == "horizontal":
            cv2.line(frame, (0, self.line_value), (w, self.line_value), (0, 255, 255), 2)
        else:
            cv2.line(frame, (self.line_value, 0), (self.line_value, h), (0, 255, 255), 2)

    def check(self, obj):
        """Returns 'in', 'out' or None for a tracked object."""
        if not obj["confirmed"] or obj["disappeared"] > 0:
            return None
        coord = obj["centroid"][1] if self.orient == "horizontal" else obj["centroid"][0]

        if coord < self.line_value - self.margin:
            new_side = -1
        elif coord > self.line_value + self.margin:
            new_side = 1
        else:
            return None  # inside the dead zone, wait

        old_side = obj["side"]
        obj["side"] = new_side
        if old_side == 0 or old_side == new_side:
            return None
        return "in" if new_side == 1 else "out"


# --------------------------------------------------------------------------
# 4. Daily statistics saved to a CSV file (pandas)
# --------------------------------------------------------------------------
COLUMNS = ["date", "unique_people", "entered", "exited"]


class DailyStats:
    def __init__(self):
        self.today = date.today().isoformat()
        self.unique = 0
        self.entered = 0
        self.exited = 0
        self._last_save = time.time()

    @property
    def path(self):
        """One file per day: record_2026-12-13.csv"""
        return f"record_{self.today}.csv"

    # -- file I/O ---------------------------------------------------------
    def _read(self):
        """Loads the CSV with pandas and returns {date: (unique, entered, exited)}."""
        data = {}
        if os.path.exists(self.path):
            try:
                df = pd.read_csv(self.path)
            except pd.errors.EmptyDataError:
                return data
            for row in df.itertuples(index=False):
                data[str(row.date)] = (
                    int(row.unique_people), int(row.entered), int(row.exited)
                )
        return data

    def save(self):
        """Adds this session's numbers to whatever is already stored for today."""
        data = self._read()
        u, i, o = data.get(self.today, (0, 0, 0))
        data[self.today] = (u + self.unique, i + self.entered, o + self.exited)

        df = pd.DataFrame(
            [(day, *vals) for day, vals in sorted(data.items())], columns=COLUMNS
        )
        df.to_csv(self.path, index=False)

        # after saving, session counters are folded into the file
        self.unique = self.entered = self.exited = 0
        self._last_save = time.time()

    # -- live view --------------------------------------------------------
    def totals_today(self):
        """Stored values for today + current unsaved session values."""
        u, i, o = self._read().get(self.today, (0, 0, 0))
        return u + self.unique, i + self.entered, o + self.exited

    def tick(self):
        """Handles midnight rollover and periodic autosave."""
        now_day = date.today().isoformat()
        if now_day != self.today:
            self.save()  # close out the previous day
            self.today = now_day
        elif time.time() - self._last_save > 30:
            self.save()


def auto_output_path(args, kind, ext):
    """Creates the output/ folder and a timestamped file name automatically."""
    if args["no_save"]:
        return None
    if args["output"]:
        return args["output"]
    os.makedirs("output", exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join("output", f"{kind}_{stamp}{ext}")


# --------------------------------------------------------------------------
# 5. Drawing
# --------------------------------------------------------------------------
def draw_frame(frame, tracker, boxes, line, stats, today_totals):
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for oid, obj in tracker.objects.items():
        if obj["disappeared"] > 0 or not obj["confirmed"]:
            continue
        cx, cy = obj["centroid"]
        bx1, by1 = obj["box"][0], obj["box"][1]
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(frame, f"ID {oid}", (bx1, max(by1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    line.draw(frame)

    u, i, o = today_totals
    current = sum(
        1 for ob in tracker.objects.values() if ob["confirmed"] and ob["disappeared"] == 0
    )
    lines = [
        f"In frame now : {current}",
        f"Entered      : {i}",
        f"Exited       : {o}",
        f"Unique today : {u}",
    ]
    for k, text in enumerate(lines):
        cv2.putText(frame, text, (20, 30 + 28 * k),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 0, 0), 2)
    return frame


# --------------------------------------------------------------------------
# 6. Processing modes
# --------------------------------------------------------------------------
def process_stream(cap, detector, args, is_camera):
    tracker = TrackRegistry(min_hits=3)
    line = LineCounter(args["orient"], args["line_pos"])
    stats = DailyStats()
    out_path = auto_output_path(args, "webcam" if is_camera else "video", ".mp4")
    writer = None
    out_fps = cap.get(cv2.CAP_PROP_FPS) or 20
    if out_fps <= 1 or out_fps > 120:
        out_fps = 20

    print("Detecting and tracking people... press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = resize_width(frame, 800)
            h, w = frame.shape[:2]
            if line.line_value is None:
                line.set_frame_size(w, h)

            tracks = detector.track(frame)
            boxes = [box for _, box in tracks]
            new_ids = tracker.update(tracks, (w, h))

            stats.unique += len(new_ids)
            for obj in tracker.objects.values():
                direction = line.check(obj)
                if direction == "in":
                    stats.entered += 1
                elif direction == "out":
                    stats.exited += 1

            stats.tick()
            frame = draw_frame(frame, tracker, boxes, line, stats, stats.totals_today())

            if out_path:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(out_path, fourcc, out_fps, (w, h))
                writer.write(frame)

            if not args["no_display"]:
                cv2.imshow("output", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stats.save()  # always store the counts, even on crash or Ctrl+C
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"Daily record saved to {stats.path}")
        if out_path:
            print(f"Output saved to {out_path}")


def detect_video(path, detector, args):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print("Video not found. Please enter a valid path (full path of the video).")
        return
    process_stream(cap, detector, args, is_camera=False)


def detect_camera(detector, args):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the camera.")
        return
    process_stream(cap, detector, args, is_camera=True)


def detect_image(path, detector, args):
    image = cv2.imread(path)
    if image is None:
        print("Image not found. Please enter a valid path.")
        return

    image = resize_width(image, 800)
    boxes = detector.detect(image)

    for n, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"person {n}", (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(image, f"Total Persons : {len(boxes)}", (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 0, 0), 2)

    print(f"Persons detected: {len(boxes)}")
    out_path = auto_output_path(args, "image", ".jpg")
    if out_path:
        cv2.imwrite(out_path, image)
        print(f"Output saved to {out_path}")

    if not args["no_display"]:
        cv2.imshow("output", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------
# 7. Entry point
# --------------------------------------------------------------------------
def args_parser():
    p = argparse.ArgumentParser(description="Human detection, tracking and counting")
    p.add_argument("-v", "--video", default=None, help="path to video file")
    p.add_argument("-i", "--image", default=None, help="path to image file")
    p.add_argument("-c", "--camera", type=str2bool, nargs="?", const=True,
                   default=False, help="use the webcam (just -c)")
    p.add_argument("-o", "--output", type=str, default=None,
                   help="(optional) custom path for the saved output")
    p.add_argument("--no-save", action="store_true", help="do not save output video/image")
    p.add_argument("--no-display", action="store_true", help="do not open a window")
    p.add_argument("--model", default="yolov8s.pt",
                   help="YOLO weights (yolov8n.pt = fastest, yolov8s/m/l.pt = more accurate)")
    p.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    p.add_argument("--imgsz", type=int, default=640,
                   help="YOLO input size (960 or 1280 = better for far/partly hidden people, slower)")
    p.add_argument("--line-pos", type=float, default=0.5,
                   help="counting line position as fraction of frame (0-1)")
    p.add_argument("--orient", choices=["horizontal", "vertical"], default="horizontal",
                   help="counting line orientation")
    return vars(p.parse_args())


def main():
    args = args_parser()

    if not (args["camera"] or args["video"] or args["image"]):
        print("Please provide one input: -v VIDEO, -i IMAGE or -c (webcam)")
        return

    detector = PersonDetector(args["model"], conf=args["conf"], imgsz=args["imgsz"])

    if args["camera"]:
        print("[INFO] Opening webcam.")
        detect_camera(detector, args)
    elif args["video"]:
        print("[INFO] Opening video from path.")
        detect_video(args["video"], detector, args)
    elif args["image"]:
        print("[INFO] Opening image from path.")
        detect_image(args["image"], detector, args)


if __name__ == "__main__":
    main()