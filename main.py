import os
import uuid
import cv2
import numpy as np
import torch
import tempfile
import shutil
import imageio
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


SAVE_DIR = r"C:\Users\hp\OneDrive\Desktop\photos_ano\video_saved"
os.makedirs(SAVE_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


os.makedirs("models", exist_ok=True)
if not os.path.exists("models/yolov8n.pt"):
    YOLO("yolov8n.pt").export(format="torchscript")
    shutil.move("yolov8n.pt", "models/yolov8n.pt")

yolo_basic = YOLO("models/yolov8n.pt").to(DEVICE)
tracker = DeepSort(max_age=30)

def draw_label(frame, text, x, y, color=(0, 255, 0)):
    """Draws a colored box and text label on the frame."""
    cv2.rectangle(frame, (x, y - 20), (x + len(text) * 10, y), color, -1)
    cv2.putText(frame, text, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def process_video_opencv(video_path, output_name=None):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    frames = []
    frame_count = 0

    if output_name is None:
        output_name = f"video_{uuid.uuid4().hex[:6]}.mp4"
    output_path = os.path.join(SAVE_DIR, output_name)

    model = yolo_basic
    names = model.names  
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 3 != 0:  
            continue

  
        frame = cv2.resize(frame, (640, 360))

    
        results = model(frame, verbose=False, conf=0.4, iou=0.45)[0]
        detections = []

        for box in results.boxes.data.tolist():
            x1, y1, x2, y2, score, cls = box
            if score < 0.4:
                continue
            cls_name = names.get(int(cls), "object")
            detections.append(([x1, y1, x2 - x1, y2 - y1], score, cls_name))

        # Update DeepSort tracker
        tracks = tracker.update_tracks(detections, frame=frame)

        # Draw boxes with class + ID
        for track in tracks:
            if not track.is_confirmed():
                continue

            x1, y1, x2, y2 = map(int, track.to_ltrb())
            obj_id = track.track_id

            # Get YOLO class name associated with the track
            cls_name = getattr(track, "det_class", None)
            if cls_name is None and len(detections) > 0:
                cls_name = detections[-1][2]
                track.det_class = cls_name
            if cls_name is None:
                cls_name = "object"

            # Label text: class + ID
            label_text = f"{cls_name} ID:{obj_id}"

            # Draw rectangle and text
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, label_text, x1, y1, color)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()

    # Save annotated video
    imageio.mimsave(output_path, frames, fps=fps // 3 if fps > 3 else fps, codec="libx264")
    return output_path

# ───────────────────────────────────────────────
# FastAPI app
# ───────────────────────────────────────────────
app = FastAPI(title="Dhriti.AI – Fast Video Annotation Service (No DeepFace)")

@app.get("/status")
def status():
    return {"status": "AI service running ✅", "device": DEVICE, "save_dir": SAVE_DIR}

@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    temp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}_{file.filename}")
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    output_name = f"annotated_{uuid.uuid4().hex}.mp4"
    output_path = process_video_opencv(temp_path, output_name)

    video_stream = open(output_path, "rb")
    return StreamingResponse(video_stream, media_type="video/mp4")

@app.get("/download/{filename}")
def download_video(filename: str):
    path = os.path.join(SAVE_DIR, filename)
    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path, media_type="video/mp4", filename=filename)
