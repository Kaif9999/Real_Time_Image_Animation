import cv2
import numpy as np
from pathlib import Path

class VideoProcessor:
    def __init__(self):
        self.supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv']

    def get_video_info(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'codec': int(cap.get(cv2.CAP_PROP_FOURCC))
        }

        cap.release()
        return info

    def extract_frames(self, video_path, output_dir, frame_interval=1):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                frame_path = output_path / f'frame_{saved_count:06d}.png'
                cv2.imwrite(str(frame_path), frame)
                saved_count += 1

            frame_count += 1

        cap.release()
        return saved_count

    def resize_video(self, input_path, output_path, width, height):
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resized_frame = cv2.resize(frame, (width, height))
            out.write(resized_frame)

        cap.release()
        out.release()

    def apply_stabilization(self, frame, prev_frame, smoothing_radius=5):
        if prev_frame is None:
            return frame, frame

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200,
                                           qualityLevel=0.01,
                                           minDistance=30,
                                           blockSize=3)

        if prev_pts is None:
            return frame, frame

        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray,
                                                         prev_pts, None)

        idx = np.where(status == 1)[0]
        if len(idx) < 4:
            return frame, frame

        prev_pts = prev_pts[idx]
        curr_pts = curr_pts[idx]

        m, _ = cv2.estimateAffinePartial2D(prev_pts, curr_pts)

        if m is None:
            return frame, frame

        stabilized = cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]))

        return stabilized, frame

    def detect_faces(self, frame):
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        return faces

    def crop_to_face(self, frame, padding=50):
        faces = self.detect_faces(frame)

        if len(faces) == 0:
            return frame

        x, y, w, h = faces[0]

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)

        return frame[y1:y2, x1:x2]

    def enhance_frame(self, frame, brightness=1.0, contrast=1.0, saturation=1.0):
        enhanced = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)

        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        enhanced = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return enhanced
