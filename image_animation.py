import argparse
import os

import cv2
import imageio
import numpy as np
import torch
from skimage.transform import resize
from skimage import img_as_ubyte

from animate import normalize_kp
from demo import load_checkpoints


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_image", required=True, help="Path to image to animate")
    parser.add_argument("-c", "--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("-v", "--input_video", required=False, help="Path to video input")
    parser.add_argument("--config", default="config/vox-256.yaml", help="Path to model config")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--camera", type=int, default=0, help="Camera index when no input video")
    parser.add_argument("--output", default="output/test.avi", help="Output video path")
    parser.add_argument("--fps", type=float, default=12, help="Output FPS")
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal flip")
    parser.add_argument("--crop", default=None, help="Optional crop as x,y,w,h")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview window")
    parser.add_argument("--display-scale", type=float, default=1.0, help="Scale preview window")
    parser.add_argument("--no-relative", dest="relative", action="store_false", default=True)
    parser.add_argument("--no-adapt-scale", dest="adapt_scale", action="store_false", default=True)
    return parser.parse_args()


def validate_args(args):
    if args.display_scale <= 0:
        raise ValueError("--display-scale must be > 0")
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")


def parse_crop(value):
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError("Crop must be x,y,w,h")
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError("Crop width/height must be positive")
    return x, y, w, h


def safe_crop(frame, crop):
    x, y, w, h = crop
    height, width = frame.shape[:2]
    x = max(0, min(x, width))
    y = max(0, min(y, height))
    x2 = max(x, min(x + w, width))
    y2 = max(y, min(y + h, height))
    if x2 == x or y2 == y:
        raise ValueError("Crop results in empty frame")
    return frame[y:y2, x:x2]


def ensure_parent_dir(path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def open_capture(input_video, camera_index):
    if input_video:
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_video}")
        return cap, True

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index: {camera_index}")
    return cap, False


def main():
    args = parse_args()
    validate_args(args)
    crop = parse_crop(args.crop)

    source_image = imageio.imread(args.input_image)
    source_image = resize(source_image, (256, 256))[..., :3]

    cpu = bool(args.cpu)
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')

    generator, kp_detector = load_checkpoints(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        cpu=(device.type == 'cpu'),
    )

    cap, from_file = open_capture(args.input_video, args.camera)

    ensure_parent_dir(args.output)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out_writer = cv2.VideoWriter(args.output, fourcc, args.fps, (256 * 3, 256), True)

    cv2_source = cv2.cvtColor(source_image.astype('float32'), cv2.COLOR_RGB2BGR)

    with torch.no_grad():
        source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2).to(device)
        kp_source = kp_detector(source)
        kp_driving_initial = None
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if not args.no_flip and not from_file:
                frame = cv2.flip(frame, 1)

            if crop is not None:
                frame = safe_crop(frame, crop)
            elif not from_file:
                x, y, w, h = 143, 87, 322, 322
                frame = frame[y:y + h, x:x + w]

            frame_resized = resize(frame, (256, 256), preserve_range=True)[..., :3].astype(np.float32)
            driving_tensor = torch.tensor(frame_resized[np.newaxis]).permute(0, 3, 1, 2).to(device)

            if kp_driving_initial is None:
                kp_driving_initial = kp_detector(driving_tensor)

            kp_driving = kp_detector(driving_tensor)
            kp_norm = normalize_kp(
                kp_source=kp_source,
                kp_driving=kp_driving,
                kp_driving_initial=kp_driving_initial,
                use_relative_movement=args.relative,
                use_relative_jacobian=args.relative,
                adapt_movement_scale=args.adapt_scale,
            )

            out = generator(source, kp_source=kp_source, kp_driving=kp_norm)
            prediction = np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0]
            prediction_bgr = cv2.cvtColor(prediction, cv2.COLOR_RGB2BGR)

            joined_frame = np.concatenate((cv2_source, prediction_bgr, frame_resized / 255.0), axis=1)
            out_writer.write(img_as_ubyte(joined_frame))
            if not args.no_preview:
                preview = joined_frame
                if args.display_scale != 1.0:
                    preview = cv2.resize(
                        preview,
                        (int(preview.shape[1] * args.display_scale), int(preview.shape[0] * args.display_scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                cv2.imshow('Image Animation', preview)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            frame_count += 1

    cap.release()
    out_writer.release()
    if not args.no_preview:
        cv2.destroyAllWindows()

    print(f"Wrote {frame_count} frames to {args.output}")


if __name__ == "__main__":
    main()
