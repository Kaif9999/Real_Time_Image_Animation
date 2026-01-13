import os
from pathlib import Path
from typing import List, Callable, Optional
import imageio
from tqdm import tqdm
from skimage.transform import resize
import torch
import numpy as np

class BatchProcessor:
    def __init__(self, generator, kp_detector):
        self.generator = generator
        self.kp_detector = kp_detector

    def process_image_batch(self, source_images: List[str], driving_video: str,
                           output_dir: str, size=(256, 256)):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        driving_frames = self._load_video(driving_video, size)

        results = []
        for source_path in tqdm(source_images, desc="Processing images"):
            try:
                source_img = self._load_image(source_path, size)
                output_file = output_path / f"{Path(source_path).stem}_animated.mp4"

                predictions = self._animate(source_img, driving_frames)
                self._save_video(predictions, output_file)

                results.append({'source': source_path, 'output': str(output_file), 'status': 'success'})
            except Exception as e:
                results.append({'source': source_path, 'error': str(e), 'status': 'failed'})

        return results

    def process_video_batch(self, input_videos: List[str], output_dir: str,
                           processing_fn: Optional[Callable] = None):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results = []
        for video_path in tqdm(input_videos, desc="Processing videos"):
            try:
                output_file = output_path / Path(video_path).name

                if processing_fn:
                    processing_fn(video_path, output_file)
                    results.append({'input': video_path, 'output': str(output_file), 'status': 'success'})
                else:
                    results.append({'input': video_path, 'status': 'skipped'})
            except Exception as e:
                results.append({'input': video_path, 'error': str(e), 'status': 'failed'})

        return results

    def _load_image(self, image_path: str, size=(256, 256)):
        image = imageio.imread(image_path)
        image = resize(image, size)[..., :3]
        return image

    def _load_video(self, video_path: str, size=(256, 256)):
        reader = imageio.get_reader(video_path)
        frames = []
        try:
            for frame in reader:
                frames.append(resize(frame, size)[..., :3])
        finally:
            reader.close()
        return frames

    def _animate(self, source_image, driving_frames, relative=True,
                adapt_movement_scale=True, cpu=False):
        with torch.no_grad():
            predictions = []
            source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)

            if not cpu:
                source = source.cuda()

            kp_source = self.kp_detector(source)

            if len(driving_frames) > 0:
                first_frame = torch.tensor(driving_frames[0][np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
                if not cpu:
                    first_frame = first_frame.cuda()
                kp_driving_initial = self.kp_detector(first_frame)

                for frame in driving_frames:
                    frame_tensor = torch.tensor(frame[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
                    if not cpu:
                        frame_tensor = frame_tensor.cuda()

                    kp_driving = self.kp_detector(frame_tensor)

                    from animate import normalize_kp
                    kp_norm = normalize_kp(
                        kp_source=kp_source,
                        kp_driving=kp_driving,
                        kp_driving_initial=kp_driving_initial,
                        use_relative_movement=relative,
                        use_relative_jacobian=relative,
                        adapt_movement_scale=adapt_movement_scale
                    )

                    out = self.generator(source, kp_source=kp_source, kp_driving=kp_norm)
                    predictions.append(np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0])

        return predictions

    def _save_video(self, frames, output_path, fps=25):
        from skimage import img_as_ubyte
        imageio.mimsave(output_path, [img_as_ubyte(frame) for frame in frames], fps=fps)

    def get_batch_statistics(self, results: List[dict]) -> dict:
        total = len(results)
        successful = sum(1 for r in results if r.get('status') == 'success')
        failed = sum(1 for r in results if r.get('status') == 'failed')

        return {
            'total': total,
            'successful': successful,
            'failed': failed,
            'success_rate': (successful / total * 100) if total > 0 else 0
        }
