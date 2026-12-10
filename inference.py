from pathlib import Path

import cv2
import numpy as np
import torch

from model import build_model

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
CLASS_NAMES = ["Background", "Defect A", "Defect B", "Defect C", "Defect D"]
CHECKPOINT_PATH = Path(__file__).parent / "unet_efficientnet_b3_best.pth"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Per-class thresholds and minimum component areas selected in the notebook.
CLASS_POSTPROCESSING = {
    1: {"threshold": 0.05, "min_area": 0},
    2: {"threshold": 0.35, "min_area": 50},
    3: {"threshold": 0.30, "min_area": 0},
    4: {"threshold": 0.05, "min_area": 200},
}


def remove_small_components(binary_mask, min_area):
    if min_area <= 1 or not binary_mask.any():
        return binary_mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


class SurfaceGuardPredictor:
    def __init__(self, checkpoint_path=CHECKPOINT_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model()

        state_dict = torch.load(
            str(checkpoint_path),
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, rgb_image):
        resized = cv2.resize(
            rgb_image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        image = resized.astype(np.float32) / 255.0
        image = (image - MEAN) / STD
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device), resized

    @torch.inference_mode()
    def predict(self, rgb_image):
        tensor, resized_rgb = self.preprocess(rgb_image)

        # Four-way flip test-time augmentation, matching the notebook.
        p1 = torch.softmax(self.model(tensor), dim=1)
        p2 = torch.softmax(self.model(torch.flip(tensor, dims=[3])), dim=1)
        p2 = torch.flip(p2, dims=[3])
        p3 = torch.softmax(self.model(torch.flip(tensor, dims=[2])), dim=1)
        p3 = torch.flip(p3, dims=[2])
        p4 = torch.softmax(self.model(torch.flip(tensor, dims=[2, 3])), dim=1)
        p4 = torch.flip(p4, dims=[2, 3])

        probabilities = (p1 + p2 + p3 + p4) / 4.0
        confidence, predicted_class = probabilities.max(dim=1)
        predicted_class = predicted_class[0].cpu().numpy()
        confidence = confidence[0].cpu().numpy()

        # Apply the same class-specific confidence thresholds and
        # connected-component filtering selected on validation data.
        final_mask = np.zeros_like(predicted_class, dtype=np.uint8)
        for class_id, settings in CLASS_POSTPROCESSING.items():
            class_mask = (
                (predicted_class == class_id)
                & (confidence > settings["threshold"])
            )
            class_mask = remove_small_components(
                class_mask, settings["min_area"]
            )
            final_mask[class_mask] = class_id

        counts = {
            CLASS_NAMES[class_id]: int(np.count_nonzero(final_mask == class_id))
            for class_id in range(1, len(CLASS_NAMES))
        }
        present = [name for name, count in counts.items() if count > 0]

        return {
            "mask": final_mask,
            "confidence": confidence,
            "resized_image": resized_rgb,
            "counts": counts,
            "present": present,
        }
