import cv2
import numpy as np
import json
from pathlib import Path

from path import MODELS_DIR


class StripColorTraining:

    def __init__(self):
        
        self.expected_strip_count = 4
        self.minimum_strip_gap = 35
        self.center_crop_percent = 0.25

    # ---------------- DETECT STRIPS ----------------
    def detect_horizontal_strips(self, image):

        height, width = image.shape[:2]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, thresh = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        if np.mean(thresh) > 150:
            thresh = cv2.bitwise_not(thresh)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 3))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        projection = np.sum(mask > 0, axis=1)
        projection = np.convolve(projection, np.ones(15) / 15, mode="same")

        sorted_rows = np.argsort(projection)[::-1]
        strip_centers = []

        for y in sorted_rows:
            if projection[y] < 0.55 * np.max(projection):
                break

            if all(abs(y - c) > self.minimum_strip_gap for c in strip_centers):
                strip_centers.append(y)

            if len(strip_centers) == self.expected_strip_count:
                break

        strip_centers = sorted(strip_centers)

        strips = []
        for center_y in strip_centers:

            y1, y2 = center_y, center_y
            peak_value = projection[center_y]
            threshold_value = peak_value * 0.5

            while y1 > 0 and projection[y1] > threshold_value:
                y1 -= 1

            while y2 < height - 1 and projection[y2] > threshold_value:
                y2 += 1

            fixed_height = 15
            mid = (y1 + y2) // 2

            new_y1 = max(0, mid - fixed_height // 2)
            new_y2 = min(height - 1, mid + fixed_height // 2)

            strips.append((new_y1, new_y2))

        return strips

    def compute_gabor_texture(self, roi):

        block_features = []

        w = roi.shape[1]
        block_w = w // 4

        for b in range(4):
            x_start = b * block_w
            x_end = (b + 1) * block_w if b < 3 else w

            block = roi[:, x_start:x_end]

            if block.size == 0:
                continue

            gray = cv2.cvtColor(block, cv2.COLOR_BGR2GRAY)

            clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]

            responses = []

            for theta in thetas:
                kernel = cv2.getGaborKernel(
                    (21, 21),
                    5.0,
                    theta,
                    10.0,
                    0.5,
                    0,
                    ktype=cv2.CV_32F
                )

                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                responses.append(filtered)

            combined = np.mean(responses, axis=0)

            mean_val = float(np.mean(combined))
            std_val = float(np.std(combined))

            block_features.extend([mean_val, std_val])

        return block_features


    # ---------------- PROCESS IMAGE ----------------
    def process_image(self, img):

        img = cv2.resize(img, (640, 480))
        height, width = img.shape[:2]
        
        margin = int(width * self.center_crop_percent)
        x_start, x_end = margin, width - margin

        strips = self.detect_horizontal_strips(img)

        strip_texture_values = {}

        for strip_id, (y1, y2) in enumerate(strips, 1):

            roi = img[y1:y2, x_start:x_end]

            if roi.size == 0:
                continue
            
            '''
            # ================= SAVE EACH STRIP =================
            strip_folder = Path("output_strips") / image_name.split('.')[0]
            strip_folder.mkdir(parents=True, exist_ok=True)

            strip_path = strip_folder / f"strip_{strip_id}.png"
            cv2.imwrite(str(strip_path), roi)
            # ===================================================
            '''

            block_features = self.compute_gabor_texture(roi)

            strip_texture_values.setdefault(str(strip_id), []).append(
                block_features
            )

        return strip_texture_values

    # ---------------- TRAIN ----------------
    def train(self, input_path, model_key):

        input_path = Path(input_path)

        if not input_path.exists():
            return {"ok": False, "message": "Path not found"}

        all_strip_data = {str(i): [] for i in range(1, 5)}

        image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

        # -------- HANDLE FILE OR FOLDER --------
        if input_path.is_file():
            image_paths = [input_path]

        elif input_path.is_dir():
            image_paths = [
                p for p in input_path.iterdir()
                if p.suffix.lower() in image_extensions
            ]

        else:
            return {"ok": False, "message": "Invalid path type"}

        # -------- STEP 1: PROCESS IMAGES --------
        for image_path in image_paths:

            print("Processing:", image_path.name)

            img = cv2.imread(str(image_path))
            if img is None:
                print("❌ Failed to read:", image_path)
                continue

            strip_gabor = self.process_image(img)

            for strip_id, values in strip_gabor.items():
                all_strip_data[strip_id].extend(values)

        # -------- STEP 2: SAVE JSON --------
        material_folder = MODELS_DIR / model_key
        material_folder.mkdir(parents=True, exist_ok=True)

        output_file = material_folder / f"{model_key}.json"

        model_data = {
            "strip_texture_values": all_strip_data,
        }

        with open(output_file, "w") as f:
            json.dump(model_data, f, indent=4)

        print("\n✅ Training Completed")

        return {"ok": True}

trainer = StripColorTraining()

# # Single image
# trainer.train("test.jpg", "cotton_model")

# Folder
trainer.train(r"4strips_viscose_white_good", "gabor_vsf_blocks")