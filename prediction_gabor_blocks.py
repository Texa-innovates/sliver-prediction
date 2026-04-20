import cv2
import numpy as np
import json
from pathlib import Path

from path import MODELS_DIR


# raw_img is an optional output (defect raw frame without annotation).
# If not used, it can be removed — but ensure all return formats
# (process_frame) return remove raw_img, len(strip) return remove one vis, and (model not found) return remove one img.

class StripColorPrediction:

    def __init__(self, color_threshold=100.0):

        self.expected_strip_count = 4
        self.minimum_strip_gap = 35
        self.center_crop_percent = 0.25
        self.color_threshold = color_threshold

    # ---------------- LOAD MODEL ----------------

    def load_model(self, model_key):
        try:

            model_path = MODELS_DIR / f"{model_key}.json"

            if not model_path.exists():
                model_path = MODELS_DIR / model_key / f"{model_key}.json"

            if not model_path.exists():
                return None

            with open(model_path, "r") as f:
                return json.load(f)
        
        except Exception as e:
            print("Load Model Error :",e)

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
            threshold = peak_value * 0.5

            while y1 > 0 and projection[y1] > threshold:
                y1 -= 1

            while y2 < height - 1 and projection[y2] > threshold:
                y2 += 1

            fixed_height = 15
            mid = (y1 + y2) // 2

            new_y1 = max(0, mid - fixed_height // 2)
            new_y2 = min(height - 1, mid + fixed_height // 2)

            strips.append((new_y1, new_y2))

        return strips

    # ---------------- PROCESS IMAGE ----------------
    def process_frame(self, img, model_data):

        img = cv2.resize(img, (640, 480))
        height, width = img.shape[:2]
        
        margin = int(width * self.center_crop_percent)
        x_start, x_end = margin, width - margin

        vis = img.copy()
        strips = self.detect_horizontal_strips(img)

        if len(strips) != self.expected_strip_count:
            detected = len(strips)
            missing = self.expected_strip_count - detected

            text1 = "STRIP MISSING"
            text2 = f"Missing Strip Count: {missing}"

            cv2.putText(
                vis,
                text1,
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

            cv2.putText(
                vis,
                text2,
                (50, 90),  # 👈 move down (y + 40)
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )
            return "strip missing", vis, vis, 0, []


        strip_texture_values = model_data["strip_texture_values"]
        
        threshold = self.color_threshold

        results = []

        for i, (y1, y2) in enumerate(strips, 1):

            roi = img[y1:y2, x_start:x_end]

            if roi.size == 0:
                results.append("EMPTY")
                continue

            # -------- GABOR + CLAHE --------
            block_features = []

            w = roi.shape[1]
            block_w = w // 4

            for b in range(4):
                bx1 = x_start + b * block_w
                bx2 = x_start + (b + 1) * block_w if b < 3 else x_end

                block = img[y1:y2, bx1:bx2]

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

            # -------- COMPARE --------
            ref_list = strip_texture_values.get(str(i), [])

            if len(ref_list) == 0:
                results.append("UNKNOWN")
                continue

            block_diffs = []

            for ref in ref_list:
                diffs = [abs(r - t) for r, t in zip(ref, block_features)]
                
                # group into blocks (2 values per block)
                block_diff = [
                    diffs[0] + diffs[1],
                    diffs[2] + diffs[3],
                    diffs[4] + diffs[5],
                    diffs[6] + diffs[7]
                ]
                
                block_diffs.append(block_diff)

            # take min across references
            min_block_diff = np.min(block_diffs, axis=0)

            w = x_end - x_start
            block_w = w // 4

            for b in range(4):
                bx1 = x_start + b * block_w
                bx2 = x_start + (b + 1) * block_w if b < 3 else x_end

                diff = min_block_diff[b]

                if diff <= threshold:
                    color = (0, 255, 0)
                    label = "GOOD"
                else:
                    color = (0, 0, 255)
                    label = "DEFECT"

                cv2.rectangle(vis, (bx1, y1), (bx2, y2), color, 2)

                text = f"{diff:.1f}"

                (text_w, text_h), _ = cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    1
                )

                text_x = bx1 + (bx2 - bx1 - text_w) // 2
                text_y = y1 + (y2 - y1 + text_h) // 2

                cv2.putText(
                        vis,
                        text,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA
                )

                if any(d > threshold for d in min_block_diff):
                    status = "DEFECT"
                else:
                    status = "GOOD"

                results.append(status)

        bad_strip_indices = [i for i, r in enumerate(results, 1) if r == "DEFECT"]
        bad_strip_count = len(bad_strip_indices)

        if len(strips) != self.expected_strip_count:
            status = "strip missing"
        elif bad_strip_count == 0:
            status = "good"
        else:
            status = "defect"

        raw_img = img
        processed_img = vis

        return status, processed_img, raw_img, bad_strip_count, bad_strip_indices

    # ---------------- ----------------
    def process_image(self, img, model_key):
        model_data = self.load_model(model_key)

        if model_data is None:
            print("❌ MODEL NOT FOUND")
            vis = img.copy()
            return "error", vis, img, 0, []

        return self.process_frame(img, model_data)

if __name__ == "__main__":

    predictor = StripColorPrediction()

    input_path = "4strips_lmmd_bad_4"   # file / folder
    model_key = "gabor_vsf_blocks"  

    output_dir = Path("checking_gabor")
    output_dir.mkdir(exist_ok=True)

    input_path = Path(input_path)

    # Handle file / folder
    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = list(input_path.glob("*.*"))

    for img_path in image_paths:

        print(f"\nProcessing: {img_path.name}")

        img = cv2.imread(str(img_path))

        if img is None:
            print("❌ Failed to load image")
            continue

        gabor_img = predictor.apply_gabor_full_image(img)

        status, processed_img, raw_img, bad_count, bad_indices = predictor.process_image(
            img, model_key
        )

        print("Status:", status)

        # ---------------- SAVE IMAGE ----------------
        output_path = output_dir / f"{img_path.stem}_result.png"
        cv2.imwrite(str(output_path), processed_img)

        print(f"✅ Saved: {output_path}")
