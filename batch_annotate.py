import cv2
import os
import uuid
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import sys
from PIL import Image
from dotenv import load_dotenv
import argparse
import time


#TODO: Make images grayscale, increase contrast before sending to Gemini


load_dotenv()
# === Gemini Setup ===
# GEMINI_API_KEY = os.getenv('GOOGLE_API_KEY')
# genai.configure(api_key=GEMINI_API_KEY)
# model = genai.GenerativeModel("gemini-2.5-flash")

API_KEYS = [_.strip() for _ in os.getenv('GOOGLE_API_KEY', '').split(',') if _.strip() != '']
if len(API_KEYS) < 1:
    print("No API keys provided. Exiting...")
    sys.exit(1)

CUR_API_INDEX = 0
MODELS = []
for key in API_KEYS:
    genai.configure(api_key=key)
    MODELS.append(genai.GenerativeModel("gemini-2.5-flash"))

MAX_WORKERS = 1 if len(MODELS) <=1 else int(len(MODELS)/2)

def get_gemini_model():
    global CUR_API_INDEX
    if CUR_API_INDEX >= len(MODELS):
        CUR_API_INDEX = 0
    CUR_API_INDEX += 1
    return MODELS[CUR_API_INDEX - 1]

drawing = False
start_point = None
boxes = []
image = None
image_copy = None
drawing_enabled = True

def resize_to_screen(image, max_width=1920, max_height=1080):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
    return image

def deskew_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
    if lines is None:
        return img
    angles = []
    for line in lines:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90
        if -45 < angle < 45:
            angles.append(angle)
    if not angles:
        return img
    median_angle = np.median(angles)
    center = tuple(np.array(img.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    return cv2.warpAffine(img, rot_mat, img.shape[1::-1], flags=cv2.INTER_LINEAR)

def draw_box(event, x, y, flags, param):
    global drawing, start_point, boxes, image_copy, drawing_enabled
    if not drawing_enabled:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        image_copy = image.copy()
        cv2.rectangle(image_copy, start_point, (x, y), (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_point = (x, y)
        boxes.append((start_point, end_point))
        cv2.rectangle(image_copy, start_point, end_point, (0, 255, 0), 2)

def extract_text_BB_from_image(uid, cropped, save_dir, parent_fname=None):
    while True:
        try:
            rgb_image = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_image)

            response = get_gemini_model().generate_content([
                "Extract the text from this image. Return the original text only. The language must be Nepali",
                pil_img
            ])
            text = response.text.strip() if hasattr(response, "text") else None
            print(f"[{uid}] → {text}")
            break
        except Exception as e:
            print(e)
            print("Exception: Retrying in 5 seconds...")
            time.sleep(5)

    uid = str(uuid.uuid4())
    base_name = f"{uid}_{parent_fname}" if parent_fname else uid
    img_fname = f"{base_name}.png"
    text_fname = f"{base_name}.gt.txt"
    fail_dir = os.path.join(save_dir, "failed_Imgs")
    os.makedirs(fail_dir, exist_ok=True)
    final_dir = save_dir if text is not None else fail_dir

    try:
        img_path = os.path.join(final_dir, img_fname)
        pil_img.save(img_path, format="PNG", quality=95)
    except Exception as e:
        print(f"[{uid}] Image save failed: {e}")

    txt_path = os.path.join(final_dir, text_fname)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text if text else "[None]")
    return uid, text

def get_image_list(folder, start_index=0):
    all_imgs = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.endswith(".xml")
    ])
    log_path = os.path.join(folder, "processed.txt")
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            done = set(line.strip() for line in f)
    else:
        done = set()
    filtered = [f for i, f in enumerate(all_imgs) if f not in done and i >= start_index]
    return filtered, log_path

def save_to_log(log_path, filename):
    with open(log_path, "a") as f:
        f.write(filename + "\n")


def annotate(image_path, save_dir="outputs", log_path=None):
    global image, image_copy, boxes, drawing_enabled
    boxes = []
    drawing_enabled = True
    parent_fname = os.path.splitext(os.path.basename(image_path))[0]

    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to read image: {image_path}")
        return

    image = deskew_image(image)
    image = resize_to_screen(image, max_width=1920, max_height=1080)  # Bigger display
    image_copy = image.copy()

    # Make window resizable
    cv2.namedWindow("Annotate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Annotate", 1600, 1000)

    cv2.setMouseCallback("Annotate", draw_box)

    print(f"\n🖼️ Annotating: {os.path.basename(image_path)}")
    print("Controls: [s] Save & Extract  [u] Undo  [k] Skip Image  [q] Quit")

    while True:
        cv2.imshow("Annotate", image_copy)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            drawing_enabled = False
            print("Processing...")

            crops = []

            h, w = image.shape[:2]
            invalid_boxes = []  # To remember skipped boxes for highlighting

            for (pt1, pt2) in boxes:
                # Ensure coordinates are inside image bounds
                x1, y1 = max(0, min(pt1[0], pt2[0])), max(0, min(pt1[1], pt2[1]))
                x2, y2 = min(w, max(pt1[0], pt2[0])), min(h, max(pt1[1], pt2[1]))

                # Check if crop has positive width & height
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    print(f"[WARN] Skipped invalid crop (zero size) for {parent_fname}")
                    invalid_boxes.append(((x1, y1), (x2, y2)))
                    continue

                cropped = image[y1:y2, x1:x2]

                if cropped.size == 0:
                    print(f"[WARN] Skipped empty crop for {parent_fname}")
                    invalid_boxes.append(((x1, y1), (x2, y2)))
                    continue

                uid = str(uuid.uuid4())[:8]
                crops.append((uid, cropped))

            # Highlight skipped boxes in red
            for (pt1, pt2) in invalid_boxes:
                cv2.rectangle(image_copy, pt1, pt2, (0, 0, 255), 2)
                cv2.putText(image_copy, "Skipped", (pt1[0], pt1[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [executor.submit(extract_text_BB_from_image, uid, crop, save_dir, parent_fname) for uid, crop in crops]
                for future in as_completed(futures):
                    uid, text = future.result()
                    print(f"[{uid}] → {text}")

            save_to_log(log_path, os.path.basename(image_path))
            print("✓ Saved. Moving to next...")
            cv2.destroyAllWindows()
            return

        elif key == ord('k'):  # Skip image
            print("⏭️ Skipping image (marked as trash).")
            save_to_log(log_path, os.path.basename(image_path))
            cv2.destroyAllWindows()
            return

        elif key == ord('u'):
            if boxes:
                boxes.pop()
                image_copy = image.copy()
                for idx, box in enumerate(boxes):
                    cv2.rectangle(image_copy, box[0], box[1], (0, 255, 0), 2)
                    cv2.putText(image_copy, str(idx + 1), (box[0][0], box[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                print("No boxes to undo.")
        elif key == ord('q'):
            print("Quitting...")
            cv2.destroyAllWindows()
            exit()

def main(folder, save_dir="outputs", start_index=0):
    images, log_path = get_image_list(folder, start_index)
    total = len(images)
    if total == 0:
        print("✅ All images processed or none found.")
        return

    print(f"📂 Starting annotation — {total} images remaining.")
    for idx, img_file in enumerate(images):
        print(f"\n[{idx + 1}/{total}]")Dangol
        full_path = os.path.join(folder, img_file)
        annotate(full_path, save_dir, log_path)
def get_image_list(folder, start_index=0):
    all_imgs = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.endswith(".xml")
    ])
    print(f"[DEBUG] Total images found: {len(all_imgs)}")
    print(f"[DEBUG] First 10 images: {all_imgs[:10]}")

    log_path = os.path.join(folder, "processed.txt")
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            done = set(line.strip() for line in f)
        print(f"[DEBUG] Processed images count: {len(done)}")
    else:
        done = set()
        print("[DEBUG] No processed.txt found")

    filtered = [f for i, f in enumerate(all_imgs) if f not in done and i >= start_index]

    print(f"[DEBUG] Images after filtering and start_index: {len(filtered)}")
    if len(filtered) > 0:
        print(f"[DEBUG] Next image to process: {filtered[0]}")
    return filtered, log_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Folder with images and XMLs")
    parser.add_argument("--save_dir", default="np_dataset_", help="Directory to save cropped images and text")
    parser.add_argument("--start_index", type=int, default=0, help="Start index to resume annotation")
    args = parser.parse_args()
    main(args.folder, args.save_dir, args.start_index)
