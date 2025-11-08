import cv2
import os
import uuid
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import io
import argparse
from PIL import Image
from dotenv import load_dotenv

load_dotenv()


# === Gemini Setup ===
GEMINI_API_KEY = os.getenv('GOOGLE_API_KEY')  # Replace with your API key
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

# === Globals for Drawing ===
drawing = False
start_point = None
boxes = []
image = None
image_copy = None
drawing_enabled = True

def resize_to_screen(image, max_width=1200, max_height=800):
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
        return img  # no lines detected, return as-is

    angles = []
    for line in lines:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90
        if -45 < angle < 45:  # filter vertical-ish angles
            angles.append(angle)
    
    if not angles:
        return img
    
    median_angle = np.median(angles)
    center = tuple(np.array(img.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(img, rot_mat, img.shape[1::-1], flags=cv2.INTER_LINEAR)
    return rotated
 

# === Mouse Callback ===
def draw_box(event, x, y, flags, param):
    global drawing, start_point, boxes, image_copy,drawing_enabled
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

# === Gemini OCR Function ===
def extract_text_BB_from_image(uid, cropped, save_dir, parent_fname=None):
    try:
        # Convert OpenCV BGR to RGB
        rgb_image = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_image)
        # # Convert image to bytes for Gemini
        # buf = io.BytesIO()
        # pil_img.save(buf, format="JPEG", quality=95)
        # img_bytes = buf.getvalue()

        # Gemini API call
        response = model.generate_content([
            "Extract the text from this image. Return the original text only.",
            pil_img
        ])
        text = response.text.strip() if hasattr(response, "text") else None

    except Exception as e:
        text =None
        print(e)
        # img_path = os.path.join(save_dir, f"{uid}_error.jpg")
        # cv2.imwrite(img_path, cropped)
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
    # Save label to text file
    final_text = text if text is not None else "[None]"
    txt_path = os.path.join(final_dir, text_fname)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(final_text)

    return uid, final_text
        

    

# === Main Annotation Function ===
def annotate(image_path, save_dir="outputs"):
    global image, image_copy,  drawing_enabled
    os.makedirs(save_dir, exist_ok=True)
    parent_fname= os.path.split(image_path)[1].split('.')[0]
    image = cv2.imread(image_path)
    # === Apply deskewing + resizing ===
    image = deskew_image(image)
    image = resize_to_screen(image)
    image_copy = image.copy()
    cv2.namedWindow("Annotate")
    cv2.setMouseCallback("Annotate", draw_box)

    print(""" Annotate image with bounding boxes and extract text using Gemini.\n
            Controls:\n
              - Draw boxes with the mouse\n
             - Press 's' to save and extract text\n
             - Press 'u' to undo last box\n
             - Press 'q' to quit without saving""")

    while True:
        cv2.imshow("Annotate", image_copy)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            drawing_enabled = False
            print("Processing annotations in parallel...")

            crops = []
            for (pt1, pt2) in boxes:
                x1, y1 = pt1
                x2, y2 = pt2
                cropped = image[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)]
                uid = str(uuid.uuid4())[:8]
                crops.append((uid, cropped))

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(extract_text_BB_from_image, uid, crop, save_dir, parent_fname) for uid, crop in crops]
                for future in as_completed(futures):
                    uid, text = future.result()
                    print(f"[{uid}] → {text}")

            # Draw completion message
            cv2.putText(image_copy, "✓ DONE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            print("✓ DONE")
            cv2.imshow("Annotate", image_copy)
            cv2.waitKey(1500)
            cv2.destroyAllWindows()
            break
        elif key == ord('u'):
            if boxes:
                print("Undo last box.")
                boxes.pop()
                image_copy = image.copy()
                for idx, box in enumerate(boxes):
                    cv2.rectangle(image_copy, box[0], box[1], (0, 255, 0), 2)
                    # Put number at the top-left corner of the box
                    cv2.putText(image_copy, str(idx + 1), (box[0][0], box[0][1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(image_copy, "Undo last box", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                print("No boxes to undo.")
                image_copy = image.copy()
                cv2.putText(image_copy, "No boxes to undo.", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        elif key == ord('q'):
            break
    cv2.destroyAllWindows()


# === Run ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Annotate image with bounding boxes and extract text using Gemini.\n"
            "Controls:\n"
            "  - Draw boxes with the mouse\n"
            "  - Press 's' to save and extract text\n"
            "  - Press 'u' to undo last box\n"
            "  - Press 'q' to quit without saving"
        ),
        formatter_class=argparse.RawTextHelpFormatter  # Allows multiline formatting
    )
    parser.add_argument("image_path", type=str, help="Path to the input image")
    parser.add_argument("--save_dir", type=str, default="np_dataset_", help="Directory to save extracted data")
    args = parser.parse_args()

    annotate(args.image_path, args.save_dir)
