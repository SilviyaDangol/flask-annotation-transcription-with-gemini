from flask import Flask, render_template, request, redirect, url_for
import os
import shutil

app = Flask(__name__)

SCANNED_DIR = 'annotate'
APPROVED_DIR = 'approved'
SKIPPED_DIR = 'skipped'
PROCESSED_FILE = 'processed.txt'

#  TODO : UNDO APPROVE/SKIP

def get_pairs():
    """Returns sorted list of (image_file, text_file) pairs from scanned/"""
    files = []
    for fname in sorted(os.listdir(SCANNED_DIR)):
        if fname.endswith(".png"):
            txt_name = fname.replace(".png", ".gt.txt")
            if os.path.exists(os.path.join(SCANNED_DIR, txt_name)):
                files.append((fname, txt_name))
    return files

@app.route('/')
def index():
    return redirect(url_for('review', index=0))

@app.route('/review/<int:index>')
def review(index):
    pairs = get_pairs()
    if not pairs:
        return "✅ All done! No more files to review."
    if index >= len(pairs):
        return redirect(url_for('review', index=len(pairs) - 1))

    image_file, text_file = pairs[index]
    with open(os.path.join(SCANNED_DIR, text_file), "r", encoding="utf-8") as f:
        text = f.read()
    return render_template('review.html',
                           image_file=image_file,
                           text=text,
                           index=index,
                           total=len(pairs))

@app.route('/image/<filename>')
def serve_image(filename):
    return open(os.path.join(SCANNED_DIR, filename), 'rb').read()

@app.route('/approve', methods=['POST'])
def approve():
    index = int(request.form['index'])
    image_file = request.form['image_file']
    action = request.form.get('action', 'approve')
    text_file = image_file.replace('.png', '.gt.txt')

    os.makedirs(APPROVED_DIR, exist_ok=True)
    os.makedirs(SKIPPED_DIR, exist_ok=True)

    with open(PROCESSED_FILE, 'a', encoding='utf-8') as log:
        if action == 'skip':
            # Move image to skipped folder
            src_image_path = os.path.join(SCANNED_DIR, image_file)
            dst_image_path = os.path.join(SKIPPED_DIR, image_file)
            shutil.move(src_image_path, dst_image_path)

            # Remove the associated text file if it exists
            src_text_path = os.path.join(SCANNED_DIR, text_file)
            if os.path.exists(src_text_path):
                os.remove(src_text_path)

            log.write(f"{image_file},SKIPPED\n")
        else:
            # Move image to approved folder
            src_image_path = os.path.join(SCANNED_DIR, image_file)
            dst_image_path = os.path.join(APPROVED_DIR, image_file)
            shutil.move(src_image_path, dst_image_path)

            # Save updated text
            updated_text = request.form.get('ocr_text', '')
            dst_text_path = os.path.join(APPROVED_DIR, text_file)
            with open(dst_text_path, 'w', encoding='utf-8') as f:
                f.write(updated_text)

            # Remove original text file
            src_text_path = os.path.join(SCANNED_DIR, text_file)
            if os.path.exists(src_text_path):
                os.remove(src_text_path)

            log.write(f"{image_file},APPROVED\n")

    return redirect(url_for('review', index=index + 1))


if __name__ == '__main__':
    app.run(debug=True)
