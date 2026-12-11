import os
import torch
from flask import Flask, request, render_template, url_for
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB limit

# Load BLIP model (downloads on first startup, ~1-2 minutes)
print("Loading BLIP model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model.eval()
print("Model loaded.")

def generate_caption(image_path):
    """Generate caption using BLIP"""
    raw_image = Image.open(image_path).convert('RGB')
    inputs = processor(raw_image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50, num_beams=4)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

def generate_alt_text(caption):
    """Simplify caption into alt text (shorter, more direct)"""
    words = caption.split()
    if len(words) > 12:
        return ' '.join(words[:12]) + '...'
    return caption

@app.route('/', methods=['GET', 'POST'])
def index():
    caption = None
    alt_text = None
    image_url = None

    if request.method == 'POST':
        file = request.files.get('image')
        if file and file.filename:
            # Save uploaded image
            filename = file.filename
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)
            image_url = url_for('static', filename=f'uploads/{filename}')

            # Generate caption and alt text
            caption = generate_caption(save_path)
            alt_text = generate_alt_text(caption)

    return render_template('index.html',
                           caption=caption,
                           alt_text=alt_text,
                           image_url=image_url)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=False)
