from flask import Flask, flash, request, redirect, url_for, render_template
import urllib.request
import os
import sys
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

# Create a custom Unpickler to handle old keras module
class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Map old keras module to tensorflow.keras
        if module == 'keras.preprocessing.text' and name == 'Tokenizer':
            return Tokenizer
        if module == 'keras.preprocessing.sequence' and name == 'pad_sequences':
            return pad_sequences
        return super().find_class(module, name)

# Custom LSTM to handle legacy time_major parameter
class LegacyLSTM(tf.keras.layers.LSTM):
    def __init__(self, *args, **kwargs):
        # Remove time_major if present
        kwargs.pop('time_major', None)
        super().__init__(*args, **kwargs)

# Register custom objects
custom_objects = {
    'LSTM': LegacyLSTM
}

app = Flask(__name__)

# Load tokenizer using custom unpickler
with open("tokenizer.p", "rb") as f:
    unpickler = CustomUnpickler(f)
    tokenizer = unpickler.load()

# Load model with custom objects handling
try:
    model = load_model('model_9.h5', custom_objects=custom_objects)
except Exception as e:
    print(f"Error: {e}")
    # Try alternative loading
    model = load_model('model_9.h5', compile=False, custom_objects=custom_objects)

xception_model = Xception(include_top=False, pooling="avg")
max_length = 32

def extract_features_test(filename, model):
        try:
            image = Image.open(filename)
        except:
            print("ERROR: Couldn't open image! Make sure the image path and extension is correct")
            return None
        image = image.resize((299,299))
        image = np.array(image)
        if image.ndim == 2:
            image = np.stack((image,)*3, axis=-1)
        if image.shape[2] == 4:
            image = image[..., :3]
        image = np.expand_dims(image, axis=0)
        image = preprocess_input(image)
        feature = model.predict(image)
        return feature

def word_for_id(integer, tokenizer):
    return tokenizer.index_word.get(integer)


def generate_desc(model, tokenizer, photo, max_length, beam_width=3):
    if photo is None:
        return ''

    start_token = 'start' if 'start' in tokenizer.word_index else 'startseq'
    end_token = 'end' if 'end' in tokenizer.word_index else 'endseq'

    def decode_sequence(sequence_tokens):
        words = []
        for token in sequence_tokens:
            word = word_for_id(token, tokenizer)
            if word is None or word == start_token:
                continue
            if word == end_token:
                break
            words.append(word)
        return ' '.join(words)

    if beam_width <= 1:
        in_text = start_token
        for _ in range(max_length):
            sequence = tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=max_length)
            pred = model.predict([photo, sequence], verbose=0)
            pred = np.argmax(pred)
            word = word_for_id(pred, tokenizer)
            if word is None or word == end_token:
                break
            in_text += ' ' + word
        return decode_sequence(tokenizer.texts_to_sequences([in_text])[0])

    sequences = [[[tokenizer.word_index[start_token]], 0.0]]
    completed = []
    for _ in range(max_length):
        all_candidates = []
        for seq, score in sequences:
            if seq[-1] == tokenizer.word_index[end_token]:
                completed.append((seq, score))
                continue
            padded = pad_sequences([seq], maxlen=max_length)
            y_pred = model.predict([photo, padded], verbose=0)[0]
            top_indices = np.argsort(y_pred)[-beam_width:][::-1]
            for idx in top_indices:
                candidate = seq + [int(idx)]
                candidate_score = score - np.log(y_pred[idx] + 1e-12)
                all_candidates.append([candidate, candidate_score])
        sequences = sorted(all_candidates, key=lambda x: x[1])[:beam_width]
        if not sequences:
            break
    completed.extend(sequences)
    best_seq = min(completed, key=lambda x: x[1])[0]
    return decode_sequence(best_seq)


def clearCaption(description):
    query = description
    stopwords = ['start','end','startseq','endseq']
    querywords = query.split()
    resultwords  = [word for word in querywords if word.lower() not in stopwords]
    result = ' '.join(resultwords)
    return result


@app.route("/", methods=['GET', 'POST'])
def main():
	return render_template("index.html")

@app.route("/submit", methods = ['GET', 'POST'])
def get_output():
    description = ''
    img_path = None
    if request.method == 'POST':
        try:
            print("DEBUG: /submit POST received")
            if 'my_image' not in request.files:
                raise ValueError("No file field 'my_image' in request")
            img = request.files['my_image']
            if img.filename == '':
                raise ValueError("Uploaded file has no filename")
            img_path = os.path.join("static", os.path.basename(img.filename))
            img.save(img_path)
            photo = extract_features_test(img_path, xception_model)
            description = generate_desc(model, tokenizer, photo, max_length)
            description = clearCaption(description)
        except Exception as e:
            import traceback
            traceback.print_exc()
            description = f"Error processing image: {e}"
    return render_template("index.html", prediction = description, img_path = img_path)

if __name__ =='__main__':
    #app.debug = True
    app.run(debug = True, use_reloader=False)
     
     