from flask import Flask, request, jsonify, render_template
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
from io import BytesIO

app = Flask(__name__)

# Load model
model = load_model("cats_vs_dogs_mobilenet.h5")

# Class labels
labels = ["cat", "dog"]

@app.route("/")
def home():
    return render_template("index.html")   # serve frontend

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    img_file = request.files["file"]
    if img_file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # ⚠️ Match training size (160x160 for MobileNetV2)
    img = image.load_img(BytesIO(img_file.read()), target_size=(160, 160))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]
    result = "dog" if prediction > 0.5 else "cat"
    confidence = float(prediction) if result == "dog" else 1 - float(prediction)

    return render_template("index.html", prediction=result, confidence=round(confidence * 100, 2))

if __name__ == "__main__":
    app.run(debug=True)
