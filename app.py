from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
import urllib.request

app = Flask(__name__)

MODELS = {
    "emotion-ferplus-8.onnx": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "yolox_tiny.onnx": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
}

for path, url in MODELS.items():
    if not os.path.exists(path):
        print(f"Downloading {path}...")
        urllib.request.urlretrieve(url, path)

emotion_net = cv2.dnn.readNetFromONNX("emotion-ferplus-8.onnx")
phone_net = cv2.dnn.readNetFromONNX("yolox_tiny.onnx")
face_detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7, 0.3
)

EMOTIONS = ["neutral", "happiness", "surprise", "sadness",
            "anger", "disgust", "fear", "contempt"]
PHONE_CLASS = 67  # COCO "cell phone"


def predict_emotion(gray_face):
    blob = cv2.resize(gray_face, (64, 64)).astype(np.float32).reshape(1, 1, 64, 64)
    emotion_net.setInput(blob)
    out = emotion_net.forward()[0]
    e = np.exp(out - out.max())
    p = dict(zip(EMOTIONS, (e / e.sum()).tolist()))

    scores = {
        "normal": p["neutral"] + p["contempt"],
        "happy": p["happiness"],
        "sad": p["sadness"],
        "scared": p["fear"],
        "surprised": p["surprise"],
        "angry": p["anger"] + p["disgust"],
    }
    top = max(scores, key=scores.get)
    # Model me "nervous" class nahi hai, ye sirf andaza hai
    if top != "happy" and p["fear"] + p["sadness"] + p["surprise"] > 0.35:
        top = "nervous"
    return top, scores


def head_direction(face):
    rex, rey, lex, ley, nx, ny, rmx, rmy, lmx, lmy = face[4:14]
    eye_x, eye_y = (rex + lex) / 2, (rey + ley) / 2
    mouth_y = (rmy + lmy) / 2
    yaw = (nx - eye_x) / max(abs(lex - rex), 1)
    pitch = (ny - eye_y) / max(mouth_y - eye_y, 1)

    if abs(yaw) > 0.35:
        return "side"
    if pitch > 0.8:
        return "down"
    if pitch < 0.25:
        return "up"
    return "center"


def detect_phone(image):
    h, w = image.shape[:2]
    r = min(416 / h, 416 / w)
    resized = cv2.resize(image, (int(w * r), int(h * r)))
    canvas = np.full((416, 416, 3), 114, dtype=np.uint8)
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    phone_net.setInput(canvas.transpose(2, 0, 1)[None].astype(np.float32))
    out = phone_net.forward()[0]
    return bool((out[:, 4] * out[:, 5 + PHONE_CLASS]).max() > 0.35)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "service": "emotion-detection-api"})


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"success": False, "message": "No image uploaded"}), 400

    data = np.frombuffer(request.files["image"].read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        return jsonify({"success": False, "message": "Invalid image"}), 400

    h, w = image.shape[:2]
    face_detector.setInputSize((w, h))
    _, faces = face_detector.detect(image)
    faces = [] if faces is None else faces

    alerts = []
    emotion, scores, direction = "unknown", {}, "unknown"

    if len(faces) == 0:
        alerts.append("NO_FACE")
    else:
        if len(faces) > 1:
            alerts.append("MULTIPLE_FACES")

        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = face[:4].astype(int)
        crop = image[max(0, y):min(h, y + fh), max(0, x):min(w, x + fw)]
        if crop.size:
            emotion, scores = predict_emotion(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))

        direction = head_direction(face)
        if direction != "center":
            alerts.append("LOOKING_AWAY")

    if detect_phone(image):
        alerts.append("PHONE_DETECTED")

    return jsonify({
        "success": True,
        "faceDetected": len(faces) > 0,
        "faces": len(faces),
        "emotion": emotion,
        "scores": scores,
        "direction": direction,
        "alerts": alerts,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)))