# app.py
import base64
import cv2
import numpy as np
from flask import Flask, render_template, send_from_directory
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

app = Flask(__name__, static_folder='static', static_url_path='/static')
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Muat model pretrained (yolov8n kecil, cepat)
model = YOLO('yolov8n.pt')  # akan men-download jika belum ada

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@socketio.on('frame')
def handle_frame(data):
    """
    data: { image: "data:image/jpeg;base64,...." }
    """
    try:
        b64 = data.get('image', '').split(',')[1]
        img_bytes = base64.b64decode(b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)  # BGR numpy array

        # lakukan inferensi (atur conf dan imgsz sesuai kebutuhan)
        # model.predict mengembalikan list/Results; ambil pertama
        results = model.predict(source=img, conf=0.35, imgsz=640, verbose=False)
        r = results[0]

        boxes_out = []
        # r.boxes mungkin berisi tensors (torch) — konversi ke numpy aman
        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.numpy() if hasattr(boxes.xyxy, "numpy") else np.array(boxes.xyxy)
            cls  = boxes.cls.numpy()  if hasattr(boxes.cls,  "numpy") else np.array(boxes.cls)
            conf = boxes.conf.numpy() if hasattr(boxes.conf, "numpy") else np.array(boxes.conf)
            for (x1,y1,x2,y2), c, cf in zip(xyxy, cls, conf):
                boxes_out.append({
                    'x1': float(x1), 'y1': float(y1),
                    'x2': float(x2), 'y2': float(y2),
                    'class_id': int(c),
                    'conf': float(cf),
                    'label': model.names.get(int(c), str(int(c)))
                })

        h, w = img.shape[:2]
        emit('detections', {'boxes': boxes_out, 'width': w, 'height': h})
    except Exception as e:
        # jangan crash server — kirim error untuk debugging
        emit('error', {'error': str(e)})
        print("Error processing frame:", e)

if __name__ == '__main__':
    # Jalankan server dengan eventlet (atau gevent)
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
