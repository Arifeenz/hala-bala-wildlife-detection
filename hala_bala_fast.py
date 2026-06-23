import cv2
import base64
import requests
import threading
import time

print("✅ เริ่มระบบปฏิบัติการฮาลา-บาลา (เชื่อมต่อ Local Server)...")

# ==========================================
# 1. ตั้งค่าการเชื่อมต่อ (โหมด Workflow)
# ==========================================
API_KEY = "grd5pGUbm7JvRRnpAIMs"
WORKSPACE = "dossiers-workspace"
WORKFLOW = "find-tigers-2"

# ตัวแปรกลางสำหรับให้ 2 สมองคุยกัน
latest_frame = None
latest_boxes = []
is_running = True

# ฟังก์ชันนักสืบงัดแงะข้อมูล
def extract_predictions(data):
    found = []
    if isinstance(data, dict):
        if all(k in data for k in ['x', 'y', 'width', 'height', 'class']):
            found.append(data)
        else:
            for v in data.values():
                found.extend(extract_predictions(v))
    elif isinstance(data, list):
        for item in data:
            found.extend(extract_predictions(item))
    return found

# ==========================================
# 2. สมองซีกขวา: คอยถาม AI เบื้องหลัง (ไม่กวนกล้อง)
# ==========================================
def ai_worker():
    global latest_frame, latest_boxes, is_running
    
    # URL สำหรับรัน Workflow บน Local Server
    url1 = f"http://localhost:9001/v1/workspaces/{WORKSPACE}/workflows/{WORKFLOW}"
    url2 = f"http://localhost:9001/infer/workflows/{WORKSPACE}/{WORKFLOW}"
    
    while is_running:
        if latest_frame is not None:
            frame_to_process = latest_frame.copy()
            latest_frame = None # เคลียร์คิวให้กล้องส่งภาพใหม่มาได้เลย
            
            small_frame = cv2.resize(frame_to_process, (640, 480))
            _, buffer = cv2.imencode('.jpg', small_frame)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            payload = {
                "api_key": API_KEY,
                "inputs": {"image": {"type": "base64", "value": img_base64}}
            }
            
            try:
                # ลองยิงเส้นทางที่ 1
                res = requests.post(url1, json=payload, timeout=5.0)
                if res.status_code != 200:
                    # ถ้าเส้นทางที่ 1 ไม่เจอ ให้ลองเส้นทางที่ 2
                    res = requests.post(url2, json=payload, timeout=5.0)
                
                if res.status_code == 200:
                    data = res.json()
                    preds = extract_predictions(data)
                    
                    # แปลงพิกัดกลับให้พอดีกับหน้าต่างกล้อง
                    h_orig, w_orig = frame_to_process.shape[:2]
                    sx = w_orig / 640
                    sy = h_orig / 480
                    
                    boxes = []
                    for p in preds:
                        boxes.append({
                            "x": p["x"] * sx,
                            "y": p["y"] * sy,
                            "w": p["width"] * sx,
                            "h": p["height"] * sy,
                            "conf": p.get("confidence", 0),
                            "class": p.get("class", "Tiger")
                        })
                    latest_boxes = boxes # อัปเดตพิกัดใหม่ให้สมองซีกซ้าย
                else:
                    print(f"กำลังดึงข้อมูลโมเดลครั้งแรก... (Status: {res.status_code})")
            except Exception as e:
                pass
        else:
            time.sleep(0.01)

threading.Thread(target=ai_worker, daemon=True).start()

# ==========================================
# 3. สมองซีกซ้าย: กล้องทำงานลื่นไหล 30 FPS
# ==========================================
print("📸 เปิดกล้อง CCTV... (คลิกหน้าต่างแล้วกด 'q' เพื่อออก)")
cap = cv2.VideoCapture(0)
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    # ส่งภาพล่าสุดเข้าคิว (ถ้า AI ว่าง มันจะรีบหยิบไปคิด)
    if latest_frame is None:
        latest_frame = frame.copy()

    # เอากรอบล่าสุดที่ AI คิดเสร็จแล้ว มาวาดโชว์
    tiger_count = len(latest_boxes)
    for b in latest_boxes:
        x, y, w, h = b['x'], b['y'], b['w'], b['h']
        top_left = (int(x - w/2), int(y - h/2))
        bottom_right = (int(x + w/2), int(y + h/2))
        
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
        cv2.putText(frame, f"{b['class']} {b['conf']:.2f}", (top_left[0], top_left[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if tiger_count > 0:
        cv2.putText(frame, f"!!! ALERT: {tiger_count} TIGERS DETECTED !!!", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # โชว์ภาพทันที!
    cv2.imshow("Hala-Bala Live CCTV (Zero Lag)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        is_running = False
        break

cap.release()
cv2.destroyAllWindows()
print("✅ ปิดระบบเรียบร้อย")