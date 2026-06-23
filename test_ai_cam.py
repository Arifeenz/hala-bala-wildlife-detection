import cv2
import time

# 1. นำเข้าไลบรารี inference ของ Roboflow (ตัวที่รันในเครื่อง)
from inference import get_model

print("🧠 กำลังโหลดสมอง AI ลงหน่วยความจำเครื่อง (อาจใช้เวลา 10-20 วินาทีในครั้งแรก)...")
# โหลดโมเดลตรงเข้า RAM เครื่องเลย (ไม่ต้องใช้ localhost:9001 แล้ว!)
local_model = get_model(model_id="find-tigers/2", api_key="grd5pGUbm7JvRRnpAIMs")

print("📸 กำลังเปิดกล้อง Webcam... (กด 'q' เพื่อปิด)")
cap = cv2.VideoCapture(0)

# ตัวแปรสำหรับคำนวณ FPS เพื่อให้เห็นความเร็วชัดๆ
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🎯 2. สั่ง AI ให้คิดจากภาพตรงๆ (ไม่ผ่าน HTTP API ไม่มีคอขวด Base64!)
    results = local_model.infer(frame)
    
    tiger_count = 0
    
    # 3. แกะข้อมูลพิกัดมาวาดกรอบ
    # results อาจจะมาเป็น list หรือ object เดี่ยวๆ ขึ้นอยู่กับเวอร์ชัน
    predictions = results[0].predictions if isinstance(results, list) else results.predictions
    
    for pred in predictions:
        tiger_count += 1
        # ข้อมูลจาก inference package มักจะมาเป็น attribute
        try:
            x, y, w, h = int(pred.x), int(pred.y), int(pred.width), int(pred.height)
            conf = pred.confidence
            cls_name = pred.class_name
        except AttributeError:
            # สำรองไว้เผื่อมันมาเป็น Dictionary
            x, y, w, h = int(pred['x']), int(pred['y']), int(pred['width']), int(pred['height'])
            conf = pred['confidence']
            cls_name = pred['class']
            
        top_left = (int(x - w/2), int(y - h/2))
        bottom_right = (int(x + w/2), int(y + h/2))
        
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
        cv2.putText(frame, f"{cls_name} {conf:.2f}", (top_left[0], top_left[1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # วาดแจ้งเตือนสีแดงถ้าเจอเสือ
    if tiger_count > 0:
        cv2.putText(frame, f"!!! ALERT: {tiger_count} TIGERS DETECTED !!!", 
                    (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

    # คำนวณความเร็ว (FPS)
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # 4. โชว์ภาพ
    cv2.imshow("Hala-Bala AI CCTV (Zero API Lag)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ ปิดกล้องเรียบร้อย")