import streamlit as st
import cv2
import numpy as np
from PIL import Image
import base64
import tempfile
import requests

st.set_page_config(page_title="PAIMAI - Wildlife Detection", page_icon="🐯", layout="wide")

API_KEY = "grd5pGUbm7JvRRnpAIMs"
WORKSPACE = "dossiers-workspace"
WORKFLOW = "find-tigers-2"

# ==========================================
# 🌟 ฟังก์ชันนักสืบ: สแกนหาพิกัดเสือที่ซ่อนอยู่ (สำคัญมาก!)
# ==========================================
def extract_predictions(data):
    found_preds = []
    if isinstance(data, dict):
        # ถ้าเจอกล่องข้อมูลที่มีคีย์ครบ 5 ตัวนี้ แสดงว่าเป็นข้อมูลพิกัดเสือแน่นอน!
        if all(k in data for k in ['x', 'y', 'width', 'height', 'class']):
            found_preds.append(data)
        else:
            # ถ้าไม่ใช่ ให้ดำดิ่งลงไปค้นหาในชั้นต่อไป
            for key, value in data.items():
                found_preds.extend(extract_predictions(value))
    elif isinstance(data, list):
        # ถ้าเป็นรายการ ให้วนลูปค้นหาทีละกล่อง
        for item in data:
            found_preds.extend(extract_predictions(item))
            
    return found_preds

# ==========================================
# 2. ฟังก์ชันประมวลผลภาพ (URL ของแท้ 100%)
# ==========================================
def process_frame_with_ai(frame):
    # แปลงภาพเป็น Base64
    _, buffer = cv2.imencode('.jpg', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    tiger_count = 0
    raw_response = None
    
    # 🎯 นี่คือ URL ที่ถูกต้องเป๊ะๆ สำหรับ Roboflow Workflows
    url = f"https://detect.roboflow.com/infer/workflows/{WORKSPACE}/{WORKFLOW}"
    
    # 🎯 แพ็กข้อมูลและ API Key ส่งไปในกล่อง JSON
    payload = {
        "api_key": API_KEY,
        "inputs": {
            "image": {
                "type": "base64",
                "value": img_base64
            }
        }
    }
    
    try:
        # ยิงคำสั่งแบบ POST ไปที่เซิร์ฟเวอร์
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            raw_response = response.json()
            
            # 🎯 เรียกใช้ฟังก์ชันนักสืบ (extract_predictions) เพื่อค้นหาพิกัด x, y ทุกซอกทุกมุม
            preds = extract_predictions(raw_response)
            
            for pred in preds:
                tiger_count += 1
                x, y, w, h = int(pred['x']), int(pred['y']), int(pred['width']), int(pred['height'])
                top_left = (int(x - w/2), int(y - h/2))
                bottom_right = (int(x + w/2), int(y + h/2))
                
                # วาดกรอบสีเขียวและข้อความ
                cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
                label = f"{pred.get('class', 'Tiger')} {pred.get('confidence', 0):.2f}"
                cv2.putText(frame, label, (top_left[0], top_left[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # วาดจุด (ถ้ามี)
                if 'keypoints' in pred:
                    for kpt in pred['keypoints']:
                        cv2.circle(frame, (int(kpt['x']), int(kpt['y'])), 5, (0, 0, 255), -1)

        else:
            st.error(f"❌ API Error {response.status_code}: {response.text}")
            
    except Exception as e:
        st.error(f"❌ Connection Error: {e}")
        
    return frame, tiger_count, raw_response

# ==========================================
# ส่วนของการแสดงผลบนหน้าเว็บ (UI)
# ==========================================
st.sidebar.title("🐯 ระบบปฏิบัติการ PAIMAI")
app_mode = st.sidebar.radio("โหมดการทำงาน", ["📷 ตรวจจับจากรูปภาพ", "🎥 ตรวจจับจากวิดีโอ", "🔴 กล้อง Webcam (Live)"])
st.sidebar.markdown("---")
st.sidebar.info("💡 **สถานะ:** เชื่อมต่อกับ Roboflow ผ่าน HTTP Requests")

if app_mode == "📷 ตรวจจับจากรูปภาพ":
    st.title("📷 ระบบตรวจสอบภาพถ่าย (Camera Trap)")
    uploaded_file = st.file_uploader("📂 อัปโหลดรูปภาพที่ต้องการตรวจสอบ...", type=["jpg", "jpeg", "png", "jfif"])

    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert('RGB')
        frame_cv2 = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        
        if st.button("🔍 เริ่มการวิเคราะห์ภาพ"):
            with st.spinner('กำลังเชื่อมต่อ Cloud AI...'):
                processed_frame, tiger_count, raw_data = process_frame_with_ai(frame_cv2)
                res_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image_pil, caption="ภาพต้นฉบับ", use_container_width=True)
                with col2:
                    st.image(res_rgb, caption="ผลการตรวจจับ AI", use_container_width=True)
                    
                st.markdown("### 📊 Dashboard สรุปผลภาพถ่าย")
                if tiger_count > 0:
                    st.success(f"🚨 **แจ้งเตือน:** ตรวจพบเสือโคร่งจำนวน **{tiger_count} ตัว** ในภาพนี้!")
                else:
                    st.error("❌ ไม่พบเสือโคร่งในภาพนี้")
                    
                    # 💡 ถ้ารูปถ่ายไม่เจอเสือ โปรแกรมจะโชว์ข้อมูลดิบให้ดูว่า AI ส่งอะไรมา!
                    if raw_data is not None:
                        with st.expander("🛠️ โหมดนักพัฒนา: ตรวจสอบข้อมูลดิบจาก AI"):
                            st.json(raw_data)

elif app_mode == "🎥 ตรวจจับจากวิดีโอ":
    st.title("🎥 ระบบประมวลผลวิดีโอ")
    uploaded_video = st.file_uploader("📂 อัปโหลดไฟล์วิดีโอ...", type=['mp4', 'mov', 'avi'])

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_video.read())
        
        if st.button("▶️ เริ่มเล่นและวิเคราะห์วิดีโอ"):
            cap = cv2.VideoCapture(tfile.name)
            frame_window = st.image([]) 
            metric_tigers = st.empty()
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                frame_count += 1
                processed_frame, current_tigers, _ = process_frame_with_ai(frame)
                res_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_window.image(res_rgb, channels="RGB")
                
                if current_tigers > 0:
                    metric_tigers.error(f"🚨 พบเสือโคร่ง {current_tigers} ตัว ในเฟรมที่ {frame_count}")
                else:
                    metric_tigers.success(f"🟢 กำลังสอดส่อง... (เฟรมที่ {frame_count})")
                    
            cap.release()

elif app_mode == "🔴 กล้อง Webcam (Live)":
    st.title("🔴 ระบบเฝ้าระวังผ่านกล้องสด (Live Surveillance)")
    run_webcam = st.checkbox("🟢 เปิดใช้งานกล้อง Webcam")
    
    if run_webcam:
        cap = cv2.VideoCapture(0)
        frame_window = st.image([])
        alert_placeholder = st.empty()
        
        while run_webcam:
            ret, frame = cap.read()
            if not ret: break
                
            processed_frame, current_tigers, _ = process_frame_with_ai(frame)
            res_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            frame_window.image(res_rgb, channels="RGB")
            
            if current_tigers > 0:
                alert_placeholder.error(f"🚨 **URGENT ALERT:** ตรวจพบเสือหน้ากล้อง {current_tigers} ตัว!")
            else:
                alert_placeholder.success("✅ สถานการณ์ปกติ: ไม่พบการเคลื่อนไหว")