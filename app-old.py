import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile

# ==========================================
# 1. ตั้งค่าหน้าจอและโหลดสมอง AI
# ==========================================
st.set_page_config(page_title="Yala Wildlife Detection", page_icon="🐯", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("best.pt") # โหลดไฟล์ AI ของคุณ

model = load_model()

# ==========================================
# 2. เมนู Sidebar ด้านข้างสำหรับเลือกโหมด
# ==========================================
st.sidebar.title("🐯 ระบบปฏิบัติการ")
st.sidebar.markdown("เลือกโหมดการตรวจสอบที่ต้องการ:")
app_mode = st.sidebar.radio("โหมดการทำงาน", ["📷 ตรวจจับจากรูปภาพ", "🎥 ตรวจจับจากวิดีโอ", "🔴 กล้อง Webcam (Live)"])

st.sidebar.markdown("---")
st.sidebar.info("💡 **คำแนะนำ:** ระบบนี้ใช้ AI ตรวจจับท่าทางเสือโคร่ง (Pose Estimation) เพื่อสนับสนุนการทำงานของเจ้าหน้าที่")

# ตั้งค่าความมั่นใจ (Confidence) ปรับได้จาก Sidebar
conf_threshold = st.sidebar.slider("ความแม่นยำ AI (Confidence)", 0.1, 1.0, 0.4)

# ==========================================
# 3. ส่วนการทำงานหลัก (แยกตามโหมด)
# ==========================================

# ------------------------------------------
# โหมดที่ 1: ตรวจจับจากรูปภาพ
# ------------------------------------------
if app_mode == "📷 ตรวจจับจากรูปภาพ":
    st.title("📷 ระบบตรวจสอบภาพถ่าย (Camera Trap)")
    uploaded_file = st.file_uploader("📂 อัปโหลดรูปภาพที่ต้องการตรวจสอบ...", type=["jpg", "jpeg", "png", "jfif"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        if st.button("🔍 เริ่มการวิเคราะห์ภาพ"):
            with st.spinner('กำลังใช้ AI ตรวจสอบภาพ...'):
                results = model.predict(img_array, conf=conf_threshold)
                res_plotted = results[0].plot()
                res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                
                tiger_count = len(results[0].boxes)
                
                # แสดงภาพ
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="ภาพต้นฉบับ", use_container_width=True)
                with col2:
                    st.image(res_rgb, caption="ผลการตรวจจับ AI", use_container_width=True)
                    
                # Dashboard สรุปผลรูปภาพ
                st.markdown("### 📊 Dashboard สรุปผลภาพถ่าย")
                col_a, col_b = st.columns(2)
                col_a.metric("จำนวนเสือที่พบ (ตัว)", tiger_count)
                
                if tiger_count > 0:
                    confidences = [float(conf) for conf in results[0].boxes.conf]
                    avg_conf = sum(confidences) / len(confidences)
                    col_b.metric("ความมั่นใจเฉลี่ยของ AI", f"{avg_conf:.2%}")
                    st.error("⚠️ **แจ้งเตือนความปลอดภัย:** ตรวจพบการเคลื่อนไหวของสัตว์นักล่าในพื้นที่!")
                else:
                    col_b.metric("ความมั่นใจเฉลี่ยของ AI", "0%")
                    st.success("✅ พื้นที่ปลอดภัย: ไม่พบสัตว์เป้าหมายในภาพนี้")

# ------------------------------------------
# โหมดที่ 2: ตรวจจับจากวิดีโอ
# ------------------------------------------
elif app_mode == "🎥 ตรวจจับจากวิดีโอ":
    st.title("🎥 ระบบประมวลผลวิดีโอ (Video Analysis)")
    uploaded_video = st.file_uploader("📂 อัปโหลดไฟล์วิดีโอ...", type=['mp4', 'mov', 'avi'])

    if uploaded_video is not None:
        # สร้างไฟล์ชั่วคราวเพื่อให้ OpenCV อ่านวิดีโอได้
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_video.read())
        
        if st.button("▶️ เริ่มเล่นและวิเคราะห์วิดีโอ"):
            cap = cv2.VideoCapture(tfile.name)
            
            st.markdown("### 🖥️ หน้าจอแสดงผลแบบ Real-time")
            frame_window = st.image([]) # พื้นที่สำหรับเล่นวิดีโอ
            
            # Dashboard แบบอัปเดตสดๆ
            st.markdown("### 📊 Dashboard วิดีโอ (Real-time)")
            dash_col1, dash_col2 = st.columns(2)
            metric_tigers = dash_col1.empty()
            metric_status = dash_col2.empty()
            
            max_tigers_seen = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # ส่งเฟรมให้ AI คิด
                results = model.predict(frame, conf=conf_threshold, verbose=False)
                res_plotted = results[0].plot()
                res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                
                # อัปเดตภาพวิดีโอบนเว็บ
                frame_window.image(res_rgb, channels="RGB")
                
                # อัปเดต Dashboard
                current_tigers = len(results[0].boxes)
                if current_tigers > max_tigers_seen:
                    max_tigers_seen = current_tigers
                
                metric_tigers.metric("จำนวนเสือในเฟรมปัจจุบัน", current_tigers, f"สูงสุดที่พบ: {max_tigers_seen} ตัว")
                
                if current_tigers > 0:
                    metric_status.error("🚨 ตรวจพบเสือโคร่งในเฟรมนี้!")
                else:
                    metric_status.success("🟢 กำลังสอดส่อง... ยังไม่พบเป้าหมาย")
                    
            cap.release()
            st.warning("⏹️ สิ้นสุดการเล่นวิดีโอ")

# ------------------------------------------
# โหมดที่ 3: กล้อง Webcam (Live)
# ------------------------------------------
elif app_mode == "🔴 กล้อง Webcam (Live)":
    st.title("🔴 ระบบเฝ้าระวังผ่านกล้องสด (Live Surveillance)")
    st.write("ระบบนี้จะดึงภาพจากกล้องที่ต่อกับคอมพิวเตอร์ของคุณโดยตรง เพื่อใช้เป็นกล้องวงจรปิดจำลอง")
    
    run_webcam = st.checkbox("🟢 เปิดใช้งานกล้อง Webcam")
    
    if run_webcam:
        cap = cv2.VideoCapture(0) # 0 คือกล้องตัวแรกของเครื่อง
        
        st.markdown("### 🖥️ ฟีดภาพสดจากกล้อง")
        frame_window = st.image([])
        
        # Dashboard สดสำหรับ Webcam
        st.markdown("### 📊 Dashboard เฝ้าระวัง")
        alert_placeholder = st.empty()
        
        while run_webcam:
            ret, frame = cap.read()
            if not ret:
                st.error("❌ ไม่สามารถดึงภาพจากกล้องได้ โปรดตรวจสอบการเชื่อมต่อ")
                break
                
            # ส่งเฟรมสดให้ AI ตรวจ
            results = model.predict(frame, conf=conf_threshold, verbose=False)
            res_plotted = results[0].plot()
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
            
            # อัปเดตภาพขึ้นเว็บ
            frame_window.image(res_rgb, channels="RGB")
            
            # อัปเดตแจ้งเตือน
            tiger_count = len(results[0].boxes)
            if tiger_count > 0:
                alert_placeholder.error(f"🚨 **URGENT ALERT:** ตรวจพบเสือโคร่งหน้ากล้องจำนวน {tiger_count} ตัว! เวลาปัจจุบัน.")
            else:
                alert_placeholder.success("✅ สถานการณ์ปกติ: ไม่พบการเคลื่อนไหวของสัตว์เป้าหมาย")
    else:
        st.info("คลิกที่กล่อง 'เปิดใช้งานกล้อง Webcam' เพื่อเริ่มระบบเฝ้าระวัง")