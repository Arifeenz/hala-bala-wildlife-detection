import streamlit as st
import cv2
import numpy as np
import base64
import tempfile
import threading
import time
from PIL import Image
from datetime import datetime 
from streamlit.runtime.scriptrunner import add_script_run_ctx 

# นำเข้าเครื่องมือ WebRTC จาก SDK
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import WebcamSource, VideoFileSource, StreamConfig, VideoMetadata

# ==========================================
# 0. การตั้งค่าระบบ และ Session State (ต้องอยู่บนสุด)
# ==========================================
if 'video_progress' not in st.session_state:
    st.session_state['video_progress'] = {"current": 0, "total": 0}
if 'bg_video_status' not in st.session_state:
    st.session_state['bg_video_status'] = "idle"

ANIMAL_NAMES_TH = {
    "tiger": "เสือโคร่งมลายู",
    "malayan tiger": "เสือโคร่งมลายู",
    "elephant": "ช้างป่า",
    "wild elephant": "ช้างป่า",
    "gaur": "กระทิง",
    "tapir": "สมเสร็จ",
    "malayan tapir": "สมเสร็จ",
    "tapirus": "สมเสร็จ"
}

def get_thai_name(eng_name):
    return ANIMAL_NAMES_TH.get(str(eng_name).lower(), eng_name)

def log_terminal(message):
    time_str = datetime.now().strftime("%H:%M:%S")
    print(f"[{time_str}] 🖥️ ระบบ: {message}")

# ==========================================
# 1. เชื่อมต่อ Local Server
# ==========================================
st.set_page_config(page_title="Hala-Bala Wildlife Detection", page_icon="🌳", layout="wide")

API_URL = "http://localhost:9001"
API_KEY = "grd5pGUbm7JvRRnpAIMs"
WORKSPACE = "dossiers-workspace"
WORKFLOW = "detect-count-and-visualize-2" 

@st.cache_resource
def get_client():
    log_terminal("กำลังพยายามเชื่อมต่อกับ Local Server (พอร์ต 9001)...")
    return InferenceHTTPClient.init(api_url=API_URL, api_key=API_KEY)

try:
    client = get_client()
    server_status = "🟢 เชื่อมต่อ Local Server สำเร็จ (พร้อมรันออฟไลน์)"
except Exception as e:
    server_status = "🔴 ไม่สามารถเชื่อมต่อ Local Server ได้ (ตรวจสอบ localhost:9001)"

# ==========================================
# UI หลัก
# ==========================================
st.sidebar.markdown("# 🐾 ระบบเฝ้าระวัง ฮาลา-บาลา")
st.sidebar.markdown("**เขตรักษาพันธุ์สัตว์ป่าฮาลา-บาลา**")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("เลือกโหมดปฏิบัติการ:", [
    "📷 ตรวจสอบภาพนิ่ง (หลายภาพ)", 
    "🎥 วิเคราะห์วิดีโอ (ทำงานเบื้องหลัง)", 
    "🔴 เฝ้าระวังกล้องสด (WebRTC)",
    "🖥️ ศูนย์ควบคุม (CCTV Dashboard AI)" 
])
st.sidebar.markdown("---")
if "🟢" in server_status:
    st.sidebar.success(server_status)
else:
    st.sidebar.error(server_status)

# ----------------- โหมด 1: รูปภาพนิ่ง -----------------
if app_mode == "📷 ตรวจสอบภาพนิ่ง (หลายภาพ)":
    st.title("📷 ระบบตรวจสอบภาพนิ่ง (Camera Trap)")
    uploaded_files = st.file_uploader("📂 อัปโหลดรูปภาพ... (สูงสุด 5 ภาพ)", type=["jpg", "jpeg", "png", "jfif"], accept_multiple_files=True)

    if uploaded_files:
        files_to_process = uploaded_files[:5]
        if st.button("🔍 เริ่มสแกนภาพทั้งหมด", type="primary"):
            grand_summary = {} 
            
            # เริ่มต้นการสแกนทีละภาพ
            for idx, uploaded_file in enumerate(files_to_process):
                st.markdown(f"### 🖼️ ภาพที่ {idx+1}: `{uploaded_file.name}`")
                image_pil = Image.open(uploaded_file).convert('RGB')
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                    image_pil.save(tmp.name)
                    with st.spinner(f"AI กำลังประมวลผลภาพที่ {idx+1}..."):
                        try:
                            result = client.run_workflow(
                                workspace_name=WORKSPACE, 
                                workflow_id=WORKFLOW, 
                                images={"image": tmp.name}, 
                                use_cache=True
                            )
                            output_data = result[0] if isinstance(result, list) else result
                            
                            if 'output_image' in output_data:
                                animal_count = output_data.get('count_objects', 0)
                                img_b64 = output_data['output_image'].get('value', '') if isinstance(output_data['output_image'], dict) else output_data['output_image']
                                res_img = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), dtype=np.uint8), cv2.IMREAD_COLOR)
                                
                                col1, col2 = st.columns(2)
                                with col1: st.image(image_pil, caption="ภาพต้นฉบับ", width='stretch')
                                with col2: st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), caption="ผลการสแกนโดย AI", width='stretch')
                                
                                if animal_count > 0:
                                    st.error(f"🚨 **พบสัตว์ป่า {animal_count} ตัว** ในภาพนี้")
                                    preds_list = output_data.get('predictions', {}).get('predictions', []) if isinstance(output_data.get('predictions'), dict) else output_data.get('predictions', [])
                                    
                                    for p in preds_list:
                                        thai_class = get_thai_name(p.get('class', 'Unknown'))
                                        st.write(f"- 🐾 **{thai_class}** ({p.get('confidence', 0)*100:.1f}%)")
                                        # สะสมจำนวนสัตว์ลงใน grand_summary
                                        grand_summary[thai_class] = grand_summary.get(thai_class, 0) + 1
                                else: 
                                    st.success("✅ ไม่พบสัตว์เป้าหมายในภาพนี้")
                        except Exception as e: 
                            st.error(f"❌ เกิดข้อผิดพลาดในภาพนี้: {e}")
                st.markdown("---") # ขีดเส้นคั่นระหว่างภาพ

            # === ส่วนที่เพิ่มเข้ามา: สรุปผลรวมท้ายหน้าจอ (อยู่นอก Loop For) ===
            st.markdown("## 🏆 สรุปผลรวมการตรวจจับสัตว์ป่า")
            if grand_summary:
                st.info("📊 **สถิติรวมจากทุกภาพที่อัปโหลด:**")
                # สร้างคอลัมน์เพื่อความสวยงาม
                cols = st.columns(len(grand_summary) if len(grand_summary) <= 4 else 4)
                for i, (animal, count) in enumerate(grand_summary.items()):
                    with cols[i % 4]:
                        st.metric(label=f"🐾 {animal}", value=f"{count} ตัว")
            else:
                st.success("✅ สรุปผล: ไม่พบการเคลื่อนไหวของสัตว์ป่าเป้าหมายจากภาพทั้งหมดที่อัปโหลด")

# ----------------- โหมด 2: วิดีโอ (ตัด get_script_run_context ออกเพื่อความเสถียร) -----------------
elif app_mode == "🎥 วิเคราะห์วิดีโอ (ทำงานเบื้องหลัง)":
    st.title("🎥 ระบบประมวลผลวิดีโอ")
    st.info("💡 ขณะ AI ทำงานหน้าเว็บจะแสดง Spinner หมุนๆ โปรดรอจนกว่าจะเสร็จ (ห้ามสลับเมนู)")

    uploaded_video = st.file_uploader("📂 อัปโหลดไฟล์วิดีโอ...", type=['mp4', 'mov', 'avi'])
    
    if uploaded_video is not None:
        if st.button("▶️ เริ่มสแกนวิดีโอ"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            
            # ใช้ st.empty() แสดงสถานะเบื้องต้น
            status_placeholder = st.empty()
            status_placeholder.info("⏳ กำลังเตรียมการวิเคราะห์...")
            
            source = VideoFileSource(tfile.name, realtime_processing=False)
            config = StreamConfig(stream_output=[], data_output=["output_image", "count_objects"])
            session = client.webrtc.stream(source=source, workflow=WORKFLOW, workspace=WORKSPACE, image_input="image", config=config)
            
            frames = []
            # ใช้ List หรือ Dict เพื่อเก็บเลขเฟรมโดยไม่ต้องใช้ nonlocal
            stats = {"count": 0} 

            @session.on_data()
            def on_data(data: dict, metadata: VideoMetadata):
                # บวกเลขเฟรมในหน่วยความจำ
                stats["count"] += 1
                
                # พิมพ์ลง Terminal (จอดำ) เพื่อดูความคืบหน้าแทนหน้าเว็บ
                if stats["count"] % 10 == 0:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] วิเคราะห์ไปแล้ว: {stats['count']} เฟรม")
                
                if "output_image" in data:
                    img_b64 = data["output_image"].get('value', '') if isinstance(data["output_image"], dict) else data["output_image"]
                    try:
                        img_bytes = base64.b64decode(img_b64)
                        img_arr = np.frombuffer(img_bytes, np.uint8)
                        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                        # เก็บ timestamp และ ID เพื่อนำไปต่อวิดีโอ
                        frames.append((metadata.pts, metadata.frame_id, img))
                    except:
                        pass

            # เริ่มประมวลผล - ขั้นตอนนี้หน้าเว็บจะหมุนๆ (Spinner)
            with st.spinner("AI กำลังวิเคราะห์วิดีโอสัตว์ป่า (โปรดดูความคืบหน้าใน Terminal)..."):
                session.run()

            # เมื่อ session.run() จบ (AI วิเคราะห์ครบทุกเฟรม)
            if frames:
                status_placeholder.warning("🎬 วิเคราะห์ครบแล้ว กำลังประกอบร่างวิดีโอผลลัพธ์...")
                # เรียงเฟรมให้ถูกต้อง
                frames.sort(key=lambda x: x[1]) 
                h, w = frames[0][2].shape[:2]
                
                out_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                # ใช้ FPS 30 เป็นมาตรฐาน
                out = cv2.VideoWriter(out_file.name, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
                
                for _, _, frame in frames:
                    out.write(frame)
                out.release()
                
                status_placeholder.success(f"✅ ประมวลผลเสร็จสมบูรณ์! รวมทั้งสิ้น {len(frames)} เฟรม")
                
                # แสดงปุ่มดาวน์โหลด
                with open(out_file.name, 'rb') as f:
                    st.download_button(
                        label="📥 ดาวน์โหลดวิดีโอที่สแกนแล้ว",
                        data=f.read(),
                        file_name=f"detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                        mime="video/mp4"
                    )
            else:
                status_placeholder.error("❌ ไม่พบข้อมูลจาก AI Server (โปรดตรวจสอบ localhost:9001)")

# ----------------- โหมด 3: กล้องสด (FIXED: แก้กระตุก) -----------------
elif app_mode == "🔴 เฝ้าระวังกล้องสด (WebRTC)":
    st.title("🔴 ระบบเฝ้าระวังแบบสด (WebRTC Zero Latency)")
    if st.button("🟢 เปิดกล้องเฝ้าระวัง"):
        source = WebcamSource(resolution=(1280, 720))
        config = StreamConfig(stream_output=["output_image"], data_output=["count_objects", "predictions"])
        session = client.webrtc.stream(source=source, workflow=WORKFLOW, workspace=WORKSPACE, image_input="image", config=config)
        @session.on_frame
        def show_frame(frame, metadata):
            cv2.imshow("Hala-Bala Live CCTV", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): session.close()
        session.run()
        cv2.destroyAllWindows()

# ----------------- โหมด 4: ศูนย์ควบคุม (FIXED: แก้กระตุก & Warning) -----------------
elif app_mode == "🖥️ ศูนย์ควบคุม (CCTV Dashboard AI)":
    st.title("🖥️ ศูนย์ปฏิบัติการเฝ้าระวัง MVP")
    run_dashboard = st.toggle("▶️ เปิดระบบหน้าจอมอนิเตอร์", value=False)
    tv_screen = st.empty()
    alert_box = st.empty()

    if run_dashboard:
        cap1 = cv2.VideoCapture(0)
        # FIXED: ลด Buffer เพื่อแก้ปัญหา Webcam กระตุก
        if cap1: cap1.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        def get_cap(f):
            c = cv2.VideoCapture(f)
            return c if c.isOpened() else None
        cap2, cap3, cap4 = get_cap("cam2.mp4"), get_cap("cam3.mp4"), get_cap("cam4.mp4")

        def get_blank(t):
            b = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(b, t, (150, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            return b

        # FIXED: ประกาศตัวแปรเพื่อแก้ Warning Pylance
        frame1 = frame2 = frame3 = frame4 = get_blank("INITIALIZING...")
        frame_counter = 0
        last_predictions = []

        while run_dashboard:
            if cap1 and cap1.isOpened():
                ret1, f1 = cap1.read()
                frame1 = cv2.resize(f1, (640, 360)) if ret1 else get_blank("CAM 1 ERROR")
            
            for cap, ref, name in [(cap2, 'frame2', "CAM-02"), (cap3, 'frame3', "CAM-03"), (cap4, 'frame4', "CAM-04")]:
                f_tmp = get_blank(f"{name} OFFLINE")
                if cap:
                    ret, f = cap.read()
                    if not ret: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ret, f = cap.read()
                    if ret: f_tmp = cv2.resize(f, (640, 360))
                if ref == 'frame2': frame2 = f_tmp
                elif ref == 'frame3': frame3 = f_tmp
                elif ref == 'frame4': frame4 = f_tmp

            grid = np.vstack((np.hstack((frame1, frame2)), np.hstack((frame3, frame4))))
            
            frame_counter += 1
            if frame_counter % 12 == 0:
                try:
                    res = client.run_workflow(workspace_name=WORKSPACE, workflow_id=WORKFLOW, images={"image": grid})
                    out_data = res[0] if isinstance(res, list) else res
                    last_predictions = out_data.get('predictions', {}).get('predictions', []) if isinstance(out_data.get('predictions'), dict) else out_data.get('predictions', [])
                except: pass

            detected = set()
            for p in last_predictions:
                x, y, w, h = p.get('x', 0), p.get('y', 0), p.get('width', 0), p.get('height', 0)
                cls = p.get('class', 'Unknown')
                detected.add(get_thai_name(cls))
                cv2.rectangle(grid, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 0, 255), 3)

            if detected:
                alert_box.error(f"🚨 ตรวจพบ: {' & '.join(detected)}")
            else:
                alert_box.success("✅ ปกติ")
            tv_screen.image(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), width="stretch")
            time.sleep(0.01)

        if cap1: cap1.release()
        for c in [cap2, cap3, cap4]:
            if c: c.release()