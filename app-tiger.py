import streamlit as st
import cv2
import numpy as np
import base64
import tempfile
from PIL import Image

# นำเข้าเครื่องมือ WebRTC จาก SDK
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import WebcamSource, VideoFileSource, StreamConfig, VideoMetadata

# ==========================================
# 1. ตั้งค่าระบบและเชื่อมต่อ Local Server
# ==========================================
st.set_page_config(page_title="Hala-Bala Wildlife Detection", page_icon="🌳", layout="wide")

API_URL = "http://localhost:9001"
API_KEY = "grd5pGUbm7JvRRnpAIMs"
WORKSPACE = "dossiers-workspace"
WORKFLOW = "detect-count-and-visualize" 

@st.cache_resource
def get_client():
    return InferenceHTTPClient.init(api_url=API_URL, api_key=API_KEY)

try:
    client = get_client()
    server_status = "🟢 เชื่อมต่อ Local Server สำเร็จ (พร้อมรันออฟไลน์)"
except Exception as e:
    server_status = "🔴 ไม่สามารถเชื่อมต่อ Local Server ได้ (ตรวจสอบ localhost:9001)"

# ==========================================
# ส่วนหน้าจอเว็บ (UI)
# ==========================================
# เอาลิงก์รูป Wikipedia ที่พังออก แล้วใช้อีโมจิแทนครับ จะได้ไม่ติด Error ใน Console
st.sidebar.markdown("# 🐾 ระบบเฝ้าระวัง ฮาลา-บาลา")
st.sidebar.markdown("**เขตรักษาพันธุ์สัตว์ป่าฮาลา-บาลา**")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("เลือกโหมดปฏิบัติการ:", ["📷 ตรวจสอบภาพนิ่ง (HTTP API)", "🎥 วิเคราะห์วิดีโอ (WebRTC)", "🔴 เฝ้าระวังกล้องสด (WebRTC Zero Lag)"])
st.sidebar.markdown("---")
if "🟢" in server_status:
    st.sidebar.success(server_status)
else:
    st.sidebar.error(server_status)

# ----------------- โหมด 1: รูปภาพนิ่ง -----------------
if app_mode == "📷 ตรวจสอบภาพนิ่ง (HTTP API)":
    st.title("📷 ระบบตรวจสอบภาพนิ่ง (Camera Trap)")
    uploaded_file = st.file_uploader("📂 อัปโหลดรูปภาพ...", type=["jpg", "jpeg", "png", "jfif"])

    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert('RGB')
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image_pil.save(tmp.name)
            
            if st.button("🔍 เริ่มสแกนภาพ"):
                with st.spinner("กำลังประมวลผลผ่าน Local Server..."):
                    try:
                        result = client.run_workflow(
                            workspace_name=WORKSPACE,
                            workflow_id=WORKFLOW,
                            images={"image": tmp.name},
                            use_cache=True
                        )
                        
                        output_data = {}
                        if isinstance(result, list) and len(result) > 0:
                            output_data = result[0]
                        elif isinstance(result, dict):
                            output_data = result
                        else:
                            st.error(f"⚠️ เซิร์ฟเวอร์ตอบกลับรูปแบบที่ไม่รู้จัก: {result}")
                            
                        # 🎯 ปรับเกราะป้องกันให้ยืดหยุ่นขึ้น (จับข้อมูลภาพแบบไม่ต้องเช็ก type ให้วุ่นวาย)
                        if 'output_image' in output_data:
                            tiger_count = output_data.get('count_objects', 0)
                            
                            # ดึง Base64 ออกมา ไม่ว่ามันจะซ้อนอยู่ใน dict หรือมาเป็นข้อความตรงๆ
                            if isinstance(output_data['output_image'], dict):
                                img_b64 = output_data['output_image'].get('value', '')
                            else:
                                img_b64 = output_data['output_image']
                                
                            try:
                                img_bytes = base64.b64decode(img_b64)
                                img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                                res_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                                res_rgb = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)
                                
                                col1, col2 = st.columns(2)
                                with col1: st.image(image_pil, caption="ภาพต้นฉบับ", use_container_width=True)
                                with col2: st.image(res_rgb, caption="ผลการสแกนโดย AI", use_container_width=True)
                                
                                st.markdown("### 📊 สรุปผลการวิเคราะห์")
                                if tiger_count > 0:
                                    st.error(f"🚨 **รายงานผล:** ตรวจพบเสือโคร่งจำนวน **{tiger_count} ตัว** ในภาพนี้")
                                else:
                                    st.success("✅ **รายงานผล:** ไม่พบสัตว์เป้าหมายในภาพนี้")
                            except Exception as decode_err:
                                st.error(f"สกัดภาพล้มเหลว: {decode_err}")
                                st.json(output_data) # โชว์ข้อมูลดิบให้ดูว่ามันส่งอะไรมา
                                
                        else:
                            # 🎯 ถ้าไม่มีรูปภาพส่งมา ให้โชว์ข้อมูลทั้งหมดเลย จะได้รู้ว่าเกิดอะไรขึ้น!
                            st.warning("⚠️ AI ประมวลผลเสร็จแล้ว แต่ไม่ได้ส่งรูปภาพมาให้ นี่คือข้อมูลดิบครับ:")
                            st.json(output_data)
                            
                    except Exception as e:
                        st.error(f"❌ เกิดข้อผิดพลาดในการประมวลผล: {e}")

# ----------------- โหมด 2: วิดีโอ (สตรีมผ่าน WebRTC) -----------------
elif app_mode == "🎥 วิเคราะห์วิดีโอ (WebRTC)":
    st.title("🎥 ระบบประมวลผลวิดีโอความเร็วสูง")
    uploaded_video = st.file_uploader("📂 อัปโหลดไฟล์วิดีโอ...", type=['mp4', 'mov', 'avi'])

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') 
        tfile.write(uploaded_video.read())
        
        if st.button("▶️ เริ่มประมวลผลและสร้างคลิป"):
            st.info("กำลังประมวลผลวิดีโอเบื้องหลัง โปรดรอสักครู่...")
            
            source = VideoFileSource(tfile.name, realtime_processing=False)
            config = StreamConfig(
                stream_output=[], 
                data_output=["output_image", "count_objects"]
            )
            
            session = client.webrtc.stream(
                source=source,
                workflow=WORKFLOW,
                workspace=WORKSPACE,
                image_input="image",
                config=config
            )
            
            frames = []
            
            @session.on_data()
            def on_data(data: dict, metadata: VideoMetadata):
                if "output_image" in data:
                    timestamp_ms = metadata.pts * metadata.time_base * 1000
                    
                    if isinstance(data["output_image"], dict):
                        img_b64 = data["output_image"].get('value', '')
                    else:
                        img_b64 = data["output_image"]
                        
                    img_bytes = base64.b64decode(img_b64)
                    img_arr = np.frombuffer(img_bytes, np.uint8)
                    img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                    frames.append((timestamp_ms, metadata.frame_id, img))
            
            session.run()
            
            if len(frames) > 0:
                frames.sort(key=lambda x: x[1])
                fps = (len(frames) - 1) / ((frames[-1][0] - frames[0][0]) / 1000) if len(frames) > 1 else 30.0
                h, w = frames[0][2].shape[:2]
                
                out_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                out = cv2.VideoWriter(out_file.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                for _, _, frame in frames:
                    out.write(frame)
                out.release()
                
                st.success(f"✅ ประมวลผลเสร็จสมบูรณ์! (ทั้งหมด {len(frames)} เฟรม ที่ {fps:.1f} FPS)")
                with open(out_file.name, 'rb') as f:
                    st.download_button("📥 ดาวน์โหลดวิดีโอผลลัพธ์ (.mp4)", data=f.read(), file_name="hala_bala_video_ai.mp4", mime="video/mp4")
            else:
                st.error("ไม่สามารถดึงภาพวิดีโอได้")

# ----------------- โหมด 3: กล้องสด (WebRTC Zero Lag) -----------------
elif app_mode == "🔴 เฝ้าระวังกล้องสด (WebRTC Zero Lag)":
    st.title("🔴 ระบบเฝ้าระวังแบบสด (WebRTC Zero Latency)")
    st.warning("💡 **วิธีปิดกล้อง:** ให้คลิกที่หน้าต่างวิดีโอ (Hala-Bala Live CCTV) แล้วกดปุ่ม **'q'** บนคีย์บอร์ด")
    
    if st.button("🟢 เปิดกล้องเฝ้าระวัง"):
        
        source = WebcamSource(resolution=(1280, 720))
        config = StreamConfig(
            stream_output=["output_image"],
            data_output=["count_objects"],
            processing_timeout=3600 
        )
        
        session = client.webrtc.stream(
            source=source,
            workflow=WORKFLOW,
            workspace=WORKSPACE,
            image_input="image",
            config=config
        )
        
        @session.on_frame
        def show_frame(frame, metadata):
            cv2.imshow("Hala-Bala Live CCTV (Zero Lag WebRTC)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                session.close()

        @session.on_data()
        def on_data(data: dict, metadata: VideoMetadata):
            tiger_count = data.get("count_objects", 0)
            if tiger_count > 0:
                print(f"🚨 ALERT: ตรวจพบเสือโคร่ง {tiger_count} ตัวหน้ากล้อง!")

        st.info("กล้องทำงานอยู่ในหน้าต่างแยก (Windows)...")
        session.run()
        
        cv2.destroyAllWindows()
        st.success("✅ ปิดระบบเฝ้าระวังเรียบร้อยแล้ว")