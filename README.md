# ระบบเฝ้าระวังสัตว์ป่า ฮาลา-บาลา
### Hala-Bala Wildlife AI Surveillance System

ระบบตรวจจับสัตว์ป่าด้วย AI สำหรับเขตรักษาพันธุ์สัตว์ป่าฮาลา-บาลา รองรับการวิเคราะห์ภาพนิ่ง วิดีโอ และกล้องสดแบบ Real-time ผ่านหน้าเว็บ Streamlit โดยเชื่อมต่อกับ **Roboflow Inference Server** ที่รันในเครื่องแบบออฟไลน์ได้

**สัตว์ที่ตรวจจับได้:** เสือโคร่งมลายู · ช้างป่า · กระทิง · สมเสร็จ

---

## โครงสร้างไฟล์

```
camera_trap_code/
│
├── app.py                  ← ⭐ ไฟล์หลัก (รันตัวนี้)
│
├── cam2.mp4                ← วิดีโอตัวอย่างสำหรับโหมด CCTV Dashboard
├── cam3.mp4
├── cam4.mp4
├── best.pt                 ← YOLO model weights (ใช้ใน app-old.py)
│
├── hala_bala_fast.py       ← Standalone script: กล้องสด Zero-Lag (Threading)
├── test_ai_cam.py          ← Standalone script: ทดสอบกล้อง + AI โดยตรง
├── test_cam.py             ← Standalone script: ทดสอบกล้องเปล่า (ไม่มี AI)
│
└── [ไฟล์เวอร์ชันเก่า - ไม่ได้ใช้งานแล้ว]
    ├── app-tiger.py        ← เวอร์ชันก่อนหน้า (3 โหมด, workflow ต่างกัน)
    ├── app-old.py          ← ใช้ YOLO โดยตรงผ่าน ultralytics
    └── app-old-api.py      ← ใช้ Roboflow Cloud API (ต้องการอินเทอร์เน็ต)
```

---

## สถาปัตยกรรมระบบ

```
┌─────────────────────────────────────────────────────┐
│                  หน้าเว็บ Streamlit                  │
│                     (app.py)                         │
└────────────────────┬────────────────────────────────┘
                     │ HTTP / WebRTC
                     ▼
┌─────────────────────────────────────────────────────┐
│         Roboflow Inference Server                    │
│              localhost:9001                          │
│                                                      │
│  Workspace : dossiers-workspace                      │
│  Workflow  : detect-count-and-visualize-2            │
└─────────────────────────────────────────────────────┘
```

ระบบรันโมเดล AI บนเครื่องตัวเองผ่าน **Roboflow Inference Server** จึงทำงานได้แบบออฟไลน์ ไม่ส่งภาพออกอินเทอร์เน็ต

---

## การติดตั้ง

### 1. ติดตั้ง Python dependencies

```bash
pip install streamlit opencv-python pillow numpy inference-sdk
```

### 2. ติดตั้งและเริ่ม Roboflow Inference Server

```bash
pip install inference-cli
inference server start
```

เซิร์ฟเวอร์จะรันที่ `http://localhost:9001`

### 3. รัน Streamlit App

```bash
streamlit run app.py
```

---

## โหมดการทำงาน (app.py)

### โหมด 1: ตรวจสอบภาพนิ่ง
อัปโหลดรูปภาพจากกล้องดักถ่าย (Camera Trap) สูงสุด 5 ภาพพร้อมกัน ระบบจะแสดงภาพต้นฉบับคู่กับภาพผลลัพธ์ที่ AI วาดกรอบสัตว์ไว้ พร้อมสรุปผลรวมทุกภาพท้ายหน้าจอ

### โหมด 2: วิเคราะห์วิดีโอ
อัปโหลดไฟล์วิดีโอ (MP4/MOV/AVI) ระบบจะส่งทุกเฟรมให้ AI วิเคราะห์ผ่าน WebRTC แล้วประกอบร่างเป็นวิดีโอผลลัพธ์ให้ดาวน์โหลดได้ ดูความคืบหน้าได้ในหน้าต่าง Terminal

### โหมด 3: เฝ้าระวังกล้องสด (WebRTC)
เปิดกล้อง Webcam วิเคราะห์แบบ Real-time ผ่าน WebRTC แสดงผลในหน้าต่างแยก (OpenCV) กด **`q`** เพื่อปิดกล้อง

### โหมด 4: ศูนย์ควบคุม CCTV Dashboard
จำลอง Command Center แสดงผล 4 กล้องพร้อมกันในตาราง 2×2:
- **CAM-01**: Webcam สด (กล้อง 0)
- **CAM-02/03/04**: ไฟล์วิดีโอ `cam2.mp4`, `cam3.mp4`, `cam4.mp4` (วนซ้ำ)

AI จะสแกนภาพรวมทุก 12 เฟรม และแสดงการแจ้งเตือนเมื่อตรวจพบสัตว์

---

## Standalone Scripts (ไม่ต้องรัน Streamlit)

| ไฟล์ | คำอธิบาย | วิธีรัน |
|------|---------|---------|
| `hala_bala_fast.py` | กล้องสด Zero-Lag ด้วย Threading แยก AI thread ออกจาก display thread เพื่อให้กล้องลื่น 30 FPS | `python hala_bala_fast.py` |
| `test_ai_cam.py` | ทดสอบกล้อง + โมเดล AI โหลดตรงเข้า RAM (ไม่ผ่าน HTTP) | `python test_ai_cam.py` |
| `test_cam.py` | ทดสอบกล้อง Webcam เปล่า ไม่มี AI | `python test_cam.py` |

---

## วิวัฒนาการของโค้ด

| เวอร์ชัน | ไฟล์ | เทคโนโลยี AI | หมายเหตุ |
|---------|------|--------------|---------|
| v1 | `app-old.py` | YOLOv8 (`best.pt`) via ultralytics | รันโมเดลตรงๆ ในเครื่อง |
| v2 | `app-old-api.py` | Roboflow Cloud API (HTTPS) | ต้องการอินเทอร์เน็ต |
| v3 | `app-tiger.py` | Roboflow Local Server (localhost:9001) | 3 โหมด |
| v4 | **`app.py`** | Roboflow Local Server + WebRTC | **เวอร์ชันปัจจุบัน** 4 โหมด |

---

## Requirements

- Python 3.9+
- Roboflow Inference Server (`inference-cli`)
- Webcam (สำหรับโหมด 3 และ 4)
- ไฟล์วิดีโอ `cam2.mp4`, `cam3.mp4`, `cam4.mp4` (สำหรับโหมด 4)
