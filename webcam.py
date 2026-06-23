from ultralytics import YOLO

# 1. โหลดสมอง AI 
model = YOLO("best.pt")

print("📸 กำลังเปิดกล้อง Webcam... (คลิกที่หน้าต่างวิดีโอแล้วกด 'q' เพื่อปิด)")

# 2. สั่งรันกล้อง
results = model.predict(source="0", show=True, stream=True)

# 3. *** บรรทัดสำคัญ: วนลูปเพื่อดึงภาพมาโชว์เรื่อยๆ ไม่ให้โปรแกรมปิดตัวเอง ***
for r in results:
    pass