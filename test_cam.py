import cv2

print("📸 กำลังเปิดกล้อง Webcam... (คลิกที่หน้าต่างวิดีโอแล้วกด 'q' เพื่อปิด)")

# 1. เชื่อมต่อกล้องตัวแรกของเครื่อง
cap = cv2.VideoCapture(0)

# เช็กว่าเชื่อมต่อกล้องสำเร็จหรือไม่
if not cap.isOpened():
    print("❌ ไม่สามารถเปิดกล้องได้ โปรดเช็กว่ามีโปรแกรมอื่นใช้งานกล้องอยู่หรือไม่")
    exit()

# 2. วนลูปดึงภาพมาโชว์ให้เร็วที่สุดเท่าที่คอมพิวเตอร์ทำได้
while True:
    ret, frame = cap.read()
    
    if not ret:
        print("❌ ดึงภาพจากกล้องไม่ได้")
        break
        
    # โชว์ภาพบนหน้าต่าง Windows
    cv2.imshow("Pure Webcam Test (Press 'q' to exit)", frame)
    
    # ดักจับการกดปุ่ม 'q' เพื่อออกจากลูป
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 3. คืนค่ากล้องและปิดหน้าต่างทั้งหมด
cap.release()
cv2.destroyAllWindows()
print("✅ ปิดกล้องเรียบร้อย")