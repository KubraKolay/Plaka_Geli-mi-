import cv2
import numpy as np

# Kamerayı aç
cap = cv2.VideoCapture(0)

# Takip edilecek renk aralığı (örneğin: mavi)
lower_blue = np.array([100, 150, 0])
upper_blue = np.array([140, 255, 255])

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # HSV renk uzayına çevir
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Renk maskesi oluştur
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Gürültü temizleme
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # Konturları bul
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # En büyük konturu bul
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Merkez noktası
        center_x = x + w // 2
        center_y = y + h // 2
        
        # Çerçeve çiz
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
        
        # Bilgi yaz
        cv2.putText(frame, f"X:{center_x}, Y:{center_y}", (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Göster
    cv2.imshow("Original", frame)
    cv2.imshow("Mask", mask)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()