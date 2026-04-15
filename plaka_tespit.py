import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Dosya kontrolü
files = os.listdir('.')
print("Klasördeki dosyalar:")
for file in files:
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        print(f"  - {file}")

# Hangi görüntü dosyası var?
image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
if not image_files:
    print("HATA: Klasörde resim dosyası yok!")
    print("Lütfen rs.jpg veya car.jpg dosyasını bu klasöre koyun.")
    exit()

# İlk resim dosyasını kullan
image_file = image_files[0]
print(f"\nKullanılacak görüntü: {image_file}")

# 1. GÖRÜNTÜYÜ YÜKLEME
img = cv2.imread(image_file)
if img is None:
    print(f"HATA: {image_file} yüklenemedi!")
    exit()

print(f"Görüntü boyutu: {img.shape[1]}x{img.shape[0]}")

original_img = img.copy()
height, width = img.shape[:2]

# 2. BOYUTLANDIRMA (Orantılı)
target_width = 800
scale_factor = target_width / width
new_width = target_width
new_height = int(height * scale_factor)
img = cv2.resize(img, (new_width, new_height))

# 3. GRAY SCALE
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. KESKİNLEŞTİRME
kernel_sharpen = np.array([[-1,-1,-1],
                           [-1,9,-1],
                           [-1,-1,-1]])
sharpened = cv2.filter2D(gray, -1, kernel_sharpen)

# 5. ADAPTİF THRESHOLD
thresh = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 11, 2)

# 6. MORFOLOJİK İŞLEMLER
kernel = np.ones((3, 1), np.uint8)
morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

kernel2 = np.ones((1, 5), np.uint8)
morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel2, iterations=1)

# 7. KONTURLARI BUL
contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 8. PLAKA ADAYLARINI FİLTRELE
plate_candidates = []
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    
    area = w * h
    if area < 800 or area > 30000:
        continue
    
    aspect_ratio = w / float(h)
    if 1.8 < aspect_ratio < 5.0:
        contour_area = cv2.contourArea(contour)
        extent = contour_area / area if area > 0 else 0
        
        if extent > 0.2:
            plate_candidates.append((x, y, w, h, extent))

# 9. EN İYİ ADAYI SEÇ
plate_candidates.sort(key=lambda x: x[4], reverse=True)

plate_roi = None
plate_contour = None
plate_color = None

if plate_candidates:
    for i in range(min(3, len(plate_candidates))):
        x, y, w, h, extent = plate_candidates[i]
        
        roi = gray[y:y+h, x:x+w]
        
        # Karakter yoğunluğu kontrolü
        if roi.size == 0:
            continue
            
        roi_small = cv2.resize(roi, (100, 30))
        _, roi_bin = cv2.threshold(roi_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        white_ratio = np.sum(roi_bin == 255) / (100 * 30)
        
        if 0.15 < white_ratio < 0.85:
            plate_contour = (x, y, w, h)
            
            padding_x = int(w * 0.15)
            padding_y = int(h * 0.15)
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)
            x2 = min(new_width, x + w + padding_x)
            y2 = min(new_height, y + h + padding_y)
            
            plate_roi_gray = gray[y1:y2, x1:x2]
            if plate_roi_gray.size > 0:
                plate_roi = cv2.resize(plate_roi_gray, (300, 100))
                plate_color = img[y1:y2, x1:x2]
                if plate_color.size > 0:
                    plate_color = cv2.resize(plate_color, (300, 100))
            break

# 10. GÖRSELLEŞTİRME
plt.figure(figsize=(15, 8))

# Orijinal
plt.subplot(2, 4, 1)
plt.imshow(cv2.cvtColor(cv2.resize(original_img, (new_width, new_height)), cv2.COLOR_BGR2RGB))
plt.title(f'Orijinal: {image_file}')
plt.axis('off')

# Gri ton
plt.subplot(2, 4, 2)
plt.imshow(gray, cmap='gray')
plt.title('Gri Ton')
plt.axis('off')

# Adaptif Threshold
plt.subplot(2, 4, 3)
plt.imshow(thresh, cmap='gray')
plt.title('Adaptif Threshold')
plt.axis('off')

# Morfolojik
plt.subplot(2, 4, 4)
plt.imshow(morph, cmap='gray')
plt.title('Morfolojik İşlem')
plt.axis('off')

# Konturlar
contour_img = img.copy()
if plate_contour:
    x, y, w, h = plate_contour
    cv2.rectangle(contour_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    for cand in plate_candidates[:3]:
        xc, yc, wc, hc, _ = cand
        cv2.rectangle(contour_img, (xc, yc), (xc+wc, yc+hc), (0, 0, 255), 1)
plt.subplot(2, 4, 5)
plt.imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
plt.title(f'Adaylar: {len(plate_candidates)}')
plt.axis('off')

# Plaka ROI
plt.subplot(2, 4, 6)
if plate_roi is not None:
    plt.imshow(plate_roi, cmap='gray')
    plt.title('Plaka ROI')
else:
    plt.text(0.5, 0.5, 'Bulunamadı', ha='center', va='center')
    plt.title('Plaka ROI')
plt.axis('off')

# Plaka Renkli
plt.subplot(2, 4, 7)
if plate_color is not None:
    plt.imshow(cv2.cvtColor(plate_color, cv2.COLOR_BGR2RGB))
    plt.title('Plaka (Renkli)')
else:
    plt.text(0.5, 0.5, 'Bulunamadı', ha='center', va='center')
    plt.title('Plaka (Renkli)')
plt.axis('off')

# Boş
plt.subplot(2, 4, 8)
plt.text(0.5, 0.5, f'Dosya: {image_file}\nBoyut: {width}x{height}\nAday: {len(plate_candidates)}', 
         ha='center', va='center', fontsize=10)
plt.axis('off')

plt.tight_layout()
plt.show()

# 11. SONUÇ
print("\n" + "="*60)
print("SONUÇ")
print("="*60)

if plate_contour:
    print("✓ PLAKA BULUNDU!")
    x, y, w, h = plate_contour
    print(f"Konum: ({x}, {y})")
    print(f"Boyut: {w}x{h}")
    print(f"Oran: {w/h:.2f}")
    
    # Kaydet
    cv2.imwrite('tespit_sonucu.jpg', contour_img)
    if plate_roi is not None:
        cv2.imwrite('plaka_kesit.jpg', plate_roi)
    print("\nDosyalar kaydedildi:")
    print("- tespit_sonucu.jpg")
    print("- plaka_kesit.jpg")
else:
    print("✗ PLAKA BULUNAMADI")
    print("\nİpuçları:")
    print("1. Görüntüde plaka net görünüyor mu?")
    print("2. Işık yeterli mi?")
    print(f"3. {len(plate_candidates)} aday bulundu, ayarları değiştirmeyi deneyin")

# 12. OPENCV PENCERESİ
cv2.imshow('Plaka Tespit Sonucu', contour_img)
print("\nPencereyi kapatmak için bir tuşa basın...")
cv2.waitKey(0)
cv2.destroyAllWindows()