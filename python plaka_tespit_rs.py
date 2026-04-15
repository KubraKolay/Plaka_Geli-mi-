import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. GÖRÜNTÜYÜ YÜKLEME
img = cv2.imread('rs.jpg')
if img is None:
    img = cv2.imread('car.jpg')
if img is None:
    print("HATA: Görüntü yüklenemedi!")
    exit()

original_img = img.copy()
height, width = img.shape[:2]

# 2. BOYUTLANDIRMA (Orantılı)
scale_factor = 800 / width
new_width = 800
new_height = int(height * scale_factor)
img = cv2.resize(img, (new_width, new_height))

# 3. GRAY SCALE
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. KESKİNLEŞTİRME (Plaka detayları için)
kernel_sharpen = np.array([[-1,-1,-1],
                           [-1,9,-1],
                           [-1,-1,-1]])
sharpened = cv2.filter2D(gray, -1, kernel_sharpen)

# 5. ADAPTİF THRESHOLD (Işık farkları için)
thresh = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 11, 2)

# 6. MORFOLOJİK İŞLEMLER (Plaka karakterlerini birleştir)
kernel = np.ones((3, 1), np.uint8)  # Dikey birleştirme
morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

kernel2 = np.ones((1, 5), np.uint8)  # Yatay birleştirme
morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel2, iterations=1)

# 7. KONTURLARI BUL
contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 8. PLAKA ADAYLARINI FİLTRELE
plate_candidates = []
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    
    # Alan kontrolü
    area = w * h
    if area < 1000 or area > 50000:
        continue
    
    # En-boy oranı (RS plakaları için)
    aspect_ratio = w / float(h)
    if 2.0 < aspect_ratio < 6.0:  # RS plakaları daha geniş
        # Doluluk oranı
        contour_area = cv2.contourArea(contour)
        extent = contour_area / area
        
        if extent > 0.3:  # Yeterince dolu
            plate_candidates.append((x, y, w, h, extent))

# 9. EN İYİ ADAYI SEÇ (doluluk oranına göre)
plate_candidates.sort(key=lambda x: x[4], reverse=True)  # extent'e göre sırala

plate_roi = None
plate_contour = None
plate_color = None

if plate_candidates:
    # En iyi 3 adayı dene
    for i in range(min(3, len(plate_candidates))):
        x, y, w, h, extent = plate_candidates[i]
        
        # ROI'yi al
        roi = gray[y:y+h, x:x+w]
        
        # Karakter yoğunluğunu kontrol et (plaka olup olmadığını anlamak için)
        roi_small = cv2.resize(roi, (100, 30))
        _, roi_bin = cv2.threshold(roi_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Beyaz piksel oranı (karakterler siyah olacak)
        white_ratio = np.sum(roi_bin == 255) / (100 * 30)
        
        if 0.2 < white_ratio < 0.8:  # Makul bir metin yoğunluğu
            plate_contour = (x, y, w, h)
            
            # Plaka ROI'sini hazırla
            padding_x = int(w * 0.1)
            padding_y = int(h * 0.1)
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)
            x2 = min(new_width, x + w + padding_x)
            y2 = min(new_height, y + h + padding_y)
            
            plate_roi_gray = gray[y1:y2, x1:x2]
            plate_roi = cv2.resize(plate_roi_gray, (300, 100))
            plate_color = img[y1:y2, x1:x2]
            plate_color = cv2.resize(plate_color, (300, 100))
            break

# 10. SONUÇLARI GÖSTER
plt.figure(figsize=(15, 10))

# 1. Orijinal
plt.subplot(2, 4, 1)
plt.imshow(cv2.cvtColor(cv2.resize(original_img, (new_width, new_height)), cv2.COLOR_BGR2RGB))
plt.title('Orijinal Görüntü')
plt.axis('off')

# 2. Gri ton
plt.subplot(2, 4, 2)
plt.imshow(gray, cmap='gray')
plt.title('Gri Ton')
plt.axis('off')

# 3. Keskinleştirilmiş
plt.subplot(2, 4, 3)
plt.imshow(sharpened, cmap='gray')
plt.title('Keskinleştirilmiş')
plt.axis('off')

# 4. Adaptif Threshold
plt.subplot(2, 4, 4)
plt.imshow(thresh, cmap='gray')
plt.title('Adaptif Threshold')
plt.axis('off')

# 5. Morfolojik
plt.subplot(2, 4, 5)
plt.imshow(morph, cmap='gray')
plt.title('Morfolojik İşlem')
plt.axis('off')

# 6. Tespit edilen konturlar
contour_img = img.copy()
if plate_contour:
    x, y, w, h = plate_contour
    cv2.rectangle(contour_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    # Diğer adayları da göster
    for cand in plate_candidates[:5]:
        xc, yc, wc, hc, _ = cand
        cv2.rectangle(contour_img, (xc, yc), (xc+wc, yc+hc), (0, 0, 255), 1)
plt.subplot(2, 4, 6)
plt.imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
plt.title(f'Adaylar: {len(plate_candidates)}')
plt.axis('off')

# 7. Plaka ROI (Gri)
plt.subplot(2, 4, 7)
if plate_roi is not None:
    plt.imshow(plate_roi, cmap='gray')
    plt.title('Plaka ROI')
else:
    plt.text(0.5, 0.5, 'Plaka Yok', ha='center', va='center', fontsize=12)
    plt.title('Plaka ROI')
plt.axis('off')

# 8. Plaka ROI (Renkli)
plt.subplot(2, 4, 8)
if plate_color is not None:
    plt.imshow(cv2.cvtColor(plate_color, cv2.COLOR_BGR2RGB))
    plt.title('Plaka (Renkli)')
else:
    plt.text(0.5, 0.5, 'Plaka Yok', ha='center', va='center', fontsize=12)
    plt.title('Plaka (Renkli)')
plt.axis('off')

plt.tight_layout()
plt.show()

# 11. DETAYLI ÇIKTI
print("="*60)
print("PLAKA TESPİT SONUÇLARI")
print("="*60)
print(f"Görüntü Boyutu: {new_width}x{new_height}")
print(f"Bulunan Aday Sayısı: {len(plate_candidates)}")
print("-"*60)

if plate_candidates:
    print("İLK 5 ADAY:")
    for i, (x, y, w, h, ext) in enumerate(plate_candidates[:5]):
        print(f"{i+1}. Konum: ({x},{y}) Boyut: {w}x{h} Oran: {w/h:.2f} Doluluk: {ext:.2f}")

if plate_contour:
    print("\n✓ PLAKA BULUNDU!")
    x, y, w, h = plate_contour
    print(f"Plaka Konumu: x={x}, y={y}, genişlik={w}, yükseklik={h}")
    print(f"En-Boy Oranı: {w/h:.2f}")
    
    # Plaka bölgesini iyileştir ve göster
    roi = gray[y:y+h, x:x+w]
    roi = cv2.resize(roi, (400, 100))
    
    # Çeşitli threshold denemeleri
    _, binary1 = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary2 = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(roi, cmap='gray')
    plt.title('Plaka Bölgesi')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(binary1, cmap='gray')
    plt.title('Otsu Threshold')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(binary2, cmap='gray')
    plt.title('Adaptif Threshold')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Kaydet
    cv2.imwrite('tespit_edilen_plaka.jpg', cv2.rectangle(img.copy(), (x, y), (x+w, y+h), (0, 255, 0), 3))
    cv2.imwrite('plaka_roi.jpg', roi)
    cv2.imwrite('plaka_binary.jpg', binary1)
    print("\n✓ Görüntüler kaydedildi:")
    print("  - tespit_edilen_plaka.jpg")
    print("  - plaka_roi.jpg")
    print("  - plaka_binary.jpg")
else:
    print("\n✗ PLAKA BULUNAMADI!")
    print("\nÖNERİLER:")
    print("1. Görüntüyü daha net çekin")
    print("2. Plaka ışığa doğru dönük olsun")
    print("3. Plaka tam görünür olsun")
    print("4. Arka plan sade olsun")

# 12. INTERAKTİF PENCERE
if plate_contour:
    result_img = img.copy()
    x, y, w, h = plate_contour
    cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(result_img, "PLAKA TESPIT EDILDI", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
else:
    result_img = img
    cv2.putText(result_img, "PLAKA BULUNAMADI", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

cv2.imshow('Plaka Tespit Sonucu', result_img)
cv2.waitKey(0)
cv2.destroyAllWindows()