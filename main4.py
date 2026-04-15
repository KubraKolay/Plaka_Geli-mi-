import cv2
import numpy as np
import os
import easyocr  # Harfleri okumak için en iyi araç

# Okuyucuyu hazırla (Türkçe ve İngilizce karakterler için)
reader = easyocr.Reader(['en'])

target_files = [ 'r.jpg',]
available_files = [f for f in target_files if os.path.exists(f)]

print("\n" + "="*40)
print("PLAKA OKUMA SİSTEMİ BAŞLATILDI")
print("="*40)

for img_file in available_files:
    img = cv2.imread(img_file)
    if img is None: continue
    
    # 1. Görüntü İşleme ile Plaka Yerini Bulma
    h, w = img.shape[:2]
    img_resized = cv2.resize(img, (800, int(h * (800 / w))))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    # Gürültü azalt ve kenarları bul
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(blur, 30, 200)
    
    # Harfleri birleştir
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(edged, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate_text = "OKUNAMADI"
    
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        if len(approx) == 4:
            x, y, w_p, h_p = cv2.boundingRect(approx)
            aspect_ratio = w_p / float(h_p)
            
            if 2.2 < aspect_ratio < 6.0:
                # 2. Karakter Okuma (OCR)
                # Plaka bölgesini kesiyoruz
                plate_roi = gray[y:y+h_p, x:x+w_p]
                
                # Kesilen bölgeyi okuması için EasyOCR'a gönderiyoruz
                result = pytesseract.image_to_string(plate_roi)
                
                if result:
                    # Okunan metni temizle (boşlukları ve garip karakterleri at)
                    plate_text = result[0][-2].upper().replace(" ", "")
                break

    # 3. Terminale Yazdır
    print(f"RESİM: {img_file:10} | OKUNAN PLAKA: {plate_text}")

print("="*40 + "\n")