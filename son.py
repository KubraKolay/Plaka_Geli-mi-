import cv2
import numpy as np
import pytesseract
import matplotlib.pyplot as plt
import os

# Tesseract yolunu belirt (Kendi yolunla kontrol et!)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def gorsellestirerek_plaka_oku(dosya):
    if not os.path.exists(dosya):
        print(f"Hata: {dosya} bulunamadı.")
        return

    # 1. Orijinal Görüntü
    img = cv2.imread(dosya)
    h, w = img.shape[:2]
    img = cv2.resize(img, (800, int(h * (800 / w))))
    original = img.copy()

    # 2. Gri Ton ve Filtreleme
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 13, 15, 15)

    # 3. Kenar Tespiti (Canny)
    edged = cv2.Canny(blur, 30, 200)

    # 4. Morfolojik Genişletme (Harfleri ve çerçeveyi birleştirme)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(edged, kernel, iterations=1)

    # 5. Konturları Bulma
    contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    detected_plate_roi = None
    plate_text = "OKUNAMADI"

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        if len(approx) == 4:
            x, y, w_p, h_p = cv2.boundingRect(approx)
            aspect_ratio = w_p / float(h_p)
            
            if 2.2 < aspect_ratio < 6.0:
                # Plaka bölgesini gri resimden kesiyoruz
                detected_plate_roi = gray[y:y+h_p, x:x+w_p]
                
                # Tesseract ile oku
                custom_config = r'--psm 7 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                plate_text = pytesseract.image_to_string(detected_plate_roi, config=custom_config)
                
                # Orijinal resme yeşil kutu çiz
                cv2.drawContours(img, [approx], -1, (0, 255, 0), 3)
                break

    # --- GÖRSELLEŞTİRME PANELİ ---
    plt.figure(figsize=(15, 10))

    # Adım 1: Gri Ton
    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title("1. Gri Ton (Grayscale)")
    plt.axis('off')

    # Adım 2: Kenarlar
    plt.subplot(2, 3, 2)
    plt.imshow(edged, cmap='gray')
    plt.title("2. Kenar Tespiti (Canny)")
    plt.axis('off')

    # Adım 3: Genişletme
    plt.subplot(2, 3, 3)
    plt.imshow(dilated, cmap='gray')
    plt.title("3. Alan Birleştirme (Dilated)")
    plt.axis('off')

    # Adım 4: Tespit Edilen Yer
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("4. Plaka Konumu")
    plt.axis('off')

    # Adım 5: Kesilen Plaka (ROI)
    plt.subplot(2, 3, 5)
    if detected_plate_roi is not None:
        plt.imshow(detected_plate_roi, cmap='gray')
        plt.title(f"5. Okunan Bölge\nMetin: {plate_text.strip()}")
    else:
        plt.text(0.5, 0.5, "Bulunamadı", ha='center')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    print(f"\n--- SONUÇ ---")
    print(f"RESİM: {dosya}")
    print(f"PLAKA: {plate_text.strip()}")

# Çalıştır
gorsellestirerek_plaka_oku('r.jpg')