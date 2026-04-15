import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Sadece bu dosyalarda ara
target_files = ['rs.jpg', 'rsm.jpg', 's.jpg', 'r.jpg', 'resim.jpg']
available_files = []

print("ARANACAK DOSYALAR:")
print("-" * 40)

for file in target_files:
    if os.path.exists(file):
        available_files.append(file)
        print(f"✓ {file} - BULUNDU")
    else:
        print(f"✗ {file} - BULUNAMADI")

if not available_files:
    print("\nHİÇBİR DOSYA BULUNAMADI!")
    print("Lütfen dosyaların aynı klasörde olduğundan emin olun.")
    exit()

print(f"\nToplam {len(available_files)} dosya işlenecek...")

# Her dosya için işlem
results = []

for img_file in available_files:
    print(f"\n{'='*50}")
    print(f"İŞLENİYOR: {img_file}")
    print('='*50)
    
    # Görüntüyü yükle
    img = cv2.imread(img_file)
    if img is None:
        print(f"  ⚠ Yüklenemedi!")
        continue
    
    original = img.copy()
    h, w = img.shape[:2]
    print(f"  Boyut: {w}x{h}")
    
    # 1. BOYUTLANDIRMA (plaka için optimize)
    # Görüntü çok küçükse büyüt
    if w < 600:
        scale = 800 / w
        new_w = 800
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h))
        print(f"  Yeniden boyutlandırıldı: {new_w}x{new_h}")
    
    # 2. GRI TON ve KESKINLESTIRME
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Keskinleştirme filtresi
    kernel_sharpen = np.array([[-1,-1,-1],
                               [-1, 9,-1],
                               [-1,-1,-1]])
    sharp = cv2.filter2D(gray, -1, kernel_sharpen)
    
    # 3. MULTI-YÖNTEM PLAKA ARAMA
    
    candidates = []
    
    # YÖNTEM A: VERTICAL EDGES (dikey kenarlar - plaka karakterleri)
    sobelx = cv2.Sobel(sharp, cv2.CV_64F, 1, 0, ksize=3)
    sobelx_abs = np.absolute(sobelx)
    sobelx_8u = np.uint8(sobelx_abs / np.max(sobelx_abs) * 255)
    
    # Yatayda birleştir (karakterleri birleştirmek için)
    kernel_v = np.ones((1, 15), np.uint8)
    vertical_edges = cv2.morphologyEx(sobelx_8u, cv2.MORPH_CLOSE, kernel_v)
    
    # YÖNTEM B: WHITE REGIONS (beyaz bölgeler - plaka arka planı)
    _, white_mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    
    # YÖNTEM C: ADAPTIVE THRESHOLD
    adaptive = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 11, 2)
    kernel_c = np.ones((2, 20), np.uint8)
    adaptive_closed = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel_c)
    
    # 4. TÜM YÖNTEMLERİN KONTURLERİNİ TOPLA
    all_contours = []
    
    # Vertical edges'ten konturlar
    contours_v, _ = cv2.findContours(vertical_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_contours.extend(contours_v)
    
    # White regions'tan konturlar
    contours_w, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_contours.extend(contours_w)
    
    # Adaptive'ten konturlar
    contours_a, _ = cv2.findContours(adaptive_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_contours.extend(contours_a)
    
    # 5. PLAKA ADAYLARINI FİLTRELE
    plate_candidates = []
    
    for contour in all_contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        
        # Çok küçük veya çok büyükleri ele
        area = cw * ch
        if area < 500 or area > 50000:
            continue
        
        # En-boy oranı (plakalar için)
        aspect_ratio = cw / float(ch)
        if not (1.5 < aspect_ratio < 5.0):
            continue
        
        # ROI analizi
        roi = gray[y:y+ch, x:x+cw]
        if roi.size == 0:
            continue
        
        # Karakter benzeri yapı kontrolü
        roi_resized = cv2.resize(roi, (100, 30))
        _, roi_binary = cv2.threshold(roi_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Siyah (karakter) ve beyaz (arka plan) oranı
        black_pixels = np.sum(roi_binary == 0)
        white_pixels = np.sum(roi_binary == 255)
        total_pixels = roi_binary.size
        
        black_ratio = black_pixels / total_pixels
        white_ratio = white_pixels / total_pixels
        
        # Plakalarda hem siyah hem beyaz olmalı
        if 0.2 < black_ratio < 0.8 and 0.2 < white_ratio < 0.8:
            # Kontur düzenliliği
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            
            # Dikdörtgenlik puanı
            rect_area = cw * ch
            contour_area = cv2.contourArea(contour)
            extent = contour_area / rect_area if rect_area > 0 else 0
            
            if extent > 0.6:  # Yeterince dikdörtgen
                # Puanlama
                score = 0
                
                # En-boy oranı puanı (3.0 ideal)
                score += 10.0 / (abs(aspect_ratio - 3.0) + 1)
                
                # Boyut puanı
                ideal_area = 10000
                score += 10.0 / (abs(area - ideal_area) / 1000 + 1)
                
                # Dikdörtgenlik puanı
                score += extent * 5
                
                plate_candidates.append((x, y, cw, ch, aspect_ratio, score, roi))
    
    print(f"  Bulunan aday sayısı: {len(plate_candidates)}")
    
    # 6. EN İYİ ADAYI SEÇ
    best_plate = None
    if plate_candidates:
        # Skora göre sırala
        plate_candidates.sort(key=lambda x: x[5], reverse=True)
        
        # İlk 3 adayı değerlendir
        for i in range(min(3, len(plate_candidates))):
            x, y, cw, ch, aspect, score, roi = plate_candidates[i]
            
            # Ek kontrol: Yatay ve dikey histogram
            roi_small = cv2.resize(roi, (100, 30))
            _, roi_bin = cv2.threshold(roi_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Yatay projeksiyon (satırlardaki siyah pikseller)
            horizontal_proj = np.sum(roi_bin == 0, axis=1)
            # Dikey projeksiyon (sütunlardaki siyah pikseller)
            vertical_proj = np.sum(roi_bin == 0, axis=0)
            
            # Değişim katsayısı (metin bölgelerinde yüksektir)
            h_var = np.std(horizontal_proj) / (np.mean(horizontal_proj) + 1e-5)
            v_var = np.std(vertical_proj) / (np.mean(vertical_proj) + 1e-5)
            
            if h_var > 0.3 and v_var > 0.4:  # Metin benzeri yapı
                best_plate = (x, y, cw, ch, aspect, score, roi)
                print(f"  ✓ En iyi aday seçildi: {cw}x{ch} (oran: {aspect:.2f}, skor: {score:.1f})")
                break
    
    # 7. SONUÇLARI KAYDET
    result_img = img.copy()
    found = best_plate is not None
    
    if found:
        x, y, cw, ch, aspect, score, roi = best_plate
        
        # Plakayı işaretle
        cv2.rectangle(result_img, (x, y), (x+cw, y+ch), (0, 255, 0), 3)
        
        # Plaka ROI'sini hazırla
        padding = int(max(cw, ch) * 0.1)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img.shape[1], x + cw + padding)
        y2 = min(img.shape[0], y + ch + padding)
        
        plate_roi_color = img[y1:y2, x1:x2]
        plate_roi_gray = gray[y1:y2, x1:x2]
        
        if plate_roi_color.size > 0:
            plate_roi_color = cv2.resize(plate_roi_color, (300, 100))
        if plate_roi_gray.size > 0:
            plate_roi_gray = cv2.resize(plate_roi_gray, (300, 100))
        
        # Kaydet
        output_name = f"PLAKA_BULUNDU_{img_file}"
        cv2.imwrite(output_name, result_img)
        
        results.append({
            'file': img_file,
            'found': True,
            'x': x, 'y': y, 'w': cw, 'h': ch,
            'aspect': aspect,
            'score': score,
            'output': output_name,
            'roi_gray': plate_roi_gray,
            'roi_color': plate_roi_color
        })
        
        print(f"  ✓ PLAKA BULUNDU ve kaydedildi: {output_name}")
    else:
        results.append({
            'file': img_file,
            'found': False,
            'x': 0, 'y': 0, 'w': 0, 'h': 0,
            'aspect': 0,
            'score': 0,
            'output': '',
            'roi_gray': None,
            'roi_color': None
        })
        print(f"  ✗ PLAKA BULUNAMADI")
    
    # 8. GÖRSELLEŞTİRME
    plt.figure(figsize=(15, 8))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title(f'{img_file}\n{w}x{h}')
    plt.axis('off')
    
    # Gri ton
    plt.subplot(2, 4, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Ton')
    plt.axis('off')
    
    # Dikey kenarlar
    plt.subplot(2, 4, 3)
    plt.imshow(vertical_edges, cmap='gray')
    plt.title('Dikey Kenarlar')
    plt.axis('off')
    
    # Beyaz bölgeler
    plt.subplot(2, 4, 4)
    plt.imshow(white_mask, cmap='gray')
    plt.title('Beyaz Bölgeler')
    plt.axis('off')
    
    # Sonuç
    plt.subplot(2, 4, 5)
    if found:
        plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        plt.title(f'Plaka Bulundu!\n{cw}x{ch} ({aspect:.2f})')
    else:
        plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        plt.title('Plaka Bulunamadı')
    plt.axis('off')
    
    # ROI Gri
    plt.subplot(2, 4, 6)
    if found and results[-1]['roi_gray'] is not None:
        plt.imshow(results[-1]['roi_gray'], cmap='gray')
        plt.title('Plaka ROI (Gri)')
    else:
        plt.text(0.5, 0.5, 'YOK', ha='center', va='center', fontsize=20)
        plt.title('Plaka ROI (Gri)')
    plt.axis('off')
    
    # ROI Renkli
    plt.subplot(2, 4, 7)
    if found and results[-1]['roi_color'] is not None:
        plt.imshow(cv2.cvtColor(results[-1]['roi_color'], cv2.COLOR_BGR2RGB))
        plt.title('Plaka ROI (Renkli)')
    else:
        plt.text(0.5, 0.5, 'YOK', ha='center', va='center', fontsize=20)
        plt.title('Plaka ROI (Renkli)')
    plt.axis('off')
    
    # Bilgi
    plt.subplot(2, 4, 8)
    info_text = f"Dosya: {img_file}\n"
    info_text += f"Boyut: {w}x{h}\n"
    info_text += f"Aday: {len(plate_candidates)}\n"
    if found:
        info_text += f"BULUNDU ✓\n"
        info_text += f"Skor: {score:.1f}\n"
        info_text += f"Oran: {aspect:.2f}"
    else:
        info_text += f"BULUNAMADI ✗"
    
    plt.text(0.1, 0.5, info_text, fontsize=10, 
             verticalalignment='center', transform=plt.gca().transAxes)
    plt.axis('off')
    
    plt.suptitle(f"PLAKA TESPİTİ: {img_file}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# 9. FİNAL RAPOR
print(f"\n{'='*80}")
print("FİNAL SONUÇ RAPORU")
print('='*80)

found_count = sum(1 for r in results if r['found'])
print(f"İşlenen dosya sayısı: {len(results)}")
print(f"Plaka bulunan dosya sayısı: {found_count}")
print(f"Plaka bulunamayan dosya sayısı: {len(results) - found_count}")

if found_count > 0:
    print("\n✓ PLAKA BULUNAN DOSYALAR:")
    print("-" * 70)
    for r in results:
        if r['found']:
            print(f"  • {r['file']:15s} -> {r['w']}x{r['h']} (Oran: {r['aspect']:.2f}, Skor: {r['score']:.1f})")
            print(f"    Kaydedildi: {r['output']}")
    
    # Tüm bulunan plakaları bir arada göster
    fig, axes = plt.subplots(1, found_count, figsize=(5*found_count, 5))
    if found_count == 1:
        axes = [axes]
    
    idx = 0
    for r in results:
        if r['found'] and r['roi_gray'] is not None:
            axes[idx].imshow(r['roi_gray'], cmap='gray')
            axes[idx].set_title(f"{r['file']}\n{r['w']}x{r['h']}")
            axes[idx].axis('off')
            idx += 1
    
    plt.suptitle("BULUNAN PLAKALAR", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

# 10. TÜM GÖRÜNTÜLERİ KARŞILAŞTIRMALI GÖSTER
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for i in range(min(6, len(results))):
    if i < len(results):
        r = results[i]
        img = cv2.imread(r['file'])
        if img is not None:
            img = cv2.resize(img, (300, 200))
            
            if r['found']:
                # Yeşil çerçeve
                cv2.rectangle(img, (10, 10), (290, 190), (0, 255, 0), 3)
                title_color = 'green'
                status = "✓"
            else:
                # Kırmızı çerçeve
                cv2.rectangle(img, (10, 10), (290, 190), (255, 0, 0), 3)
                title_color = 'red'
                status = "✗"
            
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[i].set_title(f"{r['file']}\n{status}", color=title_color)
            axes[i].axis('off')
    else:
        axes[i].axis('off')

plt.suptitle(f"TÜM DOSYALAR - {found_count}/{len(results)} PLAKA BULUNDU", 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\nİşlem tamamlandı! Çıkmak için bir tuşa basın...")
cv2.waitKey(0)
cv2.destroyAllWindows()