import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# OCR modülünü kontrol et
try:
    import pytesseract
    # Windows için Tesseract yolu (eğer kuruluysa)
    if os.path.exists(r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    OCR_MEVCUT = True
    print("✓ OCR modülü (pytesseract) yüklü")
except ImportError:
    OCR_MEVCUT = False
    print("✗ UYARI: pytesseract yüklü değil!")
    print("  Yüklemek için: pip install pytesseract")
    print("  Tesseract indirmek için: https://github.com/UB-Mannheim/tesseract/wiki\n")

def plaka_oku(plaka_img):
    """
    Plaka görüntüsünden karakterleri okur
    """
    if not OCR_MEVCUT:
        return "OCR yüklü değil - Tesseract kurun"
    
    try:
        # Gri tonlama
        if len(plaka_img.shape) == 3:
            gri = cv2.cvtColor(plaka_img, cv2.COLOR_BGR2GRAY)
        else:
            gri = plaka_img
        
        # Boyutu büyüt (OCR için daha iyi)
        scale_factor = 3
        width = int(gri.shape[1] * scale_factor)
        height = int(gri.shape[0] * scale_factor)
        buyutulmus = cv2.resize(gri, (width, height), interpolation=cv2.INTER_CUBIC)
        
        # Kontrast artırma
        buyutulmus = cv2.equalizeHist(buyutulmus)
        
        # Gürültü azaltma
        buyutulmus = cv2.GaussianBlur(buyutulmus, (3, 3), 0)
        
        # Adaptive thresholding
        ikili = cv2.adaptiveThreshold(buyutulmus, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        
        # Morfolojik işlemler
        kernel = np.ones((2, 2), np.uint8)
        temiz = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, kernel)
        temiz = cv2.morphologyEx(temiz, cv2.MORPH_OPEN, kernel)
        
        # Tesseract ile okuma
        config = '--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        metin = pytesseract.image_to_string(temiz, config=config)
        metin = metin.strip().replace(' ', '').replace('\n', '')
        
        if len(metin) > 2:
            return metin
        
        # Ters renk dene
        ters = cv2.bitwise_not(temiz)
        metin = pytesseract.image_to_string(ters, config=config)
        metin = metin.strip().replace(' ', '').replace('\n', '')
        
        if len(metin) > 2:
            return metin
        
        return "Okunamadı"
        
    except Exception as e:
        return f"Hata: {str(e)[:20]}"

def plaka_tespit(goruntu_yolu):
    """
    Geliştirilmiş plaka tespit sistemi
    """
    # Görüntüyü oku
    img = cv2.imread(goruntu_yolu)
    if img is None:
        print(f"  ✗ Görüntü yüklenemedi: {goruntu_yolu}")
        return None
    
    print(f"  Görüntü boyutu: {img.shape[1]}x{img.shape[0]}")
    
    # Orijinal görüntüyü sakla
    orijinal = img.copy()
    
    # 1. ADIM: Gri tonlamaya çevir
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. ADIM: Histogram eşitleme (kontrast artırma)
    gri = cv2.equalizeHist(gri)
    
    # 3. ADIM: Bilateral filtre (kenarları koruyarak gürültü azaltma)
    bulanik = cv2.bilateralFilter(gri, 11, 17, 17)
    
    # 4. ADIM: Kenar tespiti (Canny)
    kenarlar = cv2.Canny(bulanik, 30, 200)
    
    # 5. ADIM: Morfolojik işlemler
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kapama = cv2.morphologyEx(kenarlar, cv2.MORPH_CLOSE, kernel, iterations=3)
    genisletme = cv2.dilate(kapama, kernel, iterations=1)
    
    # 6. ADIM: Kontur bulma
    konturlar, _ = cv2.findContours(genisletme, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"  {len(konturlar)} kontur bulundu")
    
    # 7. ADIM: Plaka adaylarını bul
    plaka_adaylari = []
    
    for kontur in konturlar:
        # Kontur alanı
        alan = cv2.contourArea(kontur)
        
        # Çok küçük alanları atla
        if alan < 200:
            continue
        
        # Yaklaşık kontur
        peri = cv2.arcLength(kontur, True)
        yaklasik = cv2.approxPolyDP(kontur, 0.02 * peri, True)
        
        # Sınırlayıcı dikdörtgen
        x, y, w, h = cv2.boundingRect(kontur)
        
        # En-boy oranı
        en_boy_orani = w / float(h)
        
        # Plaka kriterleri (daha esnek)
        if (1.5 < en_boy_orani < 7.0 and 
            w > 50 and h > 15 and
            alan > 500):
            
            # Doluluk oranı (plakalar genelde dolu dikdörtgenlerdir)
            doluluk = alan / (w * h)
            
            if doluluk > 0.4:
                plaka_adaylari.append({
                    'koordinatlar': (x, y, w, h),
                    'alan': alan,
                    'en_boy': en_boy_orani,
                    'doluluk': doluluk,
                    'koseler': len(yaklasik)
                })
    
    print(f"  {len(plaka_adaylari)} plaka adayı bulundu")
    
    # 8. ADIM: En iyi plakayı seç
    if plaka_adaylari:
        # Skorlama sistemi
        for aday in plaka_adaylari:
            skor = 0
            # Alan skoru
            skor += min(aday['alan'] / 5000, 1.0) * 30
            # En-boy oranı skoru (ideal 3-5 arası)
            if 2.5 < aday['en_boy'] < 5.5:
                skor += 40
            # Doluluk skoru
            skor += aday['doluluk'] * 30
            
            aday['skor'] = skor
        
        # En yüksek skora göre sırala
        plaka_adaylari.sort(key=lambda x: x['skor'], reverse=True)
        
        # En iyi adayı al
        en_iyi = plaka_adaylari[0]
        x, y, w, h = en_iyi['koordinatlar']
        
        # Plaka bölgesini çıkar
        plaka_bolgesi = orijinal[y:y+h, x:x+w]
        
        # Plakayı oku
        plaka_metni = plaka_oku(plaka_bolgesi)
        
        # Sonuç görüntüsü
        sonuc = orijinal.copy()
        cv2.rectangle(sonuc, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
        # Plaka metnini görüntüye yaz
        cv2.putText(sonuc, plaka_metni, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Plaka bölgesini kaydet
        dosya_adi = os.path.basename(goruntu_yolu)
        plaka_dosya = f"plaka_{dosya_adi}"
        cv2.imwrite(plaka_dosya, plaka_bolgesi)
        print(f"  ✓ Plaka bölgesi kaydedildi: {plaka_dosya}")
        
        return {
            'orijinal': orijinal,
            'gri': gri,
            'kenarlar': kenarlar,
            'kapama': kapama,
            'sonuc': sonuc,
            'plaka': plaka_bolgesi,
            'koordinatlar': (x, y, w, h),
            'skor': en_iyi['skor'],
            'plaka_metni': plaka_metni,
            'dosya_adi': dosya_adi
        }
    
    return None

def gorsellestir_hepsi(tum_sonuclar):
    """
    Tüm resimlerin sonuçlarını tek pencerede gösterir
    """
    if not tum_sonuclar:
        print("Görselleştirilecek sonuç yok!")
        return
    
    n = len(tum_sonuclar)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4*n))
    
    if n == 1:
        axes = [axes]
    
    for idx, sonuclar in enumerate(tum_sonuclar):
        plaka_text = sonuclar.get('plaka_metni', 'Bilinmiyor')
        dosya = sonuclar.get('dosya_adi', '')
        
        # Orijinal
        axes[idx][0].imshow(cv2.cvtColor(sonuclar['orijinal'], cv2.COLOR_BGR2RGB))
        axes[idx][0].set_title(f'{dosya}\nOrijinal')
        axes[idx][0].axis('off')
        
        # Kenarlar
        axes[idx][1].imshow(sonuclar['kenarlar'], cmap='gray')
        axes[idx][1].set_title('Kenar Tespiti')
        axes[idx][1].axis('off')
        
        # Tespit
        axes[idx][2].imshow(cv2.cvtColor(sonuclar['sonuc'], cv2.COLOR_BGR2RGB))
        axes[idx][2].set_title(f'Plaka Tespiti\nSkor: {sonuclar["skor"]:.1f}')
        axes[idx][2].axis('off')
        
        # Plaka
        axes[idx][3].imshow(cv2.cvtColor(sonuclar['plaka'], cv2.COLOR_BGR2RGB))
        axes[idx][3].set_title(f'PLAKA:\n{plaka_text}', fontweight='bold', fontsize=12)
        axes[idx][3].axis('off')
    
    plt.tight_layout()
    plt.show()

# ANA PROGRAM
if __name__ == "__main__":
    # İşlenecek resim dosyaları
    resim_dosyalari = ["resim.jpg", "r.jpg", "rs.jpg", "s.jpg", "rsm.jpg"]
    
    print("=" * 70)
    print("ÇOKLU PLAKA TANIMA SİSTEMİ")
    print("=" * 70)
    print("\nGörüntü İşleme Adımları:")
    print("1. Gri tonlamaya çevirme")
    print("2. Histogram eşitleme (kontrast artırma)")
    print("3. Bilateral filtre (gürültü azaltma)")
    print("4. Kenar tespiti (Canny)")
    print("5. Morfolojik işlemler (Kapama + Genişletme)")
    print("6. Kontur bulma")
    print("7. Plaka adaylarını filtreleme ve skorlama")
    print("8. OCR ile karakter tanıma\n")
    print("=" * 70)
    
    tum_sonuclar = []
    
    for resim_dosya in resim_dosyalari:
        if not os.path.exists(resim_dosya):
            print(f"\n✗ Dosya bulunamadı: {resim_dosya}")
            continue
        
        print(f"\n{'='*70}")
        print(f"İŞLENİYOR: {resim_dosya}")
        print('='*70)
        
        sonuc = plaka_tespit(resim_dosya)
        
        if sonuc:
            plaka_text = sonuc.get('plaka_metni', 'Bilinmiyor')
            x, y, w, h = sonuc['koordinatlar']
            
            print(f"\n  ✓✓✓ PLAKA TESPİT EDİLDİ ✓✓✓")
            print(f"  {'='*66}")
            print(f"  PLAKA NUMARASI: {plaka_text}")
            print(f"  {'='*66}")
            print(f"  Koordinatlar: x={x}, y={y}, w={w}, h={h}")
            print(f"  Skor: {sonuc['skor']:.1f}")
            
            tum_sonuclar.append(sonuc)
        else:
            print(f"  ✗ Plaka tespit edilemedi!")
    
    print(f"\n{'='*70}")
    print(f"ÖZET: {len(tum_sonuclar)}/{len(resim_dosyalari)} resimde plaka tespit edildi")
    print('='*70)
    
    if tum_sonuclar:
        print("\nTespit edilen plakalar:")
        for i, s in enumerate(tum_sonuclar, 1):
            print(f"  {i}. {s['dosya_adi']} -> {s['plaka_metni']}")
        
        print("\nGörselleştirme açılıyor...")
        gorsellestir_hepsi(tum_sonuclar)
    else:
        print("\nHiçbir resimde plaka tespit edilemedi!")
        print("\nÖneriler:")
        print("- Görüntü dosya adlarını kontrol edin")
        print("- Görüntü kalitesini kontrol edin")
        print("- Plakaların net ve görünür olduğundan emin olun")