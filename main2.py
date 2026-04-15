import cv2
import numpy as np
import matplotlib.pyplot as plt

def plaka_tespit(goruntu_yolu):
    """
    Geliştirilmiş plaka tespit sistemi
    """
    # Görüntüyü oku
    img = cv2.imread(goruntu_yolu)
    if img is None:
        print(f"Görüntü yüklenemedi: {goruntu_yolu}")
        return None
    
    print(f"Görüntü boyutu: {img.shape}")
    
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
    
    print(f"Toplam {len(konturlar)} kontur bulundu")
    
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
    
    print(f"{len(plaka_adaylari)} plaka adayı bulundu")
    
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
        
        # En iyi 3 adayı göster
        print("\nEn iyi plaka adayları:")
        for i, aday in enumerate(plaka_adaylari[:3]):
            print(f"{i+1}. Skor: {aday['skor']:.1f}, Alan: {aday['alan']}, En/Boy: {aday['en_boy']:.2f}")
        
        # Birden fazla aday varsa hepsini göster
        tum_sonuclar = []
        
        for aday in plaka_adaylari[:3]:  # İlk 3 adayı al
            x, y, w, h = aday['koordinatlar']
            
            # Plaka bölgesini çıkar
            plaka_bolgesi = orijinal[y:y+h, x:x+w]
            
            # Sonuç görüntüsü
            sonuc = orijinal.copy()
            cv2.rectangle(sonuc, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            tum_sonuclar.append({
                'orijinal': orijinal,
                'gri': gri,
                'kenarlar': kenarlar,
                'kapama': kapama,
                'sonuc': sonuc,
                'plaka': plaka_bolgesi,
                'koordinatlar': (x, y, w, h),
                'skor': aday['skor']
            })
        
        return tum_sonuclar
    
    return None

def gorsellestir(sonuclar_listesi):
    """
    Tüm plaka adaylarını görselleştirir
    """
    if sonuclar_listesi is None:
        print("Plaka tespit edilemedi!")
        return
    
    for idx, sonuclar in enumerate(sonuclar_listesi):
        plt.figure(figsize=(16, 10))
        plt.suptitle(f'Plaka Adayı #{idx+1} (Skor: {sonuclar["skor"]:.1f})', fontsize=16)
        
        # Orijinal görüntü
        plt.subplot(2, 4, 1)
        plt.imshow(cv2.cvtColor(sonuclar['orijinal'], cv2.COLOR_BGR2RGB))
        plt.title('Orijinal Görüntü')
        plt.axis('off')
        
        # Gri tonlama
        plt.subplot(2, 4, 2)
        plt.imshow(sonuclar['gri'], cmap='gray')
        plt.title('Gri Tonlama + Histogram Eşitleme')
        plt.axis('off')
        
        # Kenar tespiti
        plt.subplot(2, 4, 3)
        plt.imshow(sonuclar['kenarlar'], cmap='gray')
        plt.title('Kenar Tespiti (Canny)')
        plt.axis('off')
        
        # Morfolojik işlem
        plt.subplot(2, 4, 4)
        plt.imshow(sonuclar['kapama'], cmap='gray')
        plt.title('Morfolojik İşlemler')
        plt.axis('off')
        
        # Tespit edilen plaka
        plt.subplot(2, 4, 5)
        plt.imshow(cv2.cvtColor(sonuclar['sonuc'], cv2.COLOR_BGR2RGB))
        plt.title('Plaka Tespiti')
        plt.axis('off')
        
        # Plaka bölgesi - Renkli
        plt.subplot(2, 4, 6)
        plt.imshow(cv2.cvtColor(sonuclar['plaka'], cv2.COLOR_BGR2RGB))
        plt.title('Çıkarılan Plaka (Renkli)')
        plt.axis('off')
        
        # Plaka bölgesi - Gri
        plt.subplot(2, 4, 7)
        plaka_gri = cv2.cvtColor(sonuclar['plaka'], cv2.COLOR_BGR2GRAY)
        plt.imshow(plaka_gri, cmap='gray')
        plt.title('Çıkarılan Plaka (Gri)')
        plt.axis('off')
        
        # Plaka bölgesi - İkili (Binary)
        plt.subplot(2, 4, 8)
        _, plaka_ikili = cv2.threshold(plaka_gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        plt.imshow(plaka_ikili, cmap='gray')
        plt.title('Çıkarılan Plaka (İkili)')
        plt.axis('off')
        
        plt.tight_layout()
        
    plt.show()

# KULLANIM
if __name__ == "__main__":
    goruntu_yolu = "rsm.jpg"
    
    print("=" * 60)
    print("GELİŞTİRİLMİŞ PLAKA TANIMA SİSTEMİ")
    print("=" * 60)
    print("\nGörüntü İşleme Adımları:")
    print("1. Gri tonlamaya çevirme")
    print("2. Histogram eşitleme (kontrast artırma)")
    print("3. Bilateral filtre (gürültü azaltma)")
    print("4. Kenar tespiti (Canny)")
    print("5. Morfolojik işlemler (Kapama + Genişletme)")
    print("6. Kontur bulma")
    print("7. Plaka adaylarını filtreleme ve skorlama")
    print("8. En uygun plakaları seçme\n")
    print("=" * 60)
    
    sonuclar = plaka_tespit(goruntu_yolu)
    
    if sonuclar:
        print(f"\n✓ {len(sonuclar)} plaka adayı tespit edildi!")
        for idx, s in enumerate(sonuclar):
            x, y, w, h = s['koordinatlar']
            print(f"\nAday #{idx+1}:")
            print(f"  Koordinatlar: x={x}, y={y}, genişlik={w}, yükseklik={h}")
            print(f"  Skor: {s['skor']:.1f}")
        gorsellestir(sonuclar)
    else:
        print("\n✗ Plaka tespit edilemedi!")
        print("\nÖneriler:")
        print("- Görüntü kalitesini kontrol edin")
        print("- Görüntüde plaka açıkça görünüyor mu?")
        print("- Işıklandırma yeterli mi?")