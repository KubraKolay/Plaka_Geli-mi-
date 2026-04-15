import cv2
import numpy as np
import matplotlib.pyplot as plt

def plaka_tespit(goruntu_yolu):
    """
    Temel görüntü işleme teknikleriyle plaka tespiti yapar
    """
    # Görüntüyü oku
    img = cv2.imread(goruntu_yolu)
    if img is None:
        print(f"Görüntü yüklenemedi: {goruntu_yolu}")
        return None
    
    # Orijinal görüntüyü sakla
    orijinal = img.copy()
    
    # 1. ADIM: Gri tonlamaya çevir
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. ADIM: Gürültü azaltma (Gaussian Blur)
    bulanık = cv2.GaussianBlur(gri, (5, 5), 0)
    
    # 3. ADIM: Kenar tespiti (Canny)
    kenarlar = cv2.Canny(bulanık, 50, 150)
    
    # 4. ADIM: Morfolojik işlemler (Kapama işlemi)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kapama = cv2.morphologyEx(kenarlar, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # 5. ADIM: Genişletme işlemi
    genisletme = cv2.dilate(kapama, kernel, iterations=1)
    
    # 6. ADIM: Kontur bulma
    konturlar, _ = cv2.findContours(genisletme, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 7. ADIM: Plaka adaylarını filtrele
    plaka_adaylari = []
    
    for kontur in konturlar:
        # Kontur alanı
        alan = cv2.contourArea(kontur)
        
        # Çok küçük alanları atla
        if alan < 500:
            continue
        
        # Sınırlayıcı dikdörtgen
        x, y, w, h = cv2.boundingRect(kontur)
        
        # En-boy oranı kontrolü (plakalar genelde yatay dikdörtgen)
        en_boy_orani = w / float(h)
        
        # Plaka kriterleri:
        # - En-boy oranı 2-6 arası
        # - Alan yeterince büyük
        # - Yükseklik görüntünün 1/10'u ile 1/3'ü arası
        if 2.0 < en_boy_orani < 6.0 and img.shape[0]/10 < h < img.shape[0]/3:
            plaka_adaylari.append((x, y, w, h, alan))
    
    # 8. ADIM: En uygun plakayı seç (en büyük alan)
    if plaka_adaylari:
        plaka_adaylari.sort(key=lambda x: x[4], reverse=True)
        x, y, w, h, _ = plaka_adaylari[0]
        
        # Plaka bölgesini çıkar
        plaka_bolgesi = orijinal[y:y+h, x:x+w]
        
        # Sonuçları görselleştir
        sonuc = orijinal.copy()
        cv2.rectangle(sonuc, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
        return {
            'orijinal': orijinal,
            'gri': gri,
            'kenarlar': kenarlar,
            'sonuc': sonuc,
            'plaka': plaka_bolgesi,
            'koordinatlar': (x, y, w, h)
        }
    
    return None

def gorsellestir(sonuclar):
    """
    İşlem adımlarını görselleştirir
    """
    if sonuclar is None:
        print("Plaka tespit edilemedi!")
        return
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(sonuclar['orijinal'], cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Gri tonlama
    plt.subplot(2, 3, 2)
    plt.imshow(sonuclar['gri'], cmap='gray')
    plt.title('Gri Tonlama')
    plt.axis('off')
    
    # Kenar tespiti
    plt.subplot(2, 3, 3)
    plt.imshow(sonuclar['kenarlar'], cmap='gray')
    plt.title('Kenar Tespiti (Canny)')
    plt.axis('off')
    
    # Tespit edilen plaka
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(sonuclar['sonuc'], cv2.COLOR_BGR2RGB))
    plt.title('Plaka Tespiti')
    plt.axis('off')
    
    # Plaka bölgesi
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(sonuclar['plaka'], cv2.COLOR_BGR2RGB))
    plt.title('Çıkarılan Plaka')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# KULLANIM ÖRNEĞİ
if __name__ == "__main__":
    # Görüntü yolunu buraya yazın
    goruntu_yolu = "rsm.jpg"
    
    print("Plaka tanıma sistemi başlatılıyor...")
    print("\nGörüntü İşleme Adımları:")
    print("1. Gri tonlamaya çevirme")
    print("2. Gürültü azaltma (Gaussian Blur)")
    print("3. Kenar tespiti (Canny)")
    print("4. Morfolojik işlemler (Kapama)")
    print("5. Genişletme işlemi")
    print("6. Kontur bulma")
    print("7. Plaka adaylarını filtreleme")
    print("8. En uygun plakayı seçme\n")
    
    sonuclar = plaka_tespit(goruntu_yolu)
    
    if sonuclar:
        print("✓ Plaka başarıyla tespit edildi!")
        x, y, w, h = sonuclar['koordinatlar']
        print(f"Koordinatlar: x={x}, y={y}, genişlik={w}, yükseklik={h}")
        gorsellestir(sonuclar)
    else:
        print("✗ Plaka tespit edilemedi!")