import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

class AdvancedObjectTracker:
    def __init__(self):
        """
        Gelişmiş Nesne Takip Sistemi başlatıcı
        Bu sınıf renk, hareket ve el takibi yapabilir
        """
        
        # Kamera bağlantısını başlat
        self.cap = cv2.VideoCapture(0)
        
        # Takip edilebilecek renklerin HSV aralıkları
        # HSV: Hue (renk tonu), Saturation (doygunluk), Value (parlaklık)
        self.color_ranges = {
            "Kirmizi": [([0, 150, 50], [10, 255, 255]), ([170, 150, 50], [180, 255, 255])],  # Kırmızı iki aralıkta
            "Yesil": [([40, 50, 50], [80, 255, 255])],    # Yeşil
            "Mavi": [([100, 150, 50], [140, 255, 255])],  # Mavi
            "Sari": [([20, 100, 100], [30, 255, 255])],   # Sarı
            "Turuncu": [([10, 100, 100], [20, 255, 255])], # Turuncu
            "Pembe": [([140, 50, 50], [170, 255, 255])]   # Pembe
        }
        
        # Şu anda takip edilen renk (varsayılan: Mavi)
        self.tracked_color = "Mavi"
        
        # Hareket takibi için arka plan çıkarıcı
        # MOG2: Mixture of Gaussians - hareketli nesneleri tespit eder
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25)
        
        # Hareket geçmişini tutmak için deque (çift uçlu kuyruk)
        # Son 20 pozisyonu saklar
        self.motion_history = deque(maxlen=20)
        
        # El tespiti için cascade classifier (yüz tanımaya benzer)
        self.hand_cascade = None
        
        # Olası cascade dosya yolları
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_hand.xml',  # OpenCV'nin el cascade'i
            cv2.data.haarcascades + 'haarcascade_palm.xml',  # OpenCV'nin avuç içi cascade'i
            'hand_cascade.xml'  # Eğer indirdiysen
        ]
        
        # Cascade dosyasını yükle
        for path in cascade_paths:
            try:
                cascade = cv2.CascadeClassifier(path)
                if not cascade.empty():  # Boş değilse yüklendi
                    self.hand_cascade = cascade
                    print(f"El cascade yüklendi: {path}")
                    break
            except:
                continue  # Hata olursa diğer yolu dene
        
        if self.hand_cascade is None:
            print("El cascade yüklenemedi, alternatif yöntem kullanılacak.")
        
        # Kullanıcı arayüzü için değişkenler
        self.selected_roi = None  # Seçilen bölge (Region of Interest)
        self.tracking_mode = "color"  # Takip modu: color, motion, hand
        self.show_info = True  # Bilgileri göster/gizle
    
    def get_color_mask(self, hsv_frame, color_name):
        """
        Belirtilen renk için maske oluşturur
        Maske: Beyaz pikseller renk aralığında, siyahlar değil
        """
        masks = []  # Maske listesi
        
        if color_name in self.color_ranges:
            # Renk için tüm aralıkları işle
            for lower, upper in self.color_ranges[color_name]:
                lower_np = np.array(lower)  # Alt sınırı numpy array'e çevir
                upper_np = np.array(upper)  # Üst sınırı numpy array'e çevir
                mask = cv2.inRange(hsv_frame, lower_np, upper_np)  # Renk aralığında maske oluştur
                masks.append(mask)  # Listeye ekle
        
        if masks:
            # Tüm maskeleri birleştir (OR işlemi)
            combined_mask = masks[0]
            for mask in masks[1:]:
                combined_mask = cv2.bitwise_or(combined_mask, mask)
            
            # Gürültü temizleme işlemleri
            kernel = np.ones((5, 5), np.uint8)  # 5x5'lik kernel (yapısal eleman)
            
            # Açma işlemi: Önce erode sonra dilate (küçük gürültüleri temizler)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            # Kapama işlemi: Önce dilate sonra erode (küçük delikleri kapatır)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            # Genişletme: Nesneleri büyütür (kesintileri birleştirir)
            combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)
            
            return combined_mask
        
        return None  # Maske oluşturulamadı
    
    def detect_hand(self, frame, gray_frame):
        """
        El tespiti yapar - iki yöntem:
        1. Cascade classifier kullanarak
        2. Renk bazlı (deri rengi) tespit
        """
        hands = []  # Bulunan ellerin listesi
        
        # 1. YÖNTEM: Cascade classifier ile el tespiti
        if self.hand_cascade is not None:
            try:
                # Cascade ile el tespiti (yüz tanımaya benzer)
                detected_hands = self.hand_cascade.detectMultiScale(
                    gray_frame,          # Gri tonlu görüntü
                    scaleFactor=1.1,     # Her ölçekte %10 büyütme
                    minNeighbors=5,      # Minimum komşu sayısı
                    minSize=(50, 50)     # Minimum el boyutu
                )
                
                # Tespit edilen her el için
                for (x, y, w, h) in detected_hands:
                    # El bölgesini (ROI) al
                    hand_roi = frame[y:y+h, x:x+w]
                    
                    # Deri rengi tespiti için HSV'ye çevir
                    hsv_roi = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2HSV)
                    skin_lower = np.array([0, 30, 60])   # Deri rengi alt sınır
                    skin_upper = np.array([20, 150, 255]) # Deri rengi üst sınır
                    skin_mask = cv2.inRange(hsv_roi, skin_lower, skin_upper)  # Deri maskesi
                    
                    # El şekli kontrolü: Deri oranı
                    skin_ratio = np.sum(skin_mask > 0) / (w * h)  # Deri pikselleri / Toplam piksel
                    
                    if skin_ratio > 0.3:  # %30'dan fazla deri rengi varsa (el olabilir)
                        hands.append((x, y, w, h, skin_ratio))  # Listeye ekle
            except:
                pass  # Hata olursa ikinci yönteme geç
        
        # 2. YÖNTEM: Renk bazlı el tespiti (cascade yoksa veya çalışmazsa)
        if not hands:  # Eğer cascade ile el bulunamadıysa
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Deri rengi aralığı
            skin_lower = np.array([0, 30, 60])
            skin_upper = np.array([20, 150, 255])
            skin_mask = cv2.inRange(hsv_frame, skin_lower, skin_upper)  # Tüm görüntüde deri maskesi
            
            # Morfolojik işlemlerle maskeyi iyileştir
            kernel = np.ones((5, 5), np.uint8)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)   # Gürültü temizle
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)  # Delikleri kapat
            skin_mask = cv2.dilate(skin_mask, kernel, iterations=2)           # Genişlet
            
            # Konturları bul (birleşik beyaz bölgeler)
            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Her kontur için
            for contour in contours:
                area = cv2.contourArea(contour)  # Kontur alanı
                if area > 2000:  # 2000 pikselden büyükse (el olabilir)
                    x, y, w, h = cv2.boundingRect(contour)  # Sınırlayıcı kutu
                    
                    # En-boy oranı kontrolü (eller genelde kareye yakındır)
                    aspect_ratio = w / float(h)
                    if 0.5 < aspect_ratio < 2.0:  # El benzeri oran
                        hands.append((x, y, w, h, 0.5))  # Varsayılan güven değeri: 0.5
        
        return hands  # Bulunan elleri döndür
    
    def detect_clothing_color(self, frame, x, y, w, h):
        """
        Elin altındaki bölgeden kıyafet rengini tespit eder
        """
        # Üst bölge (göğüs/kıyafet bölgesi) - elin alt yarısı
        clothing_roi = frame[max(0, y + h//2):y + h, x:x + w]
        
        if clothing_roi.size == 0:  # Bölge boşsa
            return "Belirlenemedi"
        
        # HSV'ye çevir
        hsv_roi = cv2.cvtColor(clothing_roi, cv2.COLOR_BGR2HSV)
        
        # Hue (renk tonu) histogramını hesapla
        # 180 bin (0-179 derece) hue değeri için
        hist_h = cv2.calcHist([hsv_roi], [0], None, [180], [0, 180])
        
        # En çok görülen hue değerini bul (en yüksek histogram değeri)
        dominant_hue = np.argmax(hist_h)
        
        # Hue değerine göre renk ismi belirle
        color_name = "Belirlenemedi"
        
        # Hue değerleri ve karşılık gelen renkler:
        if 0 <= dominant_hue < 10 or 170 <= dominant_hue < 180:
            color_name = "Kirmizi"
        elif 10 <= dominant_hue < 25:
            color_name = "Turuncu"
        elif 25 <= dominant_hue < 35:
            color_name = "Sari"
        elif 35 <= dominant_hue < 85:
            color_name = "Yesil"
        elif 85 <= dominant_hue < 130:
            color_name = "Mavi"
        elif 130 <= dominant_hue < 170:
            color_name = "Pembe"
        
        return color_name
    
    def track_by_color(self, frame, hsv_frame):
        """
        Renk bazlı takip yapar
        """
        # Seçili renk için maske oluştur
        mask = self.get_color_mask(hsv_frame, self.tracked_color)
        
        if mask is None:  # Maske oluşturulamadıysa
            return None
        
        # Maskedeki konturları bul (birleşik beyaz bölgeler)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük konturu bul (en büyük renkli nesne)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Minimum alan kontrolü (küçük gürültüleri filtrele)
            if cv2.contourArea(largest_contour) > 500:
                # Sınırlayıcı kutuyu al (bounding box)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # Merkez noktasını hesapla
                center_x = x + w // 2
                center_y = y + h // 2
                
                # Hareket geçmişine ekle
                self.motion_history.append((center_x, center_y))
                
                # Takip bilgilerini döndür
                return {
                    'bbox': (x, y, w, h),           # Sınırlayıcı kutu
                    'center': (center_x, center_y), # Merkez noktası
                    'area': cv2.contourArea(largest_contour),  # Alan
                    'color': self.tracked_color,    # Takip edilen renk
                    'mask': mask                    # Renk maskesi
                }
        
        return None  # Takip edilecek nesne bulunamadı
    
    def track_by_motion(self, frame, gray_frame):
        """
        Hareket bazlı takip yapar
        Arka plan çıkarımı ile hareketli nesneleri tespit eder
        """
        # Hareket maskesi oluştur (arka plan çıkarımı)
        fgmask = self.bg_subtractor.apply(gray_frame)  # Ön plan maskesi
        
        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)   # Küçük gürültüler
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)  # Küçük delikler
        
        # Konturları bul
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük hareket bölgesini bul
            largest_contour = max(contours, key=cv2.contourArea)
            
            if cv2.contourArea(largest_contour) > 1000:  # 1000 pikselden büyükse
                x, y, w, h = cv2.boundingRect(largest_contour)
                center_x = x + w // 2
                center_y = y + h // 2
                
                self.motion_history.append((center_x, center_y))  # Geçmişe ekle
                
                return {
                    'bbox': (x, y, w, h),
                    'center': (center_x, center_y),
                    'area': cv2.contourArea(largest_contour),
                    'type': 'hareket',
                    'mask': fgmask
                }
        
        return None  # Hareket yok
    
    def draw_tracking_info(self, frame, track_info):
        """
        Takip bilgilerini görüntü üzerine çizer
        """
        if track_info is None:  # Takip bilgisi yoksa
            return frame
        
        x, y, w, h = track_info['bbox']  # Sınırlayıcı kutu koordinatları
        center_x, center_y = track_info['center']  # Merkez noktası
        
        # 1. Çerçeve çiz (yeşil dikdörtgen)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # 2. Merkez noktası çiz (kırmızı daire)
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)  # -1: içi dolu
        
        # 3. Bilgi yazıları (sol üst köşe)
        info_y = 30  # Başlangıç Y koordinatı
        
        # Takip modu
        cv2.putText(frame, f"MOD: {self.tracking_mode.upper()}", (10, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)  # Turkuaz renk
        
        # Renk bilgisi (renk modunda)
        if 'color' in track_info:
            cv2.putText(frame, f"RENK: {track_info['color']}", (10, info_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Koordinatlar
        cv2.putText(frame, f"X:{center_x}, Y:{center_y}", (10, info_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Alan bilgisi
        cv2.putText(frame, f"ALAN: {track_info['area']:.0f}", (10, info_y + 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # 4. Hareket yolu çiz (geçmiş pozisyonları birleştir)
        if len(self.motion_history) > 1:
            for i in range(1, len(self.motion_history)):
                # İki nokta arasına çizgi çiz
                cv2.line(frame, self.motion_history[i-1], self.motion_history[i],
                        (0, 255, 255), 2)  # Sarı çizgi
        
        return frame  # Çizilmiş görüntüyü döndür
    
    def draw_color_palette(self, frame):
        """
        Renk paletini görüntünün üstüne çizer
        Kullanıcının renk seçimini gösterir
        """
        palette_height = 50  # Palet yüksekliği
        palette_width = frame.shape[1]  # Görüntü genişliği kadar
        palette = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)  # Siyah palet
        
        num_colors = len(self.color_ranges)  # Renk sayısı
        color_width = palette_width // num_colors  # Her renk için genişlik
        
        # Her renk için
        for i, (color_name, ranges) in enumerate(self.color_ranges.items()):
            x_start = i * color_width  # Başlangıç X
            x_end = (i + 1) * color_width  # Bitiş X
            
            # Renk ismine göre BGR değeri belirle
            if color_name == "Kirmizi":
                color = (0, 0, 255)  # BGR: Kırmızı
            elif color_name == "Yesil":
                color = (0, 255, 0)  # BGR: Yeşil
            elif color_name == "Mavi":
                color = (255, 0, 0)  # BGR: Mavi
            elif color_name == "Sari":
                color = (0, 255, 255)  # BGR: Sarı
            elif color_name == "Turuncu":
                color = (0, 165, 255)  # BGR: Turuncu
            elif color_name == "Pembe":
                color = (255, 0, 255)  # BGR: Pembe
            else:
                color = (255, 255, 255)  # BGR: Beyaz
            
            # Renk çubuğunu çiz (dikdörtgen doldur)
            cv2.rectangle(palette, (x_start, 0), (x_end, palette_height), color, -1)  # -1: içi dolu
            
            # Seçili renk için beyaz çerçeve
            if color_name == self.tracked_color:
                cv2.rectangle(palette, (x_start, 0), (x_end, palette_height), (255, 255, 255), 3)
            
            # Renk adını yaz (ortala)
            text_size = cv2.getTextSize(color_name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            text_x = x_start + (color_width - text_size[0]) // 2  # Ortala
            cv2.putText(palette, color_name, (text_x, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)  # Siyah yazı
        
        # Palette'yi frame'in üstüne kopyala
        frame[:palette_height, :] = palette
        
        return frame
    
    def run(self):
        """
        Ana takip döngüsü
        """
        print("="*60)
        print("NESNE TAKİP SİSTEMİ")
        print("="*60)
        print("KOMUTLAR:")
        print("  SPACE: Mod değiştir (renk/hareket/el)")
        print("  1-6: Renk seç (1:Kırmızı, 2:Yeşil, 3:Mavi, 4:Sarı, 5:Turuncu, 6:Pembe)")
        print("  i: Bilgileri aç/kapat")
        print("  s: Ekran görüntüsü al")
        print("  q: Çıkış")
        print("="*60)
        
        screenshot_count = 0  # Ekran görüntüsü sayacı
        
        while True:
            # Kameradan frame al
            ret, frame = self.cap.read()
            if not ret:  # Frame alınamadıysa
                break
            
            # Aynalı görüntü (kamerada doğal görünsün diye)
            frame = cv2.flip(frame, 1)
            original_frame = frame.copy()  # Orijinali sakla (screenshot için)
            
            # Gri ton ve HSV dönüşümleri
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Gri ton
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)    # HSV renk uzayı
            
            track_info = None  # Takip bilgisi
            
            # MODA GÖRE TAKİP
            if self.tracking_mode == "color":
                # Renk bazlı takip
                track_info = self.track_by_color(frame, hsv)
                
            elif self.tracking_mode == "motion":
                # Hareket bazlı takip
                track_info = self.track_by_motion(frame, gray)
                
            elif self.tracking_mode == "hand":
                # El tespiti
                hands = self.detect_hand(frame, gray)
                
                if hands:
                    # En yüksek güvenilirliğe sahip eli seç
                    x, y, w, h, confidence = max(hands, key=lambda h: h[4])
                    center_x = x + w // 2
                    center_y = y + h // 2
                    
                    self.motion_history.append((center_x, center_y))  # Geçmişe ekle
                    
                    # Kıyafet rengini tespit et
                    clothing_color = self.detect_clothing_color(frame, x, y, w, h)
                    
                    # Takip bilgilerini hazırla
                    track_info = {
                        'bbox': (x, y, w, h),
                        'center': (center_x, center_y),
                        'area': w * h,
                        'type': 'el',
                        'confidence': confidence,
                        'clothing_color': clothing_color
                    }
                    
                    # El için özel çizimler
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)  # Mavi çerçeve
                    cv2.putText(frame, f"EL ({confidence:.2f})", (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)  # Mavi yazı
                    
                    # Kıyafet rengi bilgisini yaz
                    if clothing_color != "Belirlenemedi":
                        cv2.putText(frame, f"Kiyafet: {clothing_color}", (x, y+h+20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)  # Turkuaz yazı
            
            # Takip bilgilerini çiz
            if track_info:
                frame = self.draw_tracking_info(frame, track_info)
            
            # Renk paletini çiz
            frame = self.draw_color_palette(frame)
            
            # Mod bilgisini sağ üste yaz
            cv2.putText(frame, f"MOD: {self.tracking_mode.upper()}", 
                       (frame.shape[1] - 150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  # Sarı yazı
            
            # FPS bilgisi (basit)
            cv2.putText(frame, "FPS: Cam", (frame.shape[1] - 150, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)  # Yeşil yazı
            
            # Ana pencereyi göster
            cv2.imshow('Gelişmiş Nesne Takip Sistemi', frame)
            
            # Maske penceresini göster (varsa)
            if track_info and 'mask' in track_info:
                cv2.imshow('Maske Görünümü', track_info['mask'])
            
            # TUŞ KONTROLLERİ
            key = cv2.waitKey(1) & 0xFF  # Tuş basımını oku
            
            if key == ord('q'):  # q: Çıkış
                break
            elif key == ord(' '):  # Space: Mod değiştir
                modes = ["color", "motion", "hand"]  # Mevcut modlar
                current_idx = modes.index(self.tracking_mode)  # Mevcut mod index'i
                self.tracking_mode = modes[(current_idx + 1) % len(modes)]  # Sonraki mod
                self.motion_history.clear()  # Hareket geçmişini temizle
                print(f"Mod değiştirildi: {self.tracking_mode}")
            elif key == ord('i'):  # i: Bilgileri aç/kapat
                self.show_info = not self.show_info
            elif key == ord('s'):  # s: Ekran görüntüsü al
                screenshot_count += 1
                filename = f"screenshot_{screenshot_count}.jpg"
                cv2.imwrite(filename, original_frame)  # Orijinal frame'i kaydet
                print(f"Ekran görüntüsü kaydedildi: {filename}")
            elif ord('1') <= key <= ord('6'):  # 1-6: Renk seç
                color_keys = list(self.color_ranges.keys())  # Renk listesi
                color_index = key - ord('1')  # Tuş index'i (0-5)
                if color_index < len(color_keys):
                    self.tracked_color = color_keys[color_index]  # Renk seç
                    print(f"Takip edilen renk: {self.tracked_color}")
        
        # Temizlik
        self.cap.release()  # Kamera serbest bırak
        cv2.destroyAllWindows()  # Pencereleri kapat
        
    def analyze_colors(self, image_path):
        """
        Görüntü dosyasındaki renkleri analiz eder
        Histogram ve renk dağılımını gösterir
        """
        # Görüntüyü yükle
        image = cv2.imread(image_path)
        if image is None:  # Yüklenemediyse
            print("Görüntü yüklenemedi!")
            return
        
        # HSV'ye çevir
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 2x3'lik grafik oluştur
        plt.figure(figsize=(15, 10))
        
        # 1. Orijinal görüntü
        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # BGR -> RGB çevir
        plt.title('Orijinal Görüntü')
        plt.axis('off')  # Eksenleri kapat
        
        # 2. Hue kanalı (renk tonu)
        plt.subplot(2, 3, 2)
        plt.imshow(hsv[:,:,0], cmap='hsv')  # HSV colormap ile göster
        plt.title('Hue (Renk Tonu)')
        plt.colorbar()  # Renk barı ekle
        
        # 3. Saturation kanalı (doygunluk)
        plt.subplot(2, 3, 3)
        plt.imshow(hsv[:,:,1], cmap='gray')  # Gri ton olarak göster
        plt.title('Saturation (Doygunluk)')
        plt.colorbar()
        
        # 4. Value kanalı (parlaklık)
        plt.subplot(2, 3, 4)
        plt.imshow(hsv[:,:,2], cmap='gray')
        plt.title('Value (Parlaklık)')
        plt.colorbar()
        
        # 5. Tespit edilen renkler
        mask_display = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
        
        colors_found = []  # Bulunan renkler ve oranları
        
        # Her renk için
        for i, (color_name, ranges) in enumerate(self.color_ranges.items()):
            mask = None
            # Renk aralıkları için maske oluştur
            for lower, upper in ranges:
                lower_np = np.array(lower)
                upper_np = np.array(upper)
                color_mask = cv2.inRange(hsv, lower_np, upper_np)
                
                if mask is None:
                    mask = color_mask
                else:
                    mask = cv2.bitwise_or(mask, color_mask)  # OR işlemi
            
            if mask is not None:
                # Renk ataması
                if color_name == "Kirmizi":
                    display_color = (0, 0, 255)  # BGR: Kırmızı
                elif color_name == "Yesil":
                    display_color = (0, 255, 0)  # BGR: Yeşil
                elif color_name == "Mavi":
                    display_color = (255, 0, 0)  # BGR: Mavi
                elif color_name == "Sari":
                    display_color = (0, 255, 255)  # BGR: Sarı
                elif color_name == "Turuncu":
                    display_color = (0, 165, 255)  # BGR: Turuncu
                elif color_name == "Pembe":
                    display_color = (255, 0, 255)  # BGR: Pembe
                else:
                    display_color = (255, 255, 255)  # BGR: Beyaz
                
                # Maskeyi renklendir
                mask_display[mask > 0] = display_color
                
                # Renk oranını hesapla
                color_ratio = np.sum(mask > 0) / (image.shape[0] * image.shape[1])
                if color_ratio > 0.01:  # %1'den fazla ise listeye ekle
                    colors_found.append((color_name, color_ratio))
        
        # Renk maskesi görüntüsü
        plt.subplot(2, 3, 5)
        plt.imshow(mask_display)
        plt.title('Tespit Edilen Renkler')
        plt.axis('off')
        
        # 6. Renk dağılımı grafiği
        plt.subplot(2, 3, 6)
        if colors_found:  # Renk bulunduysa
            colors, ratios = zip(*colors_found)  # Renk isimleri ve oranları ayır
            # Çubuk grafik çiz
            plt.bar(colors, ratios, color=['red', 'green', 'blue', 'yellow', 'orange', 'pink'])
            plt.title('Renk Dağılımı')
            plt.ylabel('Oran')  # Y ekseni etiketi
            plt.xticks(rotation=45)  # X etiketlerini 45 derece döndür
        
        plt.tight_layout()  # Grafikleri düzenle
        plt.show()  # Göster
        
        # Konsola renk analizi sonuçlarını yazdır
        print("\nRENK ANALİZİ SONUÇLARI:")
        for color_name, ratio in colors_found:
            print(f"  {color_name}: %{ratio*100:.1f}")  # Yüzde olarak göster

# BASİT RENK TAKİP SİSTEMİ (Alternatif)
def simple_color_tracker():
    """
    Basit renk takip sistemi
    Sadece renk takibi yapar, daha az karmaşık
    """
    cap = cv2.VideoCapture(0)  # Kamera
    
    # Renk aralıkları (daha basit)
    color_ranges = {
        "mavi": ([100, 150, 0], [140, 255, 255]),
        "kirmizi": ([0, 150, 50], [10, 255, 255]),
        "yesil": ([40, 50, 50], [80, 255, 255]),
        "sari": ([20, 100, 100], [30, 255, 255])
    }
    
    current_color = "mavi"  # Varsayılan renk
    
    print("BASİT RENK TAKİP SİSTEMİ")
    print("SPACE: Renk değiştir")
    print("1: Mavi, 2: Kırmızı, 3: Yeşil, 4: Sarı")
    print("q: Çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)  # Ayna efekti
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  # HSV'ye çevir
        
        # Seçili renk için maske
        lower, upper = color_ranges[current_color]
        lower_np = np.array(lower)
        upper_np = np.array(upper)
        
        mask = cv2.inRange(hsv, lower_np, upper_np)  # Renk maskesi
        
        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)   # Aşındırma
        mask = cv2.dilate(mask, kernel, iterations=2)  # Genişletme
        
        # Konturları bul
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük kontur
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 500:  # 500 pikselden büyükse
                x, y, w, h = cv2.boundingRect(largest)  # Sınırlayıcı kutu
                
                # Çerçeve çiz
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Merkez noktası
                center_x = x + w // 2
                center_y = y + h // 2
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # Bilgi yaz
                cv2.putText(frame, f"RENK: {current_color.upper()}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"X:{center_x}, Y:{center_y}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Pencereyi göster
        cv2.imshow('Basit Renk Takip', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):  # Çıkış
            break
        elif key == ord(' '):  # Space: Renk değiştir
            colors = list(color_ranges.keys())
            current_idx = colors.index(current_color)
            current_color = colors[(current_idx + 1) % len(colors)]
        elif ord('1') <= key <= ord('4'):  # 1-4: Renk seç
            idx = key - ord('1')
            colors = list(color_ranges.keys())
            if idx < len(colors):
                current_color = colors[idx]
    
    cap.release()
    cv2.destroyAllWindows()

def hand_tracker_simple():
    """
    Basit el takip sistemi
    Sadece deri rengine göre el takibi
    """
    cap = cv2.VideoCapture(0)
    
    print("BASİT EL TAKİP SİSTEMİ")
    print("Deri rengini takip eder")
    print("q: Çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Deri rengi aralığı (daha geniş)
        lower_skin = np.array([0, 30, 60])
        upper_skin = np.array([20, 150, 255])
        
        mask = cv2.inRange(hsv, lower_skin, upper_skin)  # Deri maskesi
        
        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # Konturlar
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük kontur (el)
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            
            if area > 2000:  # El boyutu (2000 piksel)
                x, y, w, h = cv2.boundingRect(largest)
                
                # El çerçevesi
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "EL", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Kıyafet rengi tespiti (elin altındaki bölge)
                clothing_roi = frame[y+h//2:y+h, x:x+w]
                if clothing_roi.size > 0:
                    hsv_clothing = cv2.cvtColor(clothing_roi, cv2.COLOR_BGR2HSV)
                    
                    # Hue histogramı
                    hist_h = cv2.calcHist([hsv_clothing], [0], None, [180], [0, 180])
                    dominant_hue = np.argmax(hist_h)  # En baskın hue
                    
                    # Renk ismi belirle
                    color_name = "Belirlenemedi"
                    if 0 <= dominant_hue < 10 or 170 <= dominant_hue < 180:
                        color_name = "Kirmizi"
                    elif 10 <= dominant_hue < 25:
                        color_name = "Turuncu"
                    elif 25 <= dominant_hue < 35:
                        color_name = "Sari"
                    elif 35 <= dominant_hue < 85:
                        color_name = "Yesil"
                    elif 85 <= dominant_hue < 130:
                        color_name = "Mavi"
                    elif 130 <= dominant_hue < 170:
                        color_name = "Pembe"
                    
                    # Kıyafet rengini yaz
                    cv2.putText(frame, f"Kiyafet: {color_name}", (x, y+h+20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Görüntüleri göster
        cv2.imshow('El Takip', frame)          # Orijinal + işaretlemeler
        cv2.imshow('Deri Maskesi', mask)       # Deri maskesi
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# ANA PROGRAM
if __name__ == "__main__":
    """
    Program başlangıcı
    Kullanıcıya seçenek sunar
    """
    print("NESNE TAKİP SİSTEMİ")
    print("="*40)
    print("1. Gelişmiş Takip Sistemi (3 mod)")
    print("2. Basit Renk Takip Sistemi")
    print("3. Basit El Takip Sistemi")
    print("4. Renk Analizi (görüntüden)")
    
    choice = input("\nSeçiminiz (1-4): ")
    
    if choice == "1":
        # Gelişmiş sistem
        tracker = AdvancedObjectTracker()
        tracker.run()
    elif choice == "2":
        # Basit renk takip
        simple_color_tracker()
    elif choice == "3":
        # Basit el takip
        hand_tracker_simple()
    elif choice == "4":
        # Renk analizi
        image_path = input("Analiz edilecek görüntü dosyası: ")
        tracker = AdvancedObjectTracker()
        tracker.analyze_colors(image_path)
    else:
        print("Geçersiz seçim!")