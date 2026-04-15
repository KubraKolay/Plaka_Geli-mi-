import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import pandas as pd
import colorsys

class ColorDetectionSystem:
    def __init__(self):
        """
        Renk Tanıma ve Analiz Sistemi
        
        Özellikler:
        1. Gerçek zamanlı renk tespiti
        2. Renk paleti oluşturma
        3. Renk analizi ve istatistikler
        4. Renk filtresi uygulama
        5. Renk tabanlı nesne takibi
        """
        
        # Kamerayı başlat
        self.cap = cv2.VideoCapture(0)
        
        # TANIMLI RENKLER (HSV aralıkları)
        # HSV: Hue (0-179), Saturation (0-255), Value (0-255)
        self.defined_colors = {
            # KIRMIZI (2 aralık: 0-10 ve 170-179)
            "Kirmizi": [
                ([0, 150, 50], [10, 255, 255]),
                ([170, 150, 50], [179, 255, 255])
            ],
            # TURUNCU
            "Turuncu": [([10, 100, 100], [20, 255, 255])],
            # SARI
            "Sari": [([20, 100, 100], [30, 255, 255])],
            # YEŞİL
            "Yesil": [([35, 50, 50], [85, 255, 255])],
            # MAVİ
            "Mavi": [([85, 100, 50], [130, 255, 255])],
            # MOR
            "Mor": [([130, 50, 50], [160, 255, 255])],
            # PEMBE
            "Pembe": [([160, 50, 50], [170, 255, 255])],
            # BEYAZ (düşük doygunluk, yüksek parlaklık)
            "Beyaz": [([0, 0, 200], [179, 50, 255])],
            # SİYAH (düşük parlaklık)
            "Siyah": [([0, 0, 0], [179, 255, 50])],
            # GRI (düşük doygunluk)
            "Gri": [([0, 0, 50], [179, 50, 200])],
            # KAHVERENGİ
            "Kahverengi": [([10, 100, 20], [20, 255, 100])],
            # ALTIN SARISI
            "Altin": [([20, 100, 100], [30, 255, 200])],
            # GUMUS GRISI
            "Gumus": [([0, 0, 150], [179, 30, 220])]
        }
        
        # Renklerin BGR değerleri (görüntüleme için)
        self.color_bgr = {
            "Kirmizi": (0, 0, 255),
            "Turuncu": (0, 165, 255),
            "Sari": (0, 255, 255),
            "Yesil": (0, 255, 0),
            "Mavi": (255, 0, 0),
            "Mor": (128, 0, 128),
            "Pembe": (255, 0, 255),
            "Beyaz": (255, 255, 255),
            "Siyah": (0, 0, 0),
            "Gri": (128, 128, 128),
            "Kahverengi": (42, 42, 165),
            "Altin": (0, 215, 255),
            "Gumus": (192, 192, 192)
        }
        
        # Renk grupları (benzer renkler)
        self.color_groups = {
            "Sicak Renkler": ["Kirmizi", "Turuncu", "Sari", "Altin"],
            "Soguk Renkler": ["Mavi", "Yesil", "Mor", "Gri"],
            "Pastel Renkler": ["Pembe", "Beyaz", "Gumus"],
            "Notal Renkler": ["Siyah", "Beyaz", "Gri", "Kahverengi"]
        }
        
        # Sistem modları
        self.modes = {
            "realtime": "Gerçek Zamanlı Tespit",
            "palette": "Renk Paleti Oluşturucu",
            "analysis": "Renk Analizi",
            "filter": "Renk Filtresi",
            "tracking": "Renk Takibi"
        }
        self.current_mode = "realtime"
        
        # İstatistikler
        self.color_history = []
        self.max_history = 100
        
        # Takip için
        self.track_color = "Mavi"
        self.track_history = []
        
        # UI ayarları
        self.show_grid = False
        self.show_info = True
        self.show_histogram = False
        self.auto_detect = True
        
        print("="*60)
        print("RENK TANIMA SİSTEMİ")
        print("="*60)
        print(f"Tanımlı Renk Sayısı: {len(self.defined_colors)}")
        print(f"Renk Grupları: {len(self.color_groups)}")
        print("\nKOMUTLAR:")
        print("  SPACE: Mod değiştir")
        print("  1-9: Renk seç (takip modunda)")
        print("  g: Izgara aç/kapat")
        print("  i: Bilgi paneli aç/kapat")
        print("  h: Histogram aç/kapat")
        print("  a: Otomatik tespit aç/kapat")
        print("  s: Ekran görüntüsü al")
        print("  p: Renk paleti kaydet")
        print("  r: Renk raporu oluştur")
        print("  q: Çıkış")
        print("="*60)
    
    def get_color_mask(self, hsv_frame, color_name):
        """
        Belirtilen renk için maske oluşturur
        """
        if color_name not in self.defined_colors:
            return None
        
        masks = []
        for lower, upper in self.defined_colors[color_name]:
            lower_np = np.array(lower, dtype=np.uint8)
            upper_np = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv_frame, lower_np, upper_np)
            masks.append(mask)
        
        if not masks:
            return None
        
        # Tüm maskeleri birleştir
        final_mask = masks[0]
        for mask in masks[1:]:
            final_mask = cv2.bitwise_or(final_mask, mask)
        
        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
        
        return final_mask
    
    def detect_all_colors(self, hsv_frame):
        """
        Tüm tanımlı renkleri tespit eder
        """
        color_masks = {}
        color_areas = {}
        
        for color_name in self.defined_colors:
            mask = self.get_color_mask(hsv_frame, color_name)
            if mask is not None:
                color_masks[color_name] = mask
                # Renk alanını hesapla (beyaz piksel sayısı)
                area = np.sum(mask == 255)
                color_areas[color_name] = area
        
        return color_masks, color_areas
    
    def get_dominant_color(self, color_areas, top_n=3):
        """
        En baskın renkleri belirler
        """
        # Alanları sırala
        sorted_colors = sorted(color_areas.items(), key=lambda x: x[1], reverse=True)
        
        # İlk top_n renk
        dominant = []
        for color_name, area in sorted_colors[:top_n]:
            if area > 100:  # Minimum alan eşiği
                percentage = (area / (640 * 480)) * 100  % olarak
                if percentage > 0.1:  %0.1'den fazla ise
                    dominant.append((color_name, percentage))
        
        return dominant
    
    def rgb_to_hex(self, r, g, b):
        """
        RGB'den HEX renk koduna dönüştürür
        """
        return "#{:02x}{:02x}{:02x}".format(r, g, b)
    
    def get_color_info(self, bgr_color):
        """
        Renk için detaylı bilgi verir
        """
        b, g, r = bgr_color
        
        # RGB
        rgb = (r, g, b)
        
        # HEX
        hex_code = self.rgb_to_hex(r, g, b)
        
        # HSV
        hsv_color = colorsys.rgb_to_hsv(r/255, g/255, b/255)
        hsv = (hsv_color[0]*179, hsv_color[1]*255, hsv_color[2]*255)
        
        # HSL
        hsl_color = colorsys.rgb_to_hls(r/255, g/255, b/255)
        hsl = (hsl_color[0]*179, hsl_color[2]*100, hsl_color[1]*100)
        
        # CMYK (yaklaşık)
        if r == 0 and g == 0 and b == 0:
            cmyk = (0, 0, 0, 100)
        else:
            c = 1 - (r / 255)
            m = 1 - (g / 255)
            y = 1 - (b / 255)
            k = min(c, m, y)
            
            if k == 1:
                cmyk = (0, 0, 0, 100)
            else:
                c = (c - k) / (1 - k) * 100
                m = (m - k) / (1 - k) * 100
                y = (y - k) / (1 - k) * 100
                k = k * 100
                cmyk = (c, m, y, k)
        
        return {
            "RGB": rgb,
            "HEX": hex_code,
            "HSV": hsv,
            "HSL": hsl,
            "CMYK": cmyk
        }
    
    def create_color_palette(self, frame, top_colors=8):
        """
        Görüntüden renk paleti oluşturur
        """
        # Görüntüyü küçült (hız için)
        small = cv2.resize(frame, (100, 100), interpolation=cv2.INTER_AREA)
        
        # Tüm pikselleri al
        pixels = small.reshape(-1, 3)
        
        # K-means ile renk kümeleri bul
        pixels = np.float32(pixels)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        k = top_colors
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Merkezleri BGR'den RGB'ye çevir ve sırala
        centers = np.uint8(centers)
        
        # Renkleri sırala (parlaklığa göre)
        brightness = []
        for center in centers:
            r, g, b = center[2], center[1], center[0]
            bright = 0.299 * r + 0.587 * g + 0.114 * b
            brightness.append(bright)
        
        sorted_indices = np.argsort(brightness)[::-1]  # Parlaktan koyuya
        palette = centers[sorted_indices]
        
        return palette
    
    def draw_color_palette_bar(self, frame, palette, x, y, width, height):
        """
        Renk paleti çubuğu çizer
        """
        if len(palette) == 0:
            return
        
        color_width = width // len(palette)
        
        for i, color in enumerate(palette):
            b, g, r = color
            x_start = x + i * color_width
            x_end = x + (i + 1) * color_width
            
            # Renk dikdörtgeni
            cv2.rectangle(frame, (x_start, y), (x_end, y + height), 
                         (int(b), int(g), int(r)), -1)
            
            # HEX kodu
            hex_code = self.rgb_to_hex(r, g, b)
            text_size = cv2.getTextSize(hex_code, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
            text_x = x_start + (color_width - text_size[0]) // 2
            
            # Yazı rengi (kontrast için)
            brightness = 0.299 * r + 0.587 * g + 0.114 * b
            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
            
            cv2.putText(frame, hex_code, (text_x, y + height - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
    
    def apply_color_filter(self, frame, color_name):
        """
        Sadece belirtilen rengi gösteren filtre uygular
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self.get_color_mask(hsv, color_name)
        
        if mask is None:
            return frame
        
        # Maskeyi uygula
        filtered = cv2.bitwise_and(frame, frame, mask=mask)
        return filtered
    
    def track_color_object(self, frame, color_name):
        """
        Belirtilen renkteki nesneyi takip eder
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self.get_color_mask(hsv, color_name)
        
        if mask is None:
            return frame, None
        
        # Konturları bul
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük konturu bul
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            
            if area > 100:  # Minimum alan
                x, y, w, h = cv2.boundingRect(largest)
                center_x = x + w // 2
                center_y = y + h // 2
                
                # Takip geçmişine ekle
                self.track_history.append((center_x, center_y))
                if len(self.track_history) > 50:
                    self.track_history.pop(0)
                
                # Çerçeve çiz
                cv2.rectangle(frame, (x, y), (x+w, y+h), 
                            self.color_bgr[color_name], 3)
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # Takip yolu
                if len(self.track_history) > 1:
                    for i in range(1, len(self.track_history)):
                        cv2.line(frame, self.track_history[i-1], 
                                self.track_history[i], (0, 255, 255), 2)
                
                return frame, (x, y, w, h, center_x, center_y)
        
        return frame, None
    
    def draw_color_info_panel(self, frame, dominant_colors, color_areas):
        """
        Renk bilgi panelini çizer
        """
        if not self.show_info:
            return
        
        panel_width = 350
        panel_height = 400
        margin = 20
        
        # Panel arka planı
        cv2.rectangle(frame, (margin, margin), 
                     (margin + panel_width, margin + panel_height),
                     (40, 40, 40), -1)
        cv2.rectangle(frame, (margin, margin), 
                     (margin + panel_width, margin + panel_height),
                     (255, 255, 255), 2)
        
        y_offset = margin + 40
        
        # Başlık
        cv2.putText(frame, "RENK ANALIZ PANELI", 
                   (margin + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_offset += 30
        
        # Mod bilgisi
        cv2.putText(frame, f"Mod: {self.modes[self.current_mode]}", 
                   (margin + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += 25
        
        # Baskın renkler
        cv2.putText(frame, "BASKIN RENKLER:", 
                   (margin + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 25
        
        for color_name, percentage in dominant_colors:
            color_display = self.color_bgr.get(color_name, (255, 255, 255))
            
            # Renk örneği
            cv2.rectangle(frame, (margin + 10, y_offset - 10),
                         (margin + 30, y_offset + 10), color_display, -1)
            cv2.rectangle(frame, (margin + 10, y_offset - 10),
                         (margin + 30, y_offset + 10), (255, 255, 255), 1)
            
            # Renk bilgisi
            info_text = f"{color_name}: %{percentage:.1f}"
            cv2.putText(frame, info_text, (margin + 40, y_offset + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset += 30
        
        y_offset += 10
        
        # Renk grupları
        cv2.putText(frame, "RENK GRUPLARI:", 
                   (margin + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 25
        
        group_y = y_offset
        for group_name, colors in list(self.color_groups.items())[:3]:  # İlk 3 grup
            # Grup adı
            cv2.putText(frame, f"{group_name}:", 
                       (margin + 10, group_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Grup renkleri
            color_x = margin + 120
            for color_name in colors[:4]:  # İlk 4 renk
                if color_name in self.color_bgr:
                    color = self.color_bgr[color_name]
                    cv2.circle(frame, (color_x, group_y - 5), 6, color, -1)
                    cv2.circle(frame, (color_x, group_y - 5), 6, (255, 255, 255), 1)
                    color_x += 20
            
            group_y += 20
        
        # İstatistikler
        stat_y = margin + panel_height - 100
        cv2.putText(frame, "ISTATISTIKLER:", 
                   (margin + 10, stat_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        stat_y += 25
        
        # Toplam renk alanı
        total_area = sum(color_areas.values())
        total_percentage = (total_area / (640 * 480)) * 100
        
        cv2.putText(frame, f"Toplam Renkli Alan: %{total_percentage:.1f}", 
                   (margin + 10, stat_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        stat_y += 20
        
        # Renk çeşitliliği
        color_variety = len([c for c in color_areas.values() if c > 100])
        cv2.putText(frame, f"Renk Cesitliligi: {color_variety}", 
                   (margin + 10, stat_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def draw_color_histogram(self, frame, color_areas):
        """
        Renk dağılım histogramını çizer
        """
        if not self.show_histogram:
            return frame
        
        hist_width = 300
        hist_height = 150
        hist_x = frame.shape[1] - hist_width - 20
        hist_y = 20
        
        # Histogram arka planı
        cv2.rectangle(frame, (hist_x, hist_y), 
                     (hist_x + hist_width, hist_y + hist_height),
                     (40, 40, 40), -1)
        cv2.rectangle(frame, (hist_x, hist_y), 
                     (hist_x + hist_width, hist_y + hist_height),
                     (255, 255, 255), 1)
        
        # Başlık
        cv2.putText(frame, "RENK DAGILIMI", 
                   (hist_x + 10, hist_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Alanları normalize et
        max_area = max(color_areas.values()) if color_areas else 1
        sorted_colors = sorted(color_areas.items(), key=lambda x: x[1], reverse=True)[:10]
        
        if not sorted_colors:
            return frame
        
        # Çubuk grafik çiz
        bar_width = hist_width // (len(sorted_colors) + 1)
        x_pos = hist_x + 20
        
        for i, (color_name, area) in enumerate(sorted_colors):
            if area > 0:
                # Çubuk yüksekliği
                bar_height = int((area / max_area) * (hist_height - 40))
                
                # Çubuk rengi
                bar_color = self.color_bgr.get(color_name, (255, 255, 255))
                
                # Çubuk çiz
                cv2.rectangle(frame, 
                            (x_pos, hist_y + hist_height - 20 - bar_height),
                            (x_pos + bar_width - 5, hist_y + hist_height - 20),
                            bar_color, -1)
                
                # Renk adı
                cv2.putText(frame, color_name[:3], 
                           (x_pos, hist_y + hist_height - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                
                x_pos += bar_width
        
        return frame
    
    def draw_color_grid(self, frame, color_masks):
        """
        Renk ızgarası çizer
        """
        if not self.show_grid or not color_masks:
            return frame
        
        grid_size = 50
        rows = frame.shape[0] // grid_size
        cols = frame.shape[1] // grid_size
        
        for row in range(rows):
            for col in range(cols):
                # Grid hücresinin merkezi
                center_x = col * grid_size + grid_size // 2
                center_y = row * grid_size + grid_size // 2
                
                # Bu noktadaki renkleri kontrol et
                cell_colors = []
                for color_name, mask in color_masks.items():
                    if 0 <= center_y < mask.shape[0] and 0 <= center_x < mask.shape[1]:
                        if mask[center_y, center_x] == 255:
                            cell_colors.append(color_name)
                
                # En baskın renk
                if cell_colors:
                    # En sık görülen renk
                    color_counter = Counter(cell_colors)
                    dominant_color = color_counter.most_common(1)[0][0]
                    
                    # Nokta çiz
                    color_bgr = self.color_bgr.get(dominant_color, (255, 255, 255))
                    cv2.circle(frame, (center_x, center_y), 3, color_bgr, -1)
        
        return frame
    
    def save_color_palette(self, palette, filename="color_palette.png"):
        """
        Renk paletini kaydeder
        """
        if len(palette) == 0:
            return
        
        # Palet görüntüsü oluştur
        palette_height = 100
        palette_width = len(palette) * 100
        palette_img = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)
        
        for i, color in enumerate(palette):
            b, g, r = color
            x_start = i * 100
            x_end = (i + 1) * 100
            palette_img[:, x_start:x_end] = [b, g, r]
            
            # HEX kodu
            hex_code = self.rgb_to_hex(r, g, b)
            cv2.putText(palette_img, hex_code, (x_start + 10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Kaydet
        cv2.imwrite(filename, palette_img)
        print(f"Renk paleti kaydedildi: {filename}")
        
        return palette_img
    
    def generate_color_report(self, color_areas, dominant_colors):
        """
        Renk analiz raporu oluşturur
        """
        print("\n" + "="*60)
        print("RENK ANALIZ RAPORU")
        print("="*60)
        
        # Toplam alan
        total_pixels = 640 * 480
        total_colored = sum(color_areas.values())
        colored_percentage = (total_colored / total_pixels) * 100
        
        print(f"\nGENEL ISTATISTIKLER:")
        print(f"  Toplam Piksel: {total_pixels:,}")
        print(f"  Renkli Alan: {total_colored:,} piksel")
        print(f"  Renk Oranı: %{colored_percentage:.1f}")
        
        # Renk çeşitliliği
        detected_colors = len([c for c in color_areas.values() if c > 0])
        print(f"  Tespit Edilen Renk: {detected_colors}")
        
        print(f"\nBASKIN RENKLER:")
        for color_name, percentage in dominant_colors:
            print(f"  {color_name}: %{percentage:.1f}")
        
        print(f"\nTUM RENKLER (alan sırasına göre):")
        sorted_colors = sorted(color_areas.items(), key=lambda x: x[1], reverse=True)
        for color_name, area in sorted_colors:
            if area > 0:
                percentage = (area / total_pixels) * 100
                if percentage > 0.01:  %0.01'den fazla ise
                    print(f"  {color_name:15s}: {area:8,} piksel (%{percentage:.2f})")
        
        print(f"\nRENK GRUPLARI ANALIZI:")
        for group_name, colors in self.color_groups.items():
            group_area = sum(color_areas.get(c, 0) for c in colors)
            group_percentage = (group_area / total_pixels) * 100 if total_pixels > 0 else 0
            
            if group_area > 0:
                print(f"  {group_name:20s}: %{group_percentage:.1f}")
        
        print("\n" + "="*60)
        
        # DataFrame oluştur
        report_data = []
        for color_name, area in sorted_colors:
            if area > 0:
                percentage = (area / total_pixels) * 100
                hex_code = self.rgb_to_hex(*reversed(self.color_bgr.get(color_name, (0, 0, 0))))
                report_data.append([color_name, area, f"{percentage:.2f}%", hex_code])
        
        df = pd.DataFrame(report_data, columns=["Renk", "Piksel Sayısı", "Oran", "HEX Kodu"])
        print(df.to_string(index=False))
        
        # CSV olarak kaydet
        df.to_csv("renk_analiz_raporu.csv", index=False, encoding='utf-8-sig')
        print("\n✓ Rapor 'renk_analiz_raporu.csv' olarak kaydedildi")
    
    def run(self):
        """
        Ana çalıştırma döngüsü
        """
        screenshot_count = 0
        
        while True:
            # Frame al
            ret, frame = self.cap.read()
            if not ret:
                print("Kamera okunamadı!")
                break
            
            # Aynalı görüntü
            frame = cv2.flip(frame, 1)
            original_frame = frame.copy()
            
            # HSV dönüşümü
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # MODA GÖRE İŞLEMLER
            if self.current_mode == "realtime":
                # Tüm renkleri tespit et
                color_masks, color_areas = self.detect_all_colors(hsv)
                
                # Baskın renkleri bul
                dominant_colors = self.get_dominant_color(color_areas, top_n=3)
                
                # Tespit edilen renkleri işaretle
                for color_name, mask in color_masks.items():
                    # Renk konturlarını bul
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # Büyük konturları işaretle
                    for contour in contours:
                        area = cv2.contourArea(contour)
                        if area > 500:  # 500 pikselden büyükse
                            x, y, w, h = cv2.boundingRect(contour)
                            
                            # Renk etiketi
                            label = f"{color_name}"
                            cv2.putText(frame, label, (x, y-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                                       self.color_bgr[color_name], 2)
                
                # Bilgi paneli
                self.draw_color_info_panel(frame, dominant_colors, color_areas)
                
                # Histogram
                if self.show_histogram:
                    frame = self.draw_color_histogram(frame, color_areas)
                
                # Izgara
                if self.show_grid:
                    frame = self.draw_color_grid(frame, color_masks)
                
                # Renk paleti oluştur
                if self.auto_detect and len(dominant_colors) > 0:
                    palette = self.create_color_palette(original_frame, top_colors=6)
                    self.draw_color_palette_bar(frame, palette, 
                                               frame.shape[1] - 300, 
                                               frame.shape[0] - 50, 
                                               300, 40)
            
            elif self.current_mode == "filter":
                # Renk filtresi uygula
                filtered_frame = self.apply_color_filter(original_frame, self.track_color)
                frame = filtered_frame
                
                # Filtre bilgisi
                cv2.putText(frame, f"FILTRE: {self.track_color}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           self.color_bgr[self.track_color], 2)
            
            elif self.current_mode == "tracking":
                # Renk takibi
                tracked_frame, track_info = self.track_color_object(original_frame, self.track_color)
                frame = tracked_frame
                
                if track_info:
                    x, y, w, h, cx, cy = track_info
                    # Takip bilgisi
                    info_text = f"TAKIP: {self.track_color} | X:{cx}, Y:{cy}"
                    cv2.putText(frame, info_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                               self.color_bgr[self.track_color], 2)
            
            elif self.current_mode == "palette":
                # Renk paleti oluştur
                palette = self.create_color_palette(original_frame, top_colors=8)
                
                # Paleti göster
                self.draw_color_palette_bar(frame, palette, 
                                           10, frame.shape[0] - 100, 
                                           frame.shape[1] - 20, 80)
                
                # Palet bilgisi
                cv2.putText(frame, "RENK PALETI OLUSTURUCU", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           (0, 255, 255), 2)
                
                # Palet renk bilgileri
                y_offset = 60
                for i, color in enumerate(palette[:4]):  # İlk 4 renk
                    b, g, r = color
                    hex_code = self.rgb_to_hex(r, g, b)
                    
                    # Renk örneği
                    cv2.rectangle(frame, (10, y_offset), (30, y_offset + 20),
                                 (int(b), int(g), int(r)), -1)
                    
                    # HEX kodu
                    cv2.putText(frame, hex_code, (40, y_offset + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    y_offset += 30
            
            # Mod bilgisi (sağ üst)
            cv2.putText(frame, self.modes[self.current_mode], 
                       (frame.shape[1] - 300, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Kılavuz
            cv2.putText(frame, "SPACE: Mod degistir | q: Cikis", 
                       (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            # Ana pencere
            cv2.imshow("Renk Tanima Sistemi", frame)
            
            # Ek pencereler
            if self.current_mode == "realtime" and self.show_histogram:
                # HSV görüntüleri
                hsv_display = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                cv2.imshow("HSV Gorunumu", hsv_display)
                
                # Renk maskeleri (ilk 3 renk)
                color_masks, _ = self.detect_all_colors(hsv)
                if color_masks:
                    mask_display = np.zeros_like(frame)
                    for i, (color_name, mask) in enumerate(list(color_masks.items())[:3]):
                        color_bgr = self.color_bgr.get(color_name, (255, 255, 255))
                        mask_display[mask == 255] = color_bgr
                    
                    cv2.imshow("Renk Maskeleri", mask_display)
            
            # TUŞ KONTROLLERİ
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            
            elif key == ord(' '):  # Mod değiştir
                modes = list(self.modes.keys())
                current_idx = modes.index(self.current_mode)
                self.current_mode = modes[(current_idx + 1) % len(modes)]
                print(f"Mod degistirildi: {self.modes[self.current_mode]}")
                
                # Mod değişince takip geçmişini temizle
                if self.current_mode != "tracking":
                    self.track_history.clear()
            
            elif ord('1') <= key <= ord('9'):  # Renk seç
                color_list = list(self.defined_colors.keys())
                index = key - ord('1')
                if index < len(color_list):
                    self.track_color = color_list[index]
                    print(f"Takip edilen renk: {self.track_color}")
            
            elif key == ord('g'):  # Izgara
                self.show_grid = not self.show_grid
                status = "acik" if self.show_grid else "kapali"
                print(f"Izgara: {status}")
            
            elif key == ord('i'):  # Bilgi paneli
                self.show_info = not self.show_info
                status = "acik" if self.show_info else "kapali"
                print(f"Bilgi paneli: {status}")
            
            elif key == ord('h'):  # Histogram
                self.show_histogram = not self.show_histogram
                status = "acik" if self.show_histogram else "kapali"
                print(f"Histogram: {status}")
            
            elif key == ord('a'):  # Otomatik tespit
                self.auto_detect = not self.auto_detect
                status = "acik" if self.auto_detect else "kapali"
                print(f"Otomatik tespit: {status}")
            
            elif key == ord('s'):  # Ekran görüntüsü
                screenshot_count += 1
                filename = f"renk_tespit_{screenshot_count}.jpg"
                cv2.imwrite(filename, original_frame)
                print(f"Ekran goruntusu kaydedildi: {filename}")
            
            elif key == ord('p'):  # Renk paleti kaydet
                palette = self.create_color_palette(original_frame, top_colors=8)
                self.save_color_palette(palette)
            
            elif key == ord('r'):  # Renk raporu
                color_masks, color_areas = self.detect_all_colors(hsv)
                dominant_colors = self.get_dominant_color(color_areas, top_n=5)
                self.generate_color_report(color_areas, dominant_colors)
        
        # Temizlik
        self.cap.release()
        cv2.destroyAllWindows()

# BASİT RENK TESPİTİ (Alternatif)
def simple_color_detection():
    """
    Basit renk tespit sistemi
    """
    cap = cv2.VideoCapture(0)
    
    # Temel renkler
    basic_colors = {
        "Kirmizi": [([0, 150, 50], [10, 255, 255]), ([170, 150, 50], [179, 255, 255])],
        "Yesil": [([35, 50, 50], [85, 255, 255])],
        "Mavi": [([100, 150, 50], [130, 255, 255])],
        "Sari": [([20, 100, 100], [30, 255, 255])]
    }
    
    color_bgr = {
        "Kirmizi": (0, 0, 255),
        "Yesil": (0, 255, 0),
        "Mavi": (255, 0, 0),
        "Sari": (0, 255, 255)
    }
    
    print("BASIT RENK TESPITI")
    print("q: Cikis")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Her renk için tespit
        for color_name, ranges in basic_colors.items():
            mask = None
            for lower, upper in ranges:
                lower_np = np.array(lower)
                upper_np = np.array(upper)
                color_mask = cv2.inRange(hsv, lower_np, upper_np)
                
                if mask is None:
                    mask = color_mask
                else:
                    mask = cv2.bitwise_or(mask, color_mask)
            
            if mask is not None:
                # Konturları bul
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > 1000:
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        # Renk etiketi
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color_bgr[color_name], 2)
                        cv2.putText(frame, color_name, (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr[color_name], 2)
        
        # Renk sayıları
        y_offset = 30
        for color_name in basic_colors:
            mask = None
            for lower, upper in basic_colors[color_name]:
                lower_np = np.array(lower)
                upper_np = np.array(upper)
                color_mask = cv2.inRange(hsv, lower_np, upper_np)
                
                if mask is None:
                    mask = color_mask
                else:
                    mask = cv2.bitwise_or(mask, color_mask)
            
            if mask is not None:
                count = len(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
                cv2.putText(frame, f"{color_name}: {count}", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, color_bgr[color_name], 1)
                y_offset += 20
        
        cv2.imshow("Basit Renk Tespiti", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# RENK PALETİ ANALİZİ (Fotoğraftan)
def analyze_image_colors(image_path):
    """
    Fotoğraftan renk analizi yapar
    """
    # Görüntüyü yükle
    image = cv2.imread(image_path)
    if image is None:
        print("Görüntü yüklenemedi!")
        return
    
    # Renk tespit sistemi oluştur
    detector = ColorDetectionSystem()
    
    # HSV'ye çevir
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Tüm renkleri tespit et
    color_masks, color_areas = detector.detect_all_colors(hsv)
    
    # Baskın renkleri bul
    dominant_colors = detector.get_dominant_color(color_areas, top_n=5)
    
    # Orijinal görüntüyü kopyala
    result_image = image.copy()
    
    # Baskın renkleri işaretle
    print("\nFOTOĞRAF RENK ANALİZİ")
    print("="*50)
    
    for i, (color_name, percentage) in enumerate(dominant_colors):
        print(f"{i+1}. {color_name}: %{percentage:.1f}")
        
        # Bu renge ait maskeyi al
        mask = color_masks.get(color_name)
        if mask is not None:
            # En büyük konturu bul
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest)
                
                # Çerçeve çiz
                cv2.rectangle(result_image, (x, y), (x+w, y+h), 
                            detector.color_bgr[color_name], 3)
                
                # Etiket
                label = f"{color_name} (%{percentage:.1f})"
                cv2.putText(result_image, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           detector.color_bgr[color_name], 2)
    
    # Renk paleti oluştur
    palette = detector.create_color_palette(image, top_colors=6)
    
    # Paleti görüntüye ekle
    palette_height = 50
    palette_width = image.shape[1]
    palette_display = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)
    
    color_width = palette_width // len(palette)
    for i, color in enumerate(palette):
        b, g, r = color
        x_start = i * color_width
        x_end = (i + 1) * color_width
        palette_display[:, x_start:x_end] = [b, g, r]
    
    # Paleti ana görüntünün altına ekle
    result_image = np.vstack([result_image, palette_display])
    
    # Görselleştirme
    plt.figure(figsize=(15, 10))
    
    # 1. Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # 2. Renk tespit sonucu
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title('Renk Tespiti + Paleti')
    plt.axis('off')
    
    # 3. HSV Hue kanalı
    plt.subplot(2, 3, 3)
    plt.imshow(hsv[:,:,0], cmap='hsv')
    plt.title('HSV - Hue (Renk Tonu)')
    plt.colorbar()
    
    # 4. Renk maskeleri
    plt.subplot(2, 3, 4)
    mask_display = np.zeros_like(image)
    for color_name, mask in color_masks.items():
        if color_name in detector.color_bgr:
            color = detector.color_bgr[color_name]
            mask_display[mask == 255] = color
    plt.imshow(cv2.cvtColor(mask_display, cv2.COLOR_BGR2RGB))
    plt.title('Renk Maskeleri')
    plt.axis('off')
    
    # 5. Renk dağılımı
    plt.subplot(2, 3, 5)
    labels = []
    sizes = []
    colors_rgb = []
    
    for color_name, area in sorted(color_areas.items(), key=lambda x: x[1], reverse=True)[:8]:
        if area > 0:
            labels.append(color_name)
            sizes.append(area)
            bgr_color = detector.color_bgr.get(color_name, (255, 255, 255))
            rgb_color = (bgr_color[2]/255, bgr_color[1]/255, bgr_color[0]/255)
            colors_rgb.append(rgb_color)
    
    if sizes:
        plt.pie(sizes, labels=labels, colors=colors_rgb, autopct='%1.1f%%')
        plt.title('Renk Dağılımı')
    
    # 6. Renk histogramı
    plt.subplot(2, 3, 6)
    # RGB histogramları
    colors = ('b', 'g', 'r')
    for i, color in enumerate(colors):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        plt.plot(hist, color=color)
    plt.title('RGB Histogramları')
    plt.xlim([0, 256])
    
    plt.tight_layout()
    plt.show()
    
    # Rapor oluştur
    detector.generate_color_report(color_areas, dominant_colors)
    
    # Kaydet
    save_choice = input("\nSonuçları kaydetmek ister misiniz? (e/h): ")
    if save_choice.lower() == 'e':
        cv2.imwrite("renk_analiz_sonucu.jpg", result_image)
        print("Sonuç 'renk_analiz_sonucu.jpg' olarak kaydedildi")

# ANA PROGRAM
if __name__ == "__main__":
    print("RENK TANIMA SİSTEMİ")
    print("="*50)
    print("1. Gelişmiş Renk Tanıma Sistemi")
    print("2. Basit Renk Tespiti")
    print("3. Fotoğraftan Renk Analizi")
    
    choice = input("\nSeçiminiz (1-3): ")
    
    if choice == "1":
        detector = ColorDetectionSystem()
        detector.run()
    elif choice == "2":
        simple_color_detection()
    elif choice == "3":
        image_path = input("Analiz edilecek görüntü dosyası: ")
        analyze_image_colors(image_path)
    else:
        print("Geçersiz seçim!")