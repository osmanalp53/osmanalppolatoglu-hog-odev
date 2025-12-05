import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. TEMEL HOG FONKSİYONLARI (Manuel Hesaplama)
# ==========================================

def compute_gradients(image):
    """Hazır fonksiyon yerine manuel konvolüsyon"""
    image = np.float32(image) / 255.0
    
    # Manuel filtreler [-1, 0, 1]
    kernel_x = np.array([[-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1], [0], [1]], dtype=np.float32)
    
    gx = cv2.filter2D(image, -1, kernel_x)
    gy = cv2.filter2D(image, -1, kernel_y)
    
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) * (180 / np.pi)
    angle = angle % 180
    return mag, angle

def create_cell_histogram(cell_magnitude, cell_angle, num_bins):
    histogram = np.zeros(num_bins, dtype=np.float32)
    bin_size = 180.0 / num_bins
    
    for m, a in zip(cell_magnitude.flatten(), cell_angle.flatten()):
        bin_val = a / bin_size
        bin_idx1 = int(np.floor(bin_val))
        bin_idx2 = int(np.ceil(bin_val))
        
        weight2 = bin_val - bin_idx1
        weight1 = 1.0 - weight2
        
        bin_idx1 = bin_idx1 % num_bins
        bin_idx2 = bin_idx2 % num_bins
        
        histogram[bin_idx1] += m * weight1
        histogram[bin_idx2] += m * weight2
    return histogram

def normalize_block(block_histogram, epsilon=1e-5):
    hist = block_histogram.flatten()
    # L2-Hys Normalizasyonu
    norm = np.sqrt(np.sum(hist**2) + epsilon**2)
    normalized = hist / norm
    normalized[normalized > 0.2] = 0.2
    norm = np.sqrt(np.sum(normalized**2) + epsilon**2)
    normalized = normalized / norm
    return normalized

def compute_hog_descriptor(image, cell_size, block_size, num_bins):
    mag, angle = compute_gradients(image)
    h, w = image.shape
    c_h, c_w = cell_size
    n_cells_y = h // c_h
    n_cells_x = w // c_w
    
    cells_hist = np.zeros((n_cells_y, n_cells_x, num_bins), dtype=np.float32)
    
    for y in range(n_cells_y):
        for x in range(n_cells_x):
            cell_mag = mag[y*c_h:(y+1)*c_h, x*c_w:(x+1)*c_w]
            cell_ang = angle[y*c_h:(y+1)*c_h, x*c_w:(x+1)*c_w]
            cells_hist[y, x] = create_cell_histogram(cell_mag, cell_ang, num_bins)
            
    b_h, b_w = block_size
    n_blocks_y = n_cells_y - b_h + 1
    n_blocks_x = n_cells_x - b_w + 1
    
    hog_vector = []
    
    if n_blocks_y <= 0 or n_blocks_x <= 0:
        return np.array([])

    for y in range(n_blocks_y):
        for x in range(n_blocks_x):
            block = cells_hist[y:y+b_h, x:x+b_w]
            normalized_block = normalize_block(block)
            hog_vector.extend(normalized_block)
            
    return np.array(hog_vector, dtype=np.float32)

def visualize_hog(image, cell_size, num_bins):
    mag, angle = compute_gradients(image)
    h, w = image.shape
    c_h, c_w = cell_size
    n_cells_y = h // c_h
    n_cells_x = w // c_w
    
    hog_image = np.zeros((h, w), dtype=np.uint8)
    bin_size = 180.0 / num_bins
    
    for y in range(n_cells_y):
        for x in range(n_cells_x):
            cell_mag = mag[y*c_h:(y+1)*c_h, x*c_w:(x+1)*c_w]
            cell_ang = angle[y*c_h:(y+1)*c_h, x*c_w:(x+1)*c_w]
            hist = create_cell_histogram(cell_mag, cell_ang, num_bins)
            
            cx = x * c_w + c_w // 2
            cy = y * c_h + c_h // 2
            max_hist = np.max(hist)
            if max_hist == 0: continue
            
            for b in range(num_bins):
                strength = hist[b]
                if strength == 0: continue
                strength = strength / max_hist
                theta = (b * bin_size + bin_size / 2) * np.pi / 180.0
                scale = min(c_w, c_h) / 2
                
                x1 = int(cx - scale * strength * np.cos(theta))
                y1 = int(cy - scale * strength * np.sin(theta))
                x2 = int(cx + scale * strength * np.cos(theta))
                y2 = int(cy + scale * strength * np.sin(theta))
                
                color = int(255 * strength)
                cv2.line(hog_image, (x1, y1), (x2, y2), color, 1)
    return hog_image

# ==========================================
# 2. TEST VE KARŞILAŞTIRMA (ÖDEV ŞARTLARI)
# ==========================================

def run_assignment_tests():
    # Klasör yolu (Unicode hatasını önlemek için r"..." kullanıldı)
    base_folder = r"C:\Users\osman\Desktop\ad-soyad-hog-odev\data\test_images"
    
    # Test edilecek dosyaların isimleri (Klasöründe bunlar olmalı)
    # Lütfen klasöründeki gerçek dosya isimleriyle burayı güncelle!
    dosya_isimleri = [
        "data1.jpg",   # 1. Geometrik (Kare vb.)
        "data2.jpg",   # 2. Geometrik
        "data3.jpg",   # 3. Geometrik
        "data4.jpg",   # 4. Gerçek Nesne (Araba, bardak vb.)
        "data5.jpg"    # 5. İnsan Silueti
    ]
    
    # Karşılaştırma Senaryoları (Ödev şartı: Farklı parametrelerle deneyin)
    senaryolar = [
        {"isim": "Senaryo 1 (Standart)", "cell": (8,8), "bins": 9},
        {"isim": "Senaryo 2 (Hassas)",   "cell": (4,4), "bins": 12}
    ]
    
    print(f"{'='*60}")
    print("HOG TEST VE PARAMETRE KARŞILAŞTIRMASI")
    print(f"{'='*60}\n")

    for dosya_adi in dosya_isimleri:
        # Tam dosya yolunu oluştur
        tam_yol = os.path.join(base_folder, dosya_adi)
        
        # Dosya var mı kontrol et
        if not os.path.exists(tam_yol):
            print(f"UYARI: '{dosya_adi}' dosyası bulunamadı! ({tam_yol})")
            continue
            
        # Resmi Oku
        img = cv2.imread(tam_yol, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"HATA: '{dosya_adi}' okunamadı. Format bozuk olabilir.")
            continue
            
        # Resmi standart boyuta getir (Analiz kolaylığı için)
        img = cv2.resize(img, (128, 128))
        
        print(f"--- Dosya İnceleniyor: {dosya_adi} ---")
        
        # Çizim penceresi (1 satır, 3 sütun: Orijinal | Senaryo 1 | Senaryo 2)
        plt.figure(figsize=(14, 5))
        
        # 1. Orijinal Resmi Göster
        plt.subplot(1, 3, 1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Orijinal: {dosya_adi}")
        plt.axis('off')
        
        # Senaryoları Döngüye Al
        for i, ayar in enumerate(senaryolar):
            param_adi = ayar["isim"]
            c_size = ayar["cell"]
            bins = ayar["bins"]
            
            # Hesapla
            hog_vec = compute_hog_descriptor(img, cell_size=c_size, block_size=(2,2), num_bins=bins)
            hog_gorsel = visualize_hog(img, cell_size=c_size, num_bins=bins)
            
            # Konsola Yazdır
            print(f"  > {param_adi}:")
            print(f"    - Parametreler: Cell={c_size}, Bins={bins}")
            print(f"    - Özellik Vektörü Boyutu: {hog_vec.shape[0]}")
            
            # Çizdir
            plt.subplot(1, 3, i+2)
            plt.imshow(hog_gorsel, cmap='gray')
            plt.title(f"{param_adi}\nVektör Boyutu: {hog_vec.shape[0]}")
            plt.axis('off')
            
        print("-" * 40 + "\n")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    run_assignment_tests()