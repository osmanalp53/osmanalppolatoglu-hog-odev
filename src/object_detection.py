import cv2
import numpy as np
import os

# ==========================================
# 1. YARDIMCI FONKSİYON: Non-Maximum Suppression (NMS)
# ==========================================
def non_max_suppression(boxes, probs=None, overlapThresh=0.3):
    """
    Üst üste binen çoklu kutuları tek bir kutuya indirger.
    """
    if len(boxes) == 0:
        return [], []

    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    pick = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last],
            np.where(overlap > overlapThresh)[0])))

    # Seçilen kutuları ve orijinal indekslerini döndür
    return boxes[pick].astype("int"), pick

# ==========================================
# 2. ANA FONKSİYON: İnsan Tespiti
# ==========================================
def run_human_detection_assignment():
    # --- AYARLAR ---
    # Senin belirttiğin tam dosya yolu:
    base_path = r"C:\Users\osman\Desktop\ad-soyad-hog-odev\data\test_images"
    
    # Test edilecek dosyalar: data6'dan data15'e kadar
    dosya_numaralari = range(6, 16) # 6, 7, ..., 15
    
    # HOG Dedektörünü Hazırla (OpenCV Hazır Model)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    print(f"{'='*60}")
    print("HOG İLE İNSAN TESPİTİ (DATA6 - DATA15)")
    print(f"{'='*60}\n")

    for i in dosya_numaralari:
        dosya_adi = f"data{i}.jpg"
        tam_yol = os.path.join(base_path, dosya_adi)
        
        # 1. Dosya Kontrolü
        if not os.path.exists(tam_yol):
            print(f"[UYARI] Dosya bulunamadı: {dosya_adi} (Yol: {tam_yol})")
            continue
            
        # 2. Resmi Oku
        image = cv2.imread(tam_yol)
        if image is None:
            print(f"[HATA] Dosya okunamadı (Format hatası olabilir): {dosya_adi}")
            continue
        
        # Resmi işlem hızı için biraz küçült (eğer çok büyükse)
        # Genişlik en fazla 800px olsun, oran korunsun
        (H, W) = image.shape[:2]
        if W > 800:
            scale_ratio = 800 / float(W)
            image = cv2.resize(image, (800, int(H * scale_ratio)))
        
        # 3. Tespit Yap (Multi-scale Detection)
        # winStride: Pencere kaydırma adımı (4,4 hassas ama yavaştır, 8,8 hızlıdır)
        # padding: Kenar boşlukları
        # scale: Resim piramidi ölçeği (1.05 genelde iyidir)
        (boxes, weights) = hog.detectMultiScale(image, winStride=(4, 4), padding=(8, 8), scale=1.05)
        
        boxes_array = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes])
        
        # 4. Non-Maximum Suppression (NMS) Uygula
        # overlapThresh=0.65 (Çakışma eşiği)
        final_boxes, pick_idxs = non_max_suppression(boxes_array, probs=None, overlapThresh=0.65)
        
        # Seçilen kutuların skorlarını al
        final_weights = [weights[idx] for idx in pick_idxs]

        # 5. Sonuçları Çizdir (Görselleştirme)
        for (xA, yA, xB, yB), score in zip(final_boxes, final_weights):
            # Kutuyu çiz (Yeşil)
            cv2.rectangle(image, (xA, yA), (xB, yB), (0, 255, 0), 2)
            
            # Skoru yaz (Confidence Score)
            text = f"Conf: {score:.2f}"
            cv2.putText(image, text, (xA, yA - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 6. İstatistikleri Konsola Yaz (Ödev Şartı)
        print(f"--- {dosya_adi} Analizi ---")
        print(f"  > Ham Tespit Sayısı: {len(boxes)}")
        print(f"  > NMS Sonrası (Gerçek) Kişi Sayısı: {len(final_boxes)}")
        if len(final_weights) > 0:
            scores_str = ", ".join([f"{w:.2f}" for w in final_weights])
            print(f"  > Güven Skorları: [{scores_str}]")
        else:
            print(f"  > Tespit edilen insan yok.")
        print("-" * 30)
        
        # 7. Sonucu Göster
        cv2.imshow(f"Sonuc: {dosya_adi}", image)
        
        # Her resim için tuşa basmayı bekle
        print("Sonraki resim için bir tuşa basın (Çıkış için 'q')...")
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        if key == ord('q'):
            print("İşlem kullanıcı tarafından durduruldu.")
            break

if __name__ == "__main__":
    run_human_detection_assignment()