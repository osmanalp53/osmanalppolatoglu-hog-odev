import cv2
import numpy as np
import os
import glob
import joblib
from sklearn.svm import LinearSVC

# ==========================================
# AYARLAR (SANDALYE İÇİN)
# ==========================================
# Sandalyeler dikey olur, o yüzden 64(Genişlik) x 128(Yükseklik) idealdir.
WIN_SIZE = (64, 128) 
POS_DIR = "data/fake_chair_pos"
NEG_DIR = "data/fake_chair_neg"
TEST_IMG_PATH = "data/fake_chair_test.jpg"
MODEL_PATH = "fake_chair_model.pkl"

# ==========================================
# 1. ADIM: SAHTE SANDALYE ÇİZME FONKSİYONU
# ==========================================
def draw_chair(img, x_offset=0, y_offset=0):
    """
    Siyah zemin üzerine basit bir sandalye şekli (Yan profil) çizer.
    Şekil: 'h' harfine veya '4' rakamına benzer.
    """
    thickness = 5
    color = 200 # Gri-Beyaz arası
    
    # Koordinatlar (64x128 pencereye göre)
    # 1. Sırtlık (Sol dikey çizgi - yukarıdan aşağıya)
    pt1_top = (15 + x_offset, 20 + y_offset)
    pt1_bot = (15 + x_offset, 70 + y_offset)
    cv2.line(img, pt1_top, pt1_bot, color, thickness)
    
    # 2. Oturak (Yatay çizgi - soldan sağa)
    pt2_left = (15 + x_offset, 70 + y_offset)
    pt2_right = (45 + x_offset, 70 + y_offset)
    cv2.line(img, pt2_left, pt2_right, color, thickness)
    
    # 3. Ön Bacak (Sağ dikey çizgi - aşağıya)
    pt3_top = (45 + x_offset, 70 + y_offset)
    pt3_bot = (45 + x_offset, 110 + y_offset)
    cv2.line(img, pt3_top, pt3_bot, color, thickness)
    
    # 4. Arka Bacak (Sol dikey çizgi - aşağıya)
    pt4_top = (15 + x_offset, 70 + y_offset)
    pt4_bot = (15 + x_offset, 110 + y_offset)
    cv2.line(img, pt4_top, pt4_bot, color, thickness)
    
    return img

# ==========================================
# 2. ADIM: VERİ SETİ OLUŞTURMA
# ==========================================
def create_fake_dataset():
    print("[1/4] Sahte SANDALYE veri seti oluşturuluyor...")
    os.makedirs(POS_DIR, exist_ok=True)
    os.makedirs(NEG_DIR, exist_ok=True)

    # A) 50 Tane Pozitif Örnek (Sandalye)
    for i in range(50):
        img = np.zeros((128, 64), dtype=np.uint8) # Siyah Zemin
        
        # Her sandalyeyi biraz sağa/sola yukarı/aşağı oynatalım ki model ezberlemesin
        x_var = np.random.randint(-5, 5)
        y_var = np.random.randint(-5, 5)
        
        draw_chair(img, x_var, y_var)
        
        cv2.imwrite(f"{POS_DIR}/pos_{i}.jpg", img)

    # B) 50 Tane Negatif Örnek (Gürültü/Duvar deseni)
    for i in range(50):
        # Rastgele çizgiler ve gürültü
        img = np.random.randint(0, 100, (128, 64), dtype=np.uint8)
        # Bazen rastgele anlamsız çizgiler ekleyelim (model kafası karışmasın diye)
        cv2.line(img, (0,0), (64,128), 150, 2)
        cv2.imwrite(f"{NEG_DIR}/neg_{i}.jpg", img)

    # C) 1 Tane Büyük Test Resmi Üret
    scene_h, scene_w = 400, 600
    # Arka plan hafif gürültülü
    test_scene = np.random.randint(20, 80, (scene_h, scene_w), dtype=np.uint8) 
    
    # İçine 3 tane sandalye saklayalım
    # (x, y) koordinatları
    chairs_to_hide = [(50, 50), (400, 150), (200, 250)] 
    
    for (x, y) in chairs_to_hide:
        # Boş bir sandalye oluştur
        chair_patch = np.zeros((128, 64), dtype=np.uint8)
        chair_patch = draw_chair(chair_patch, 0, 0) # Merkeze çiz
        
        # Test sahnesine, sandalye çizimini (beyaz kısımları) ekle
        # Maskeleme mantığı: Siyah olmayan yerleri kopyala
        roi = test_scene[y:y+128, x:x+64]
        mask = chair_patch > 0
        roi[mask] = 255 # Sandalyeyi parlak beyaz yap
        test_scene[y:y+128, x:x+64] = roi

    cv2.imwrite(TEST_IMG_PATH, test_scene)
    print("      ✔ Veriler ve test sahnesi hazırlandı.")

# ==========================================
# 3. ADIM: EĞİTİM (Training)
# ==========================================
def train_fake_model():
    print("[2/4] Model eğitiliyor...")
    hog = cv2.HOGDescriptor()
    data = []
    labels = []

    # Pozitifleri Yükle
    for img_path in glob.glob(f"{POS_DIR}/*.jpg"):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        hist = hog.compute(img)
        data.append(hist.flatten())
        labels.append(1) # 1 = Sandalye

    # Negatifleri Yükle
    for img_path in glob.glob(f"{NEG_DIR}/*.jpg"):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        hist = hog.compute(img)
        data.append(hist.flatten())
        labels.append(0) # 0 = Sandalye Değil

    # SVM Eğit
    model = LinearSVC(random_state=42, max_iter=2000)
    model.fit(data, labels)
    
    joblib.dump(model, MODEL_PATH)
    print("      ✔ Model eğitildi ve kaydedildi.")
    return model

# ==========================================
# 4. ADIM: SLIDING WINDOW & NMS
# ==========================================
def sliding_window(img, step=16, window_size=WIN_SIZE):
    H, W = img.shape
    for y in range(0, H - window_size[1], step):
        for x in range(0, W - window_size[0], step):
            yield x, y, img[y:y+window_size[1], x:x+window_size[0]]

def non_max_suppression(boxes, scores, overlapThresh=0.3):
    if len(boxes) == 0: return [], []
    boxes = np.array(boxes).astype("float")
    scores = np.array(scores)
    pick = []
    
    x1 = boxes[:,0]; y1 = boxes[:,1]
    x2 = boxes[:,0]+boxes[:,2]; y2 = boxes[:,1]+boxes[:,3]
    area = (boxes[:,2]) * (boxes[:,3])
    
    idxs = np.argsort(scores)[::-1]
    
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[0]
        pick.append(i)
        
        xx1 = np.maximum(x1[i], x1[idxs[1:]])
        yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]])
        yy2 = np.minimum(y2[i], y2[idxs[1:]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        
        intersection = w * h
        iou = intersection / (area[i] + area[idxs[1:]] - intersection)
        
        idxs = idxs[1:][iou < overlapThresh]
        
    return boxes[pick].astype("int"), scores[pick]

# ==========================================
# 5. ADIM: TESPİT (Detection)
# ==========================================
def detect_fake_chairs():
    print("[3/4] Test resmi taranıyor...")
    
    model = joblib.load(MODEL_PATH)
    hog = cv2.HOGDescriptor()
    
    img = cv2.imread(TEST_IMG_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    boxes = []
    scores = []
    
    # Adım aralığı 12px (Daha hassas tarama için)
    for x, y, patch in sliding_window(gray, step=12, window_size=WIN_SIZE):
        if patch.shape != (WIN_SIZE[1], WIN_SIZE[0]): continue
        
        feat = hog.compute(patch).reshape(1, -1)
        score = model.decision_function(feat)[0]
        
        # Sentetik veride şekiller çok net olduğu için threshold yüksek olabilir
        if score > 1.2: 
            boxes.append([x, y, WIN_SIZE[0], WIN_SIZE[1]])
            scores.append(score)
            
    print(f"      > NMS Öncesi Aday Sayısı: {len(boxes)}")
    
    # NMS Uygula
    final_boxes, final_scores = non_max_suppression(boxes, scores, overlapThresh=0.2)
    
    print(f"[4/4] Sonuçlar: {len(final_boxes)} Sandalye Bulundu!")
    
    # Çizim
    for (x, y, w, h), score in zip(final_boxes, final_scores):
        # Kutuyu çiz
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        # Etiket
        label = f"Sandalye: {score:.2f}"
        cv2.putText(img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    cv2.imshow("Sentetik Sandalye Tespiti", img)
    print("✔ İşlem bitti. Çıkmak için bir tuşa basınız.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ==========================================
# ANA ÇALIŞTIRMA
# ==========================================
if __name__ == "__main__":
    # 1. Klasörler yoksa veri üret
    if not os.path.exists(POS_DIR):
        create_fake_dataset()
        
    # 2. Model yoksa eğit
    if not os.path.exists(MODEL_PATH):
        train_fake_model()
        
    # 3. Test et
    detect_fake_chairs()