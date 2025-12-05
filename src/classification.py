import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib
import sys

# Sklearn Kütüphaneleri
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ==========================================
# KRİTİK DÜZELTME: IMPORT AYARI
# ==========================================
# Bu blok, kodu hem 'src' içinden hem de ana klasörden
# çalıştırdığında hata almamanı sağlar.
try:
    from src.hog_implementation import compute_hog_descriptor
except ModuleNotFoundError:
    # Eğer src klasörünün içinden çalıştırıyorsan burası devreye girer
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.hog_implementation import compute_hog_descriptor

# ==========================================
# AYARLAR VE SABİTLER
# ==========================================
CONFIG = {
    "IMG_SIZE": (64, 128),  # HOG için ideal dikey boyut
    # Çıktı klasörlerini bir üst dizine (proje ana dizinine) ayarlayalım
    "OUTPUT_DIR": os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "results"),
    "MODEL_DIR": os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
}

# Klasörleri oluştur
os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
os.makedirs(CONFIG["MODEL_DIR"], exist_ok=True)

# ==========================================
# 1. VERİ YÜKLEME VE ÖN İŞLEME
# ==========================================
def load_and_preprocess_data(pos_dir, neg_dir):
    features = []
    labels = []
    directories = {1: pos_dir, 0: neg_dir}
    
    print(f"[BILGI] Veri yükleme işlemi başladı...")

    for label, folder_path in directories.items():
        if not os.path.exists(folder_path):
            print(f"[UYARI] Klasör bulunamadı: {folder_path}")
            continue
            
        file_list = os.listdir(folder_path)
        print(f"  > '{folder_path}' klasöründen {len(file_list)} resim işleniyor...")

        for filename in file_list:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            
            if img is None: continue

            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            img = cv2.resize(img, CONFIG["IMG_SIZE"])
            
            # HOG Hesapla
            hog_vec = compute_hog_descriptor(img, cell_size=(8,8), block_size=(2,2), num_bins=9)
            
            features.append(hog_vec)
            labels.append(label)

    return np.array(features), np.array(labels)

# ==========================================
# 2. GÖRSELLEŞTİRME FONKSİYONLARI
# ==========================================
def save_confusion_matrix(cm, model_name):
    plt.figure(figsize=(5, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"{model_name} Confusion Matrix")
    plt.colorbar()
    
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Negatif", "Pozitif"])
    plt.yticks(tick_marks, ["Negatif", "Pozitif"])
    
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
                 
    plt.tight_layout()
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen')
    
    save_path = os.path.join(CONFIG["OUTPUT_DIR"], f"{model_name}_cm.png")
    plt.savefig(save_path)
    plt.close()

def save_accuracy_chart(results):
    names = list(results.keys())
    values = list(results.values())
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    
    plt.title('Model Başarı Karşılaştırması (Accuracy)')
    plt.ylim(0, 1.0)
    plt.ylabel('Doğruluk Oranı')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 3), ha='center', va='bottom')
        
    save_path = os.path.join(CONFIG["OUTPUT_DIR"], "model_comparison.png")
    plt.savefig(save_path)
    plt.close()
    print(f"[GRAFIK] Karşılaştırma grafiği kaydedildi: {save_path}")

# ==========================================
# 3. ÇOKLU MODEL EĞİTİMİ VE TESTİ
# ==========================================
def run_multi_model_pipeline(X_train, X_test, y_train, y_test):
    models = {
        "SVM (LinearSVC)": LinearSVC(random_state=42, max_iter=3000),
        "Decision Tree (CART)": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }
    
    accuracy_results = {}
    best_model = None
    best_acc = 0.0
    
    print("\n===== MODELLER EĞİTİLİYOR VE TEST EDİLİYOR =====")
    
    for name, model in models.items():
        print(f"\n--> {name} Modeli İşleniyor...")
        
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        
        accuracy_results[name] = acc
        print(f"    Accuracy: {acc:.4f}")
        
        save_confusion_matrix(cm, name.replace(" ", "_").replace("(", "").replace(")", ""))
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            
    save_accuracy_chart(accuracy_results)
    
    best_model_path = os.path.join(CONFIG["MODEL_DIR"], "best_classifier.pkl")
    joblib.dump(best_model, best_model_path)
    print(f"\n[SONUÇ] En başarılı model ({max(accuracy_results, key=accuracy_results.get)}) kaydedildi: {best_model_path}")

    return best_model

# ==========================================
# MAIN BLOĞU
# ==========================================
if __name__ == "__main__":
    # --- YOL DÜZELTME ---
    # Kod src içinde çalıştığı için, data klasörüne ulaşmak için bir üst dizine çıkmalıyız.
    base_dir = os.path.dirname(os.path.dirname(__file__)) # Proje ana dizini
    
    TRAIN_POS = os.path.join(base_dir, "data", "classification", "humans")
    TRAIN_NEG = os.path.join(base_dir, "data", "classification", "nonhumans")
    
    TEST_POS = os.path.join(base_dir, "data", "test_images", "humans_test")
    TEST_NEG = os.path.join(base_dir, "data", "test_images", "nonhumans_test")
    
    print("--- Eğitim Verisi Yükleniyor ---")
    X, y = load_and_preprocess_data(TRAIN_POS, TRAIN_NEG)
    
    if len(X) == 0:
        print("HATA: Eğitim verisi bulunamadı! Lütfen data/classification/humans ve nonhumans klasörlerini kontrol edin.")
        exit()

    if os.path.exists(TEST_POS) and os.path.exists(TEST_NEG):
        print("\n--- Test Verisi Klasörlerden Yükleniyor ---")
        X_test_ext, y_test_ext = load_and_preprocess_data(TEST_POS, TEST_NEG)
        
        if len(X_test_ext) > 0:
            X_train, y_train = X, y
            X_test, y_test = X_test_ext, y_test_ext
        else:
             print("Test klasörleri boş, veri otomatik bölünüyor...")
             X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    else:
        print("\n--- Test Verisi Otomatik Bölünüyor (%20) ---")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    run_multi_model_pipeline(X_train, X_test, y_train, y_test)