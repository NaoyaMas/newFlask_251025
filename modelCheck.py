# infer_cifar10.py
import sys
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = "model.keras"
DEFAULT_IMAGE = "airplane_confident.png"
CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    # 学習時の想定サイズ 32x32 に合わせる
    img = img.resize((32, 32))
    arr = np.asarray(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, 32, 32, 3)
    return arr

def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

    # モデル読み込み
    model = tf.keras.models.load_model(MODEL_PATH)

    # 前処理 → 推論
    x = preprocess_image(img_path)
    probs = model.predict(x, verbose=0)[0]  # (10,)
    top1 = int(np.argmax(probs))
    top1_prob = float(probs[top1])

    # 上位3クラス表示
    top3_idx = probs.argsort()[::-1][:3]
    print(f"\n[RESULT] file: {img_path}")
    for rank, i in enumerate(top3_idx, start=1):
        print(f"  Top{rank}: {CLASS_NAMES[i]:<10}  prob={probs[i]:.3f}")

    # 一言まとめ
    print(f"\n[PRED]  → {CLASS_NAMES[top1]}  (prob={top1_prob:.3f})\n")

if __name__ == "__main__":
    main()
