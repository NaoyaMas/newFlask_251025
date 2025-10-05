# make_confident_airplane.py
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.datasets import cifar10

MODEL_PATH = "model.keras"
OUT_PATH = "airplane_confident.png"
CLASS_ID = 0  # airplane

def main():
    # モデル読み込み
    model = tf.keras.models.load_model(MODEL_PATH)

    # CIFAR-10 テストデータ
    (_, _), (x_test, y_test) = cifar10.load_data()
    x_test = x_test.astype("float32") / 255.0

    # 飛行機だけ抽出
    idxs = np.where(y_test.flatten() == CLASS_ID)[0]
    x_plane = x_test[idxs]

    # 推論（バッチ）
    probs = model.predict(x_plane, verbose=0)  # shape: (N, 10)

    # クラス0(airplane)の確率が最も高い1枚を選ぶ
    plane_probs = probs[:, CLASS_ID]
    best_i = int(np.argmax(plane_probs))
    best_prob = float(plane_probs[best_i])
    best_img = (x_plane[best_i] * 255).astype("uint8")  # 0-255 に戻す

    # 保存
    Image.fromarray(best_img).save(OUT_PATH)
    print(f"[INFO] Saved: {OUT_PATH} (model conf for airplane={best_prob:.3f})")

if __name__ == "__main__":
    main()
