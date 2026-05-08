# AI nhận diện mèo/chó
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from google.colab import files

# Load model AI có sẵn
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Upload ảnh
uploaded = files.upload()

# Lấy tên file
img_path = list(uploaded.keys())[0]

# Đọc ảnh
img = image.load_img(img_path, target_size=(224, 224))

# Chuyển ảnh thành mảng
img_array = image.img_to_array(img)

# Thêm chiều dữ liệu
img_array = np.expand_dims(img_array, axis=0)

# Chuẩn hóa ảnh
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

# Dự đoán
prediction = model.predict(img_array)

# Giải mã kết quả
result = tf.keras.applications.mobilenet_v2.decode_predictions(
    prediction,
    top=3
)

# In kết quả
print("\nKẾT QUẢ NHẬN DIỆN:\n")

for i in result[0]:
    print(i[1], "-", round(i[2] * 100, 2), "%")