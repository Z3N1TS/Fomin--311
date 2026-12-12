JOURNAL_NUMBER = 10
PHONE_MEMORY_GB = 500
GITHUB_URL = "https://github.com/Z3N1TS/Fomin--311"


import math
import os
import subprocess

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

tf.keras.utils.set_random_seed(42)


#ЗАДАНИЕ 1

fahrenheit = np.array([-40, 14, 32, 46.4, 59, 71.6, 100.4, 212], dtype=float)
kelvin = np.array([233.15, 263.15, 273.15, 281.15, 288.15, 295.15, 311.15, 373.15], dtype=float)

for f, k in zip(fahrenheit, kelvin):
    print(f"{f} °F = {k} K")

X = fahrenheit.reshape(-1, 1)
y = kelvin.reshape(-1, 1)

normalizer = tf.keras.layers.Normalization(axis=None)
normalizer.adapt(X)

dense = tf.keras.layers.Dense(units=1)
model = tf.keras.Sequential([tf.keras.Input(shape=(1,)), normalizer, dense])
model.compile(loss="mean_squared_error", optimizer=tf.keras.optimizers.Adam(1.0))

history = model.fit(X, y, epochs=1500, verbose=False)
print("Модель обучена")

plt.figure()
plt.plot(history.history["loss"])
plt.yscale("log")
plt.title("Задание 1: функция потерь")
plt.xlabel("Эпоха")
plt.ylabel("Потери")
plt.show()

prediction = model.predict(np.array([[100.0]]), verbose=0)[0][0]
print(f"100 °F по модели: {prediction:.2f} K (по формуле: {(100 - 32) * 5 / 9 + 273.15:.2f} K)")

print("Веса слоя [вес, смещение]:", [w.tolist() for w in dense.get_weights()])


#ЗАДАНИЕ 2

repo_dir = GITHUB_URL.rstrip("/").split("/")[-1].removesuffix(".git")
if not os.path.isdir(repo_dir):
    subprocess.run(["git", "clone", GITHUB_URL], check=False)
if os.path.isdir(repo_dir):
    print("Файлы репозитория:", os.listdir(repo_dir))
else:
    print("Не удалось загрузить. Проверьте ссылку и что репозиторий публичный")


#ЗАДАНИЕ 3

plt.figure()
plt.pie([40, 25, 20, 15], labels=["Python", "JavaScript", "C++", "Java"], autopct="%1.1f%%")
plt.title("Круговая диаграмма: языки в группе")
plt.show()

grades = [[3, 4, 4, 5, 5, 3, 4], [2, 3, 3, 4, 5, 4, 3], [4, 5, 5, 4, 5, 3, 5]]
plt.figure()
plt.boxplot(grades)
plt.xticks([1, 2, 3], ["Математика", "Физика", "Информатика"])
plt.title("Boxplot: разброс оценок")
plt.show()

days = [1, 2, 3, 4, 5, 6, 7]
sleep = [7, 6, 7, 8, 6, 9, 10]
study = [6, 8, 7, 6, 7, 2, 1]
rest = [3, 2, 3, 3, 4, 7, 7]
plt.figure()
plt.stackplot(days, sleep, study, rest, labels=["Сон", "Учёба", "Отдых"])
plt.legend(loc="upper left")
plt.title("Stackplot: распорядок недели")
plt.xlabel("День")
plt.ylabel("Часы")
plt.show()


#ЗАДАНИЕ 4

print("Число Эйлера:", math.e)
print("Число Пи:", math.pi)
print("nan:", math.nan)
print(f"Факториал {JOURNAL_NUMBER}:", math.factorial(JOURNAL_NUMBER))
print(f"Наибольший общий делитель {JOURNAL_NUMBER} и {PHONE_MEMORY_GB}:",
      math.gcd(JOURNAL_NUMBER, PHONE_MEMORY_GB))


#ЗАДАНИЕ 1 с привилегиями))

t = np.linspace(0, 2 * np.pi, 200)
plt.figure(figsize=(6, 6))

plt.fill(3 * np.cos(t), 2.5 * np.sin(t), color="orange")

for side in (-1, 1):
    plt.fill([side * 2.7, side * 2.6, side * 0.9], [1.0, 4.0, 2.35], color="orange")
    plt.fill([side * 2.4, side * 2.35, side * 1.35], [1.8, 3.4, 2.35], color="pink")

    plt.fill(side * 1.2 + 0.6 * np.cos(t), 0.5 + 0.7 * np.sin(t), color="yellowgreen")
    plt.fill(side * 1.2 + 0.18 * np.cos(t), 0.5 + 0.55 * np.sin(t), color="black")
    plt.fill(side * 1.2 + 0.12 + 0.1 * np.cos(t), 0.75 + 0.1 * np.sin(t), color="white")

    for end_y in (-0.2, -0.8, -1.4):
        plt.plot([side * 0.9, side * 4.0], [-0.8, end_y], color="black", linewidth=1)

plt.fill([-0.3, 0.3, 0], [-0.4, -0.4, -0.75], color="deeppink")

s = np.linspace(np.pi, 2 * np.pi, 100)
plt.plot([0, 0], [-0.75, -1.1], color="black")
plt.plot(-0.4 + 0.4 * np.cos(s), -1.1 + 0.3 * np.sin(s), color="black")
plt.plot(0.4 + 0.4 * np.cos(s), -1.1 + 0.3 * np.sin(s), color="black")

plt.title("Котик")
plt.axis("equal")
plt.axis("off")
plt.show()


#ЗАДАНИЕ 2 с привилегиями))


(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

class_names = ["Футболка/топ", "Брюки", "Свитер", "Платье", "Пальто",
               "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок"]

print("Типы вещей:")
for i, name in enumerate(class_names):
    print(f"  {i}: {name}")

plt.figure(figsize=(12, 5))
for i, name in enumerate(class_names):
    index = np.where(train_labels == i)[0][0]
    plt.subplot(2, 5, i + 1)
    plt.imshow(train_images[index], cmap="gray_r")
    plt.title(name)
    plt.axis("off")
plt.suptitle("Все типы вещей")
plt.tight_layout()
plt.show()

train_images = train_images / 255.0
test_images = test_images / 255.0

fashion_model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
fashion_model.compile(optimizer="adam",
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

fashion_history = fashion_model.fit(train_images, train_labels, epochs=10, validation_split=0.1)

test_loss, test_acc = fashion_model.evaluate(test_images, test_labels, verbose=0)
print(f"Точность на тестовых данных: {test_acc:.2%}")

plt.figure()
plt.plot(fashion_history.history["accuracy"], label="обучение")
plt.plot(fashion_history.history["val_accuracy"], label="проверка")
plt.title("Точность модели")
plt.xlabel("Эпоха")
plt.ylabel("Точность")
plt.legend()
plt.show()

predictions = fashion_model.predict(test_images[:15], verbose=0)

plt.figure(figsize=(14, 9))
for i in range(15):
    predicted = np.argmax(predictions[i])
    real = test_labels[i]
    plt.subplot(3, 5, i + 1)
    plt.imshow(test_images[i], cmap="gray_r")
    plt.title(f"{class_names[predicted]} ({predictions[i][predicted]:.0%})\nверно: {class_names[real]}",
              color="green" if predicted == real else "red", fontsize=9)
    plt.axis("off")
plt.tight_layout()
plt.show()
