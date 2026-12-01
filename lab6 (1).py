# -*- coding: utf-8 -*-
"""
Лабораторная работа №6. Python, знакомство с библиотеками.

Запуск целиком:   python lab6.py
(нужны пакеты: numpy, matplotlib, scikit-learn; для Fashion MNIST ещё tensorflow)
Установка:        pip install numpy matplotlib scikit-learn tensorflow
"""


# ======================================================================
# Лабораторная работа №6

# Часть 1.

celsius = [[-67.0], [-34.0], [0], [34.0], [54.0], [67.0], [100]]
fahrenheit = [[-88.6], [-29.2], [32.0], [93.2], [129.2], [152.6], [212.0]]



import matplotlib.pyplot as plt

plt.figure(figsize=(15,8), dpi=50)
plt.scatter(celsius, fahrenheit, label='входные значения', color='green', marker='$f$');
plt.xlabel('celsius')
plt.ylabel('fahrenheit')
plt.legend()
plt.grid(True)
plt.show()



for c,f in zip(celsius, fahrenheit):
  print(f'цельсия{c}= фаренгейт {f}')


from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(celsius, fahrenheit)

print(lr.predict([[256], [123]]))

print(lr.coef_)

print(lr.intercept_)

celsius_test = [[-50], [10], [30], [20], [10], [70], [87]]
fahrenheit_test= lr.predict(celsius_test)

print(fahrenheit_test)


for c,f in zip(celsius_test, fahrenheit_test):
  print(f'цельсия {c} фаренгейта{f}' )

import numpy as np

x_range = np.arange(-70, 120)
y_range = x_range*1.8+32

plt.figure(figsize=(15,8), dpi=80)
plt.plot(x_range, y_range, label='уравнение', linewidth=1)
plt.scatter(celsius, fahrenheit, label='входные данные', color='green')
plt.scatter(celsius_test, fahrenheit_test, label=' предсказанное значение', color='blue')
plt.xlabel('Цельсия')
plt.ylabel('Фаренгейта')
plt.legend()
plt.grid(True)
plt.show()


# Часть 2. Самостоятельная работа
# Личные данные (замените на свои)

journal_number = 10     
phone_memory_gb = 256   
github_repo = 'https://github.com/Z3N1TS/--311.git'


# ======================================================================
# Задание 1. Фаренгейт → Кельвин

# Формула: K = (F − 32) / 1.8 + 273.15.

fahrenheit = [[-88.6], [-29.2], [32.0], [93.2], [129.2], [152.6], [212.0]]
kelvin_calc = [[round((f[0] - 32) / 1.8 + 273.15, 2)] for f in fahrenheit]
print(kelvin_calc)


# Заносим вычисленные данные вручную, как и в примере:

fahrenheit = [[-88.6], [-29.2], [32.0], [93.2], [129.2], [152.6], [212.0]]
kelvin = [[206.15], [239.15], [273.15], [307.15], [327.15], [340.15], [373.15]]

plt.figure(figsize=(15,8), dpi=50)
plt.scatter(fahrenheit, kelvin, label='входные значения', color='green', marker='$K$');
plt.xlabel('fahrenheit')
plt.ylabel('kelvin')
plt.legend()
plt.grid(True)
plt.show()

for f,k in zip(fahrenheit, kelvin):
  print(f'фаренгейт {f} = кельвин {k}')

lr_k = LinearRegression()
lr_k.fit(fahrenheit, kelvin)
print('предсказание для 256 и 123 °F:', lr_k.predict([[256], [123]]).ravel())
print('коэффициент:', lr_k.coef_, '(ожидаем 1/1.8 = %.4f)' % (1/1.8))
print('свободный член:', lr_k.intercept_)

fahrenheit_test_k = [[-40], [50], [86], [68], [32], [158], [200]]
kelvin_test = lr_k.predict(fahrenheit_test_k)
for f,k in zip(fahrenheit_test_k, kelvin_test):
  print(f'фаренгейта {f} кельвина {k.round(2)}')

x_range_f = np.arange(-100, 230)
y_range_k = (x_range_f - 32) / 1.8 + 273.15

plt.figure(figsize=(15,8), dpi=80)
plt.plot(x_range_f, y_range_k, label='уравнение', linewidth=1)
plt.scatter(fahrenheit, kelvin, label='входные данные', color='green')
plt.scatter(fahrenheit_test_k, kelvin_test, label='предсказанное значение', color='blue')
plt.xlabel('Фаренгейта')
plt.ylabel('Кельвина')
plt.legend()
plt.grid(True)
plt.show()


# ======================================================================
# Задание 2. Загрузка репозитория GitHub в блокнот

import subprocess, os
if not os.path.isdir('repo_311'):
    try:
        subprocess.run(['git', 'clone', github_repo, 'repo_311'], check=True)
    except Exception as e:
        print('Не удалось клонировать репозиторий (нужен установленный git и интернет):', e)
print('Содержимое репозитория:', os.listdir('repo_311') if os.path.isdir('repo_311') else 'нет')


# Задание 3.
# 1) Столбчатая диаграмма (bar)
subjects = ['Математика', 'Информатика', 'Физика', 'Английский', 'История']
scores = [78, 92, 65, 84, 71]

plt.figure(figsize=(9,5))
plt.bar(subjects, scores, color=['#4c72b0','#55a868','#c44e52','#8172b2','#ccb974'])
plt.title('Средний балл по предметам')
plt.ylabel('Балл')
plt.grid(axis='y', alpha=0.4)
plt.show()

# 2) Круговая диаграмма (pie)
activities = ['Учёба', 'Сон', 'Отдых', 'Дорога', 'Спорт']
hours = [7, 8, 5, 2, 2]

plt.figure(figsize=(7,7))
plt.pie(hours, labels=activities, autopct='%1.1f%%', startangle=90, explode=[0.05,0,0,0,0])
plt.title('Распределение времени в сутках')
plt.show()

# 3) Гистограмма (hist)
rng = np.random.default_rng(42)
heights = rng.normal(loc=175, scale=8, size=500)

plt.figure(figsize=(9,5))
plt.hist(heights, bins=20, color='#4c72b0', edgecolor='white')
plt.title('Распределение роста (500 человек, случайные данные)')
plt.xlabel('Рост, см')
plt.ylabel('Количество')
plt.grid(axis='y', alpha=0.4)
plt.show()


# ======================================================================
# Задание 4. Библиотека math

import math

print('Число Эйлера:', math.e)
print('Число Пи:', math.pi)
print('nan:', math.nan)
print(f'Факториал {journal_number}! =', math.factorial(journal_number))
print(f'НОД({journal_number}, {phone_memory_gb}) =', math.gcd(journal_number, phone_memory_gb))



# ======================================================================
#  Задание 5.

from matplotlib.patches import Ellipse, Polygon, Circle, Arc

fig, ax = plt.subplots(figsize=(8,8))
ax.set_xlim(-6, 6); ax.set_ylim(-7, 6); ax.set_aspect('equal'); ax.axis('off')
fur, dark, pink = '#f0a04b', '#7a4a1e', '#f4a6b5'

# хвост
t = np.linspace(0, 1, 100)
ax.plot(3.2 + 2.2*np.sin(t*3.2), -5 + 5*t, color=fur, lw=18, solid_capstyle='round', zorder=0)
# тело
ax.add_patch(Ellipse((0,-4), 7.5, 5.5, color=fur, zorder=1))
ax.add_patch(Ellipse((0,-4.4), 3.6, 3.6, color='#fbe3c4', zorder=2))
# лапки
for x in (-1.6, 1.6):
    ax.add_patch(Ellipse((x,-6.5), 2.0, 1.1, color=fur, ec=dark, lw=1.5, zorder=3))
# уши
ax.add_patch(Polygon([[-3.1,1.2],[-2.9,4.6],[-0.8,2.7]], color=fur, ec=dark, lw=2, zorder=2))
ax.add_patch(Polygon([[3.1,1.2],[2.9,4.6],[0.8,2.7]], color=fur, ec=dark, lw=2, zorder=2))
ax.add_patch(Polygon([[-2.6,1.9],[-2.5,3.8],[-1.3,2.7]], color=pink, zorder=3))
ax.add_patch(Polygon([[2.6,1.9],[2.5,3.8],[1.3,2.7]], color=pink, zorder=3))
# голова
ax.add_patch(Ellipse((0,0), 7, 5.6, color=fur, ec=dark, lw=2, zorder=3))
# полоски на лбу
for dx in (-0.8, 0, 0.8):
    ax.plot([dx, dx*1.2], [2.8, 1.8], color=dark, lw=3, zorder=4)
# глаза
for x in (-1.6, 1.6):
    ax.add_patch(Ellipse((x,0.5), 1.5, 1.7, color='white', ec=dark, lw=1.5, zorder=4))
    ax.add_patch(Ellipse((x,0.5), 0.55, 1.4, color='#2e7d32', zorder=5))
    ax.add_patch(Ellipse((x,0.5), 0.2, 1.1, color='black', zorder=6))
    ax.add_patch(Circle((x+0.15,0.9), 0.12, color='white', zorder=7))
# нос и рот
ax.add_patch(Polygon([[-0.4,-0.5],[0.4,-0.5],[0,-1.0]], color=pink, ec=dark, lw=1.5, zorder=5))
ax.plot([0,0],[-1.0,-1.4], color=dark, lw=2, zorder=5)
ax.add_patch(Arc((-0.6,-1.4), 1.2, 0.9, theta1=180, theta2=360, color=dark, lw=2, zorder=5))
ax.add_patch(Arc(( 0.6,-1.4), 1.2, 0.9, theta1=180, theta2=360, color=dark, lw=2, zorder=5))
# усы
for s in (-1, 1):
    for dy in (-0.9, -1.3, -1.7):
        ax.plot([s*1.0, s*3.9], [-1.0, -1.0+(dy+1.3)*1.3+dy*0.2], color=dark, lw=1.3, zorder=5)
ax.set_title('Котик (matplotlib)', fontsize=16)
plt.show()


# ======================================================================
# Задание 6. 

try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print('TensorFlow не установлен: часть с Fashion MNIST пропущена. Установите: pip install tensorflow')

if HAS_TF:

    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    class_names = ['Футболка', 'Брюки', 'Свитер', 'Платье', 'Пальто',
                   'Сандалия', 'Рубашка', 'Кроссовок', 'Сумка', 'Ботинок']
    print('Обучающая выборка:', x_train.shape, '| тестовая:', x_test.shape)

if HAS_TF:
    plt.figure(figsize=(14,6))
    for i in range(10):
        idx = np.where(y_train == i)[0][0]
        plt.subplot(2, 5, i+1)
        plt.imshow(x_train[idx], cmap='gray')
        plt.title(f'{i}: {class_names[i]}')
        plt.axis('off')
    plt.show()


if HAS_TF:
    x_train, x_test = x_train / 255.0, x_test / 255.0

    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(28, 28)),   
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    history = model.fit(x_train, y_train, epochs=10, validation_split=0.1)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print('Точность на тестовых данных:', test_acc)


if HAS_TF:
    predictions = model.predict(x_test[:10])

    plt.figure(figsize=(14,6))
    for i in range(10):
        pred = np.argmax(predictions[i])
        plt.subplot(2, 5, i+1)
        plt.imshow(x_test[i], cmap='gray')
        plt.title(f'Модель: {class_names[pred]}\nНа деле: {class_names[y_test[i]]}',
                  color='green' if pred == y_test[i] else 'red', fontsize=10)
        plt.axis('off')
    plt.show()
