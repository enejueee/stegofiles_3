# -*- coding: utf-8 -*-
"""
Steganography Analyzer - Single File Version (PySide6)
Добавлены:
 - LSB извлечение текста
 - "AI" классификатор (логистическая регрессия, обучается на синтетике)
Комментарии написаны простым стилем, как будто студент оставил заметки :)
"""

import sys
import os
from pathlib import Path
import shutil
import io
import math
import random

import numpy as np
from PIL import Image
from pdf2image import convert_from_path

# PySide6 вместо PyQt5
from PySide6 import QtWidgets, QtGui, QtCore

# ML библиотека для простого классификатора
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Папка для извлечённых изображений
EXTRACT_FOLDER = "extracted_images"

# -----------------------------
# Вспомогательные утилиты
# -----------------------------

def ensure_extract_folder():
    if os.path.exists(EXTRACT_FOLDER):
        shutil.rmtree(EXTRACT_FOLDER)
    os.makedirs(EXTRACT_FOLDER)

def image_to_array_gray(path):
    """Открыть изображение и вернуть grayscale numpy array (float32)."""
    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.float32)
    return arr

def image_to_array_rgb(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)

def entropy_of_array(arr):
    """Энтропия распределения значений 0..255 (для серого канала)."""
    hist, _ = np.histogram(arr.flatten(), bins=256, range=(0, 255))
    probs = hist / hist.sum() if hist.sum() > 0 else hist
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs + 1e-12))

# -----------------------------
# Класс реального стегоанализа
# (старался писать комменты по-простому)
# -----------------------------

class RealSteganalysis:
    """
    Тут мы делаем анализ изображения: LSB, корреляции, метрики,
    + LSB-извлечение текста, + "AI" классификатор.
    Я — студент, поэтому комменты простые и честные :)
    """

    # Кеш классификатора (обучаем один раз по требованию)
    _ai_model = None
    _ai_scaler = None

    @staticmethod
    def analyze_image_comprehensive(image_path):
        """Собираем всё в кучу и возвращаем результат"""
        results = []

        # LSB анализ и попытка извлечения текста
        lsb_res = RealSteganalysis.extract_lsb_data(image_path)
        results.append(lsb_res)

        # Анализ корреляций (доработанный)
        corr_res = RealSteganalysis.analyze_pixel_correlations(image_path)
        results.append(corr_res)

        # Метаданные (упрощённо)
        meta_res = RealSteganalysis.extract_metadata(image_path)
        results.append(meta_res)

        # Доп. метрики / гистограмма
        hist_res = RealSteganalysis.analyze_histogram_simple(image_path)
        results.append(hist_res)

        # AI-классификатор (вероятность)
        ai_prob, ai_note = RealSteganalysis.ai_predict(image_path)
        results.append({
            'method': 'AI-классификатор',
            'status': f'Вероятность: {ai_prob*100:.1f}%',
            'found': ai_prob > 0.5,
            'data': [f"ai_prob={ai_prob:.3f}", ai_note]
        })

        # Общий статус — считаем "найдено", если LSB нашёл текст или AI уверен
        found = lsb_res.get('found', False) or (ai_prob > 0.75) or corr_res.get('found', False)

        overall_status = "ОБНАРУЖЕНЫ СКРЫТЫЕ ДАННЫЕ!" if found else "Скрытых данных не найдено"

        return {
            'found': found,
            'status': overall_status,
            'results': results
        }

    # -----------------------------
    # LSB: извлечение текста + простая детекция
    # -----------------------------
    @staticmethod
    def extract_lsb_data(image_path, max_bits=200000):
        """
        Пробуем восстановить текстовую информацию из младших битов.
        Алгоритм:
         - читаем LSB каждого цветового канала подряд
         - собираем биты в байты, пытаемся декодировать как ASCII/UTF-8
         - ищем осмысленные подпоследовательности (печатаемые символы, ключевые слова)
        Результат: show найденные строки, флаг found если что-то правдоподобное.
        """

        try:
            arr = image_to_array_rgb(image_path)  # uint8 HxWx3
            h, w, c = arr.shape

            # берём LSB всех каналов
            bits = []
            total_pixels = h * w
            max_pixels = min(total_pixels, max_bits // 3)  # ограничиваем
            # Проходим по первым пикселям (строго последовательный порядок)
            idx = 0
            for i in range(max_pixels):
                y = i // w
                x = i % w
                if y >= h:
                    break
                pixel = arr[y, x]  # [R,G,B]
                bits.append(pixel[0] & 1)
                bits.append(pixel[1] & 1)
                bits.append(pixel[2] & 1)
                idx += 1

            # Собираем в байты
            bytes_list = []
            for i in range(0, len(bits) - 7, 8):
                byte = 0
                for b in bits[i:i+8]:
                    byte = (byte << 1) | int(b)
                bytes_list.append(byte)
            data = bytes(bytes_list)

            # Попытки декодировать
            found_texts = []

            # Попробуем декодировать как utf-8 и как ascii
            try:
                text = data.decode('utf-8', errors='ignore')
                # вытаскиваем длинные печатаемые последовательности
                sequences = [m.group(0) for m in __import__('re').finditer(r'[ -~]{8,}', text)]
                if sequences:
                    for s in sequences:
                        # считаем, что это реально — если есть ключевые слова
                        if RealSteganalysis._looks_like_hidden_data(s):
                            found_texts.append(s[:500])
            except Exception:
                pass

            # Доп. проверка ascii
            if not found_texts:
                try:
                    text2 = data.decode('latin-1', errors='ignore')
                    sequences = [m.group(0) for m in __import__('re').finditer(r'[ -~]{10,}', text2)]
                    if sequences:
                        for s in sequences:
                            if RealSteganalysis._looks_like_hidden_data(s):
                                found_texts.append(s[:500])
                except:
                    pass

            found = len(found_texts) > 0

            return {
                'method': 'LSB анализ и извлечение',
                'status': 'Текст найден' if found else 'Текст не найден',
                'found': found,
                'data': found_texts if found_texts else [f"LSB битов собрано: {len(bits)}"]
            }
        except Exception as e:
            return {
                'method': 'LSB анализ и извлечение',
                'status': f'Ошибка: {str(e)[:80]}',
                'found': False,
                'data': []
            }

    @staticmethod
    def _looks_like_hidden_data(text):
        """
        Простая эвристика, что строка может быть скрытой:
         - содержит ключевые слова: secret, key, password, flag, stego, BEGIN, ----- и т.д.
         - либо содержит много пробелов и букв (чтобы не ловить случайный шум)
        """
        if not text or len(text) < 8:
            return False
        t = text.lower()
        keywords = ['secret', 'password', 'key', 'flag', 'stego', 'begin', '-----', 'ctf', 'token']
        if any(k in t for k in keywords):
            return True
        alpha = sum(1 for ch in text if ch.isalpha())
        spaces = sum(1 for ch in text if ch.isspace())
        if alpha / max(1, len(text)) > 0.5 and spaces >= 1 and len(text) > 12:
            return True
        return False

    # -----------------------------
    # Метаданные (упрощённо)
    # -----------------------------
    @staticmethod
    def extract_metadata(image_path):
        """
        Проверяем EXIF-атрибуты — простая проверка.
        """
        try:
            img = Image.open(image_path)
            exif = None
            if hasattr(img, '_getexif'):
                exif = img._getexif()
            findings = []
            if exif:
                # несколько подозрительных тегов, которых обычно нет
                for k, v in exif.items():
                    try:
                        vs = str(v)
                        if len(vs) > 200 or 'base64' in vs.lower():
                            findings.append(f"Tag {k}: {vs[:200]}...")
                    except:
                        continue
            return {
                'method': 'Метаданные',
                'status': 'Есть подозрительные поля' if findings else 'Метаданные проверены',
                'found': bool(findings),
                'data': findings if findings else []
            }
        except Exception as e:
            return {'method': 'Метаданные', 'status': f'Ошибка: {e}', 'found': False, 'data': []}

    # -----------------------------
    # Анализ корреляций между пикселями
    # (улучшенный, более стабильный)
    # -----------------------------
    @staticmethod
    def analyze_pixel_correlations(image_path, sample_size=50000):
        """
        Улучшил метод корреляции:
         - преобразую в grayscale
         - выбираю случайную выборку пар соседних пикселей, чтобы статистика была репрезентативной
         - считаю корреляции Пирсона для горизонтали, вертикали, диагонали
         - даю более гибкие пороги и возвращаю метрики
        Комментарии простые — "студенческие".
        """
        try:
            arr = image_to_array_gray(image_path)  # float32
            h, w = arr.shape

            # Если очень маленькое изображение — не анализируем
            if h * w < 4:
                return {
                    'method': 'Анализ пиксельных корреляций',
                    'status': 'Маленькое изображение',
                    'found': False,
                    'metrics': {},
                    'data': []
                }

            # Функция для корелляции Пирсона по парным срезам
            def pearson_corr(a, b):
                a_flat = a.flatten()
                b_flat = b.flatten()
                # отбросим одинаковые индексы на случай проблем
                if a_flat.size == 0 or b_flat.size == 0:
                    return 0.0
                # нормируем
                a_m = a_flat.mean()
                b_m = b_flat.mean()
                a_c = a_flat - a_m
                b_c = b_flat - b_m
                num = (a_c * b_c).sum()
                den = math.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()) + 1e-12
                return float(num / den)

            # Для экономии времени сэмплируем позиции
            max_pairs = min(sample_size, (h * (w - 1)) + ((h - 1) * w) + ((h - 1) * (w - 1)))
            # генерим индексы
            ys = np.random.randint(0, h, size=max_pairs)
            xs = np.random.randint(0, w, size=max_pairs)

            # Собираем пары для горизонтали (x, x+1)
            hor_a = []
            hor_b = []
            ver_a = []
            ver_b = []
            diag_a = []
            diag_b = []

            for y, x in zip(ys, xs):
                # горизонталь
                if x + 1 < w:
                    hor_a.append(arr[y, x])
                    hor_b.append(arr[y, x + 1])
                # вертикаль
                if y + 1 < h:
                    ver_a.append(arr[y, x])
                    ver_b.append(arr[y + 1, x])
                # диагональ
                if (x + 1 < w) and (y + 1 < h):
                    diag_a.append(arr[y, x])
                    diag_b.append(arr[y + 1, x + 1])

            # Преобразуем в np.array
            hor_a = np.array(hor_a); hor_b = np.array(hor_b)
            ver_a = np.array(ver_a); ver_b = np.array(ver_b)
            diag_a = np.array(diag_a); diag_b = np.array(diag_b)

            # Считаем корреляции (защищаемся от пустых массивов)
            corr_h = pearson_corr(hor_a, hor_b) if hor_a.size > 10 else 0.0
            corr_v = pearson_corr(ver_a, ver_b) if ver_a.size > 10 else 0.0
            corr_d = pearson_corr(diag_a, diag_b) if diag_a.size > 10 else 0.0

            # Порог — настраиваемый, если корреляция ниже 0.85 => подозрительно
            suspicious = (corr_h < 0.85) or (corr_v < 0.85) or (corr_d < 0.65)

            return {
                'method': 'Анализ пиксельных корреляций',
                'status': 'Аномалии обнаружены' if suspicious else 'Корреляции в норме',
                'found': suspicious,
                'metrics': {
                    'horizontal_correlation': corr_h,
                    'vertical_correlation': corr_v,
                    'diagonal_correlation': corr_d
                },
                'data': [
                    f"corr_h={corr_h:.3f}",
                    f"corr_v={corr_v:.3f}",
                    f"corr_d={corr_d:.3f}"
                ]
            }
        except Exception as e:
            return {'method': 'Анализ пиксельных корреляций', 'status': f'Ошибка: {e}', 'found': False, 'metrics': {}, 'data': []}

    # -----------------------------
    # Простая гистограмма / энтропия
    # -----------------------------
    @staticmethod
    def analyze_histogram_simple(image_path):
        try:
            arr = image_to_array_gray(image_path)
            ent = entropy_of_array(arr)
            # пиковый коэффициент
            hist, _ = np.histogram(arr.flatten(), bins=256, range=(0,255))
            if hist.mean() == 0:
                peak_ratio = 0
            else:
                peak_ratio = hist.max() / (hist.mean() + 1e-12)
            suspicious = ent > 7.8 or peak_ratio > 6.0
            return {
                'method': 'Гистограмма/энтропия',
                'status': 'Аномалии в гистограмме' if suspicious else 'Гистограмма нормальная',
                'found': suspicious,
                'data': [f"entropy={ent:.3f}", f"peak_ratio={peak_ratio:.2f}"]
            }
        except Exception as e:
            return {'method': 'Гистограмма/энтропия', 'status': f'Ошибка: {e}', 'found': False, 'data': []}

    # -----------------------------
    # AI классификатор (обучаем на синтетике)
    # -----------------------------
    @staticmethod
    def _generate_synthetic_example(width=128, height=128, with_stego=False):
        """
        Генерим простое изображение: гладкий градиент + шум.
        Если with_stego=True — встраиваем короткую ASCII-строку в LSB.
        Это не идеально, но достаточно для обучения простого классификатора.
        """
        # базовый градиент
        xs = np.linspace(0, 255, width, dtype=np.uint8)
        ys = np.linspace(0, 255, height, dtype=np.uint8)
        gx = np.tile(xs, (height, 1))
        gy = np.tile(ys[:, None], (1, width))
        base = ((gx.astype(int) + gy.astype(int)) // 2).astype(np.uint8)

        # добавим небольшой гауссов шум
        noise = np.random.normal(0, 8, size=(height, width)).astype(np.int32)
        img = np.clip(base.astype(np.int32) + noise, 0, 255).astype(np.uint8)

        # если хотим стего — встраиваем простую строку в LSB последовательность
        if with_stego:
            msg = b"secret=STEGOTEST;key=abc123"  # пример сообщения
            bits = []
            for byte in msg:
                for i in range(8):
                    bits.append((byte >> (7 - i)) & 1)
            # повтаряем bits по всему изображению или пока есть
            flat = img.flatten()
            for i, b in enumerate(bits):
                if i >= flat.size:
                    break
                flat[i] = (flat[i] & 0xFE) | b  # записали LSB
            img = flat.reshape((height, width))
        return img

    @staticmethod
    def _extract_features_for_ml_from_array(gray_arr):
        """Делаем вектор признаков из grayscale изображения"""
        # признаков немного: LSB-распределение, корреляции (на подвыборке), энтропия, peak_ratio
        flat = gray_arr.flatten().astype(np.uint8)

        # LSB ratio
        lsb = flat & 1
        lsb_ratio = lsb.sum() / max(1, lsb.size)

        # entropy
        hist, _ = np.histogram(flat, bins=256, range=(0,255))
        probs = hist / (hist.sum() + 1e-12)
        probs = probs[probs > 0]
        ent = -np.sum(probs * np.log2(probs + 1e-12))

        # peak ratio
        peak_ratio = hist.max() / (hist.mean() + 1e-12)

        # simple correlation: corr between adjacent pixels in flattened array
        if flat.size > 1:
            corr = np.corrcoef(flat[:-1], flat[1:])[0,1]
            if np.isnan(corr):
                corr = 0.0
        else:
            corr = 0.0

        return [lsb_ratio, ent, peak_ratio, float(corr)]

    @staticmethod
    def _train_ai_model(n_samples=200):
        """
        Обучаем простую логистическую регрессию на синтетике.
        Берём n_samples/2 "чистых" и n_samples/2 "со стего".
        """
        X = []
        y = []
        for i in range(n_samples):
            with_stego = i >= (n_samples // 2)
            img = RealSteganalysis._generate_synthetic_example(width=128, height=128, with_stego=with_stego)
            feats = RealSteganalysis._extract_features_for_ml_from_array(img)
            X.append(feats)
            y.append(1 if with_stego else 0)

        X = np.array(X)
        y = np.array(y)

        # простая стандартизация + модель
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=500)
        model.fit(Xs, y)

        # сохраним в кеш
        RealSteganalysis._ai_model = model
        RealSteganalysis._ai_scaler = scaler

        # возвращаем качество на обучении (чтобы было видно)
        score = model.score(Xs, y)
        return score

    @staticmethod
    def ai_predict(image_path):
        """
        Предсказание на текущем изображении. Если модель не обучена — обучаем.
        Возвращает (probability_of_stego, note)
        """
        try:
            if RealSteganalysis._ai_model is None:
                # тренируем модель — замечание: это студентский хак, но работает
                score = RealSteganalysis._train_ai_model(n_samples=300)
                note = f"AI обучен на синтетике (acc≈{score:.2f})"
            else:
                note = "AI модель готова"

            # получаем фичи изображения
            arr = image_to_array_gray(image_path).astype(np.uint8)
            feats = RealSteganalysis._extract_features_for_ml_from_array(arr)
            Xs = RealSteganalysis._ai_scaler.transform([feats])
            prob = float(RealSteganalysis._ai_model.predict_proba(Xs)[0,1])
            return prob, note
        except Exception as e:
            return 0.0, f"AI error: {e}"

# -----------------------------
# PDF Processor (pdf2image)
# -----------------------------
class PDFProcessor:
    @staticmethod
    def extract_images_from_pdf(pdf_path):
        """
        Берём страницы pdf как изображения через pdf2image.
        Сохраним их в папку EXTRACT_FOLDER.
        """
        ensure_extract_folder()
        pages = convert_from_path(pdf_path)
        out = []
        for i, page in enumerate(pages):
            fname = os.path.join(EXTRACT_FOLDER, f"page_{i+1}.png")
            page.save(fname)
            out.append(fname)
        return out

    @staticmethod
    def analyze_extracted_images():
        """
        Анализ всех изображений в папке EXTRACT_FOLDER.
        Возвращаем список результатов с метаданными.
        """
        out = []
        files = sorted([f for f in os.listdir(EXTRACT_FOLDER) if f.lower().endswith(('.png','.jpg','.jpeg'))])
        for f in files:
            path = os.path.join(EXTRACT_FOLDER, f)
            result = RealSteganalysis.analyze_image_comprehensive(path)
            size = Image.open(path).size
            # page извлекаем из имени page_N.png
            page = 0
            try:
                page = int(Path(f).stem.split('_')[1])
            except:
                page = 0
            out.append({
                'page': page,
                'index': 1,
                'path': path,
                'size': size,
                'analysis': result
            })
        return out

# -----------------------------
# GUI: диалоги и основное окно
# -----------------------------

class SingleImageAnalysisDialog(QtWidgets.QDialog):
    """Диалог показа анализа одного изображения"""
    def __init__(self, analysis_result, image_path, parent=None):
        super().__init__(parent)
        self.analysis_result = analysis_result
        self.image_path = image_path
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Анализ: {Path(self.image_path).name}")

        # окно шире, но заметно ниже
        self.resize(550, 380)

        # ====== ВНЕШНИЙ layout ======
        outer_layout = QtWidgets.QVBoxLayout(self)

        # ====== Scroll area ======
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        outer_layout.addWidget(scroll)

        # ====== Контейнер внутри скролла ======
        content = QtWidgets.QWidget()
        scroll.setWidget(content)

        layout = QtWidgets.QVBoxLayout(content)

        # ====== Header с превью ======
        header = QtWidgets.QHBoxLayout()
        preview = QtWidgets.QLabel()

        pix = QtGui.QPixmap(self.image_path)
        if not pix.isNull():
            preview.setPixmap(pix.scaled(260, 180, QtCore.Qt.KeepAspectRatio))

        header.addWidget(preview)

        info = QtWidgets.QLabel(
            f"Файл: {Path(self.image_path).name}\n"
            f"Размер: {os.path.getsize(self.image_path) / 1024:.1f} KB\n"
            f"Разрешение: {pix.width()}x{pix.height()}"
        )
        info.setStyleSheet("font-weight: bold;")
        header.addWidget(info)
        layout.addLayout(header)

        # ====== Общий статус ======
        status = QtWidgets.QLabel(self.analysis_result.get('status', 'Неизвестно'))
        status.setAlignment(QtCore.Qt.AlignCenter)
        if self.analysis_result.get('found'):
            status.setStyleSheet("color: red; font-weight: bold; font-size: 14pt; background:#FFEAEA; padding:6px;")
        else:
            status.setStyleSheet("color: green; font-weight: bold; font-size: 14pt; background:#F0FFF0; padding:6px;")
        layout.addWidget(status)

        # ====== Подробности ======
        for res in self.analysis_result.get('results', []):
            box = QtWidgets.QGroupBox(f"{res.get('method')}: {res.get('status')}")
            v = QtWidgets.QVBoxLayout()

            # данные
            for d in res.get('data', []):
                te = QtWidgets.QPlainTextEdit(str(d))
                te.setReadOnly(True)
                te.setMaximumHeight(70)  # ограничиваем
                v.addWidget(te)

            # метрики
            metrics = res.get('metrics', {})
            if metrics:
                mtxt = "\n".join([
                    f"{k}: {val:.4f}" if isinstance(val, float) else f"{k}: {val}"
                    for k, val in metrics.items()
                ])
                lbl = QtWidgets.QLabel(mtxt)
                lbl.setStyleSheet("color: #555; font-size: 10pt;")
                v.addWidget(lbl)

            box.setLayout(v)
            layout.addWidget(box)

        # ====== Кнопки ======
        btn_layout = QtWidgets.QHBoxLayout()
        save_btn = QtWidgets.QPushButton("💾 Сохранить отчет")
        save_btn.clicked.connect(self.save_report)
        btn_layout.addWidget(save_btn)

        close_btn = QtWidgets.QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

        self.setLayout(outer_layout)

    def save_report(self):
        """Сохранение простого текстового отчёта"""
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Сохранить отчет", f"report_{Path(self.image_path).stem}.txt", "Text Files (*.txt)")
        if not fn:
            return
        try:
            with open(fn, 'w', encoding='utf-8') as f:
                f.write(f"Отчет анализа: {Path(self.image_path).name}\n")
                f.write(f"Путь: {self.image_path}\n")
                f.write(f"Статус: {self.analysis_result.get('status')}\n\n")
                for res in self.analysis_result.get('results', []):
                    f.write(f"--- {res.get('method')} ---\n")
                    f.write(f"Статус: {res.get('status')}\n")
                    for d in res.get('data', []):
                        f.write(str(d) + "\n")
                    f.write("\n")
            QtWidgets.QMessageBox.information(self, "Готово", f"Отчёт сохранён: {fn}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить отчёт: {e}")

class ExtractionResultsDialog(QtWidgets.QDialog):
    """Диалог с таблицей результатов по PDF"""
    def __init__(self, analysis_results, pdf_name, parent=None):
        super().__init__(parent)
        self.analysis_results = analysis_results
        self.pdf_name = pdf_name
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Результаты анализа: {self.pdf_name}")
        self.resize(800, 500)  # окно делаем компактнее

        layout = QtWidgets.QVBoxLayout()

        stats = QtWidgets.QLabel(
            f"PDF: {self.pdf_name}\n"
            f"Извлечено: {len(self.analysis_results)} изображений\n"
            f"Подозрительных: {len([r for r in self.analysis_results if r['analysis']['found']])}"
        )
        stats.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(stats)

        table = QtWidgets.QTableWidget()
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["Страница", "Изобр.", "Размер", "Статус", "Найдено"])
        table.setRowCount(len(self.analysis_results))

        table.setMaximumHeight(400)  # таблица не раздувает окно
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        table.setWordWrap(False)

        for i, r in enumerate(self.analysis_results):
            table.setItem(i, 0, QtWidgets.QTableWidgetItem(str(r.get('page'))))
            table.setItem(i, 1, QtWidgets.QTableWidgetItem(str(r.get('index'))))

            size = r.get('size', (0, 0))
            table.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{size[0]}x{size[1]}"))

            st = r['analysis'].get('status', '')
            item = QtWidgets.QTableWidgetItem(st)
            if r['analysis'].get('found'):
                item.setBackground(QtGui.QColor(255, 200, 200))
            table.setItem(i, 3, item)

            # Ограничиваем вывод данных
            found_data = []
            for method in r['analysis'].get('results', []):
                if method.get('data'):
                    found_data.extend([str(x) for x in method['data']])

            # Берём только одну строку и обрезаем
            if found_data:
                text = found_data[0]
                if len(text) > 40:
                    text = text[:40] + "..."
            else:
                text = ""

            table.setItem(i, 4, QtWidgets.QTableWidgetItem(text))

        table.resizeColumnsToContents()
        layout.addWidget(table)

        # Двойной клик — открыть детали
        def on_double(idx):
            row = idx.row()
            if 0 <= row < len(self.analysis_results):
                rec = self.analysis_results[row]
                dlg = SingleImageAnalysisDialog(rec['analysis'], rec['path'], self)
                dlg.exec()

        table.doubleClicked.connect(on_double)

        # Кнопка закрытия
        btn = QtWidgets.QPushButton("Закрыть")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)

        self.setLayout(layout)


# -----------------------------
# Главное окно приложения
# -----------------------------
class SteganoApp:
    def __init__(self):
        self.app = QtWidgets.QApplication(sys.argv)
        self.app.setStyleSheet("""
            QWidget {
                background-color: #FFFFFF;
                color: #000000;
            }
        """)
        self.window = QtWidgets.QWidget()
        self.window.resize(700, 500)
        self.window.setWindowTitle("Steganography Analyzer (PySide6)")
        self.current_file_path = None
        self.init_ui()
        self.window.show()
        sys.exit(self.app.exec())

    def init_ui(self):
        layout = QtWidgets.QVBoxLayout()

        title = QtWidgets.QLabel("АНАЛИЗАТОР СКРЫТЫХ ДАННЫХ")
        title.setAlignment(QtCore.Qt.AlignCenter)
        title.setStyleSheet("font-size: 20pt; font-weight: bold; color: #3a3a3a;")
        layout.addWidget(title)

        desc = QtWidgets.QLabel("LSB извлечение • Корреляции • AI-классификатор (обучается на синтетике)")
        desc.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(desc)

        # кнопки выбора
        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_pdf = QtWidgets.QPushButton("📄 Выбрать PDF")
        self.btn_pdf.clicked.connect(self.select_pdf)
        btn_layout.addWidget(self.btn_pdf)

        self.btn_img = QtWidgets.QPushButton("🖼 Выбрать изображение")
        self.btn_img.clicked.connect(self.select_image)
        btn_layout.addWidget(self.btn_img)

        layout.addLayout(btn_layout)

        # инфо
        self.file_info = QtWidgets.QLabel("Файл не выбран")
        self.file_info.setAlignment(QtCore.Qt.AlignCenter)
        self.file_info.setStyleSheet("padding:8px; background:#f5f5f5;")
        layout.addWidget(self.file_info)

        # превью
        self.preview = QtWidgets.QLabel()
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumSize(420, 240)
        layout.addWidget(self.preview)

        # кнопка анализ
        self.btn_analyze = QtWidgets.QPushButton("🔍 Начать анализ")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.analyze_file)
        layout.addWidget(self.btn_analyze)

        # тул-зона: кнопка обучения AI вручную
        self.btn_train_ai = QtWidgets.QPushButton("⚙️ Обучить AI (ручной запуск)")
        self.btn_train_ai.clicked.connect(self.train_ai_manual)
        layout.addWidget(self.btn_train_ai)

        self.window.setLayout(layout)

    def select_pdf(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, "Выберите PDF", "", "PDF Files (*.pdf)")
        if not path:
            return
        self.current_file_path = path
        self.file_info.setText(f"PDF: {Path(path).name} ({os.path.getsize(path)/1024:.1f} KB)")
        self.preview.clear()
        self.btn_analyze.setEnabled(True)

    def select_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, "Выберите изображение", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff)")
        if not path:
            return
        self.current_file_path = path
        self.file_info.setText(f"Image: {Path(path).name} ({os.path.getsize(path)/1024:.1f} KB)")
        pix = QtGui.QPixmap(path)
        if not pix.isNull():
            self.preview.setPixmap(pix.scaled(self.preview.width(), self.preview.height(), QtCore.Qt.KeepAspectRatio))
        self.btn_analyze.setEnabled(True)

    def analyze_file(self):
        if not self.current_file_path:
            return
        is_pdf = self.current_file_path.lower().endswith('.pdf')
        if is_pdf:
            # извлекаем страницы
            try:
                pages = PDFProcessor.extract_images_from_pdf(self.current_file_path)
                results = PDFProcessor.analyze_extracted_images()
                dlg = ExtractionResultsDialog(results, Path(self.current_file_path).name, self.window)
                dlg.exec()
            except Exception as e:
                QtWidgets.QMessageBox.warning(self.window, "Ошибка", f"Не удалось обработать PDF: {e}")
        else:
            # одиночное изображение
            try:
                res = RealSteganalysis.analyze_image_comprehensive(self.current_file_path)
                dlg = SingleImageAnalysisDialog(res, self.current_file_path, self.window)
                dlg.exec()
            except Exception as e:
                QtWidgets.QMessageBox.warning(self.window, "Ошибка", f"Не удалось проанализировать изображение: {e}")

    def train_ai_manual(self):
        """Ручной запуск обучения AI (если хотите знать, сколько времени заняло)."""
        dlg = QtWidgets.QMessageBox(self.window)
        dlg.setWindowTitle("Обучение AI")
        dlg.setText("Запустить обучение AI на синтетических данных? Это займет пару секунд.")
        dlg.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        if dlg.exec() == QtWidgets.QMessageBox.Yes:
            try:
                score = RealSteganalysis._train_ai_model(n_samples=400)
                QtWidgets.QMessageBox.information(self.window, "AI обучен", f"Обучено. Примерная точность на синтетике: {score:.2f}")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self.window, "Ошибка", f"Ошибка при обучении AI: {e}")

# -----------------------------
# Запуск
# -----------------------------
if __name__ == "__main__":
    # небольшой стартовый чек
    print("Steganography Analyzer запущен. PySide6 GUI стартует...")
    SteganoApp()
