import sys
import numpy as np
from PIL import Image
import os
from PyQt5 import QtWidgets, QtGui, QtCore
import fitz  # PyMuPDF
from pathlib import Path
import struct
import base64
import re
import warnings
import shutil

# Подавляем предупреждения PyQt5
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Папка для извлеченных изображений
EXTRACT_FOLDER = "extracted_images"


class RealSteganalysis:
    @staticmethod
    def extract_lsb_data(image_path):
        """Анализ LSB - ищем только реальные скрытые данные"""
        try:
            img = Image.open(image_path)
            # Для LSB анализа лучше работать с исходными данными
            if img.mode != 'RGB':
                img = img.convert('RGB')

            pixels = np.array(img)
            height, width, channels = pixels.shape

            # Анализируем только первые 10000 пикселей для скорости
            lsb_data = ""
            pixel_count = min(10000, height * width)

            for i in range(0, pixel_count):
                row = i // width
                col = i % width
                if row < height and col < width:
                    for k in range(channels):
                        lsb_data += str(pixels[row, col, k] & 1)

            results = []

            # 1. Ищем текст в LSB с высокой достоверностью
            text_data = RealSteganalysis._find_high_confidence_text(lsb_data)
            if text_data:
                results.append(("Текст в LSB", text_data))

            # 2. Ищем файлы с полными сигнатурами
            file_data = RealSteganalysis._find_complete_files(lsb_data)
            if file_data:
                results.append(("Файлы в LSB", file_data))

            # 3. Ищем валидные Base64 данные
            b64_data = RealSteganalysis._find_valid_base64(lsb_data)
            if b64_data:
                results.append(("Base64 в LSB", b64_data))

            # Считаем данные обнаруженными только если есть ВСЕ условия:
            # 1. Есть реальные находки
            # 2. Находки имеют значительный размер
            # 3. Находки выглядят осмысленно
            has_real_findings = False
            if results:
                # Проверяем каждую находку на достоверность
                for method_name, data in results:
                    if data and any(len(str(item)) > 10 for item in data):
                        has_real_findings = True
                        break

            return {
                'found': has_real_findings,
                'data': results,
                'status': "ДАННЫЕ В LSB ОБНАРУЖЕНЫ" if has_real_findings else "LSB чист"
            }

        except Exception as e:
            return {'error': str(e), 'found': False}

    @staticmethod
    def _find_high_confidence_text(lsb_data):
        """Ищет текст с высокой уверенностью в обнаружении"""
        if len(lsb_data) < 80:  # Минимум 80 бит для разумного текста
            return None

        found_texts = []

        # Пробуем только 8-бит ASCII (самый надежный)
        text = ""
        valid_sequence = 0

        for i in range(0, len(lsb_data) - 7, 8):
            try:
                byte_bits = lsb_data[i:i + 8]
                if len(byte_bits) != 8:
                    continue

                char_code = int(byte_bits, 2)

                # Только печатные ASCII символы
                if 32 <= char_code <= 126:
                    char = chr(char_code)
                    text += char
                    valid_sequence += 1
                else:
                    # Сохраняем только последовательности из 10+ символов
                    if valid_sequence >= 10 and RealSteganalysis._is_high_confidence_text(text):
                        # Проверяем, что это не случайный шум
                        if RealSteganalysis._text_entropy(text) > 3.0:  # Достаточная энтропия
                            found_texts.append(text)
                    text = ""
                    valid_sequence = 0

            except:
                if valid_sequence >= 10 and RealSteganalysis._is_high_confidence_text(text):
                    if RealSteganalysis._text_entropy(text) > 3.0:
                        found_texts.append(text)
                text = ""
                valid_sequence = 0

        # Проверяем оставшийся текст
        if valid_sequence >= 10 and RealSteganalysis._is_high_confidence_text(text):
            if RealSteganalysis._text_entropy(text) > 3.0:
                found_texts.append(text)

        # Убираем дубликаты и слишком короткие тексты
        unique_texts = []
        for text in found_texts:
            if len(text) >= 10 and text not in unique_texts:
                unique_texts.append(text[:50])  # Ограничиваем длину

        return unique_texts[:2] if unique_texts else None

    @staticmethod
    def _is_high_confidence_text(text):
        """Высокодостоверная проверка текста"""
        if not text or len(text) < 10:
            return False

        # Ключевые слова, которые ОДНОЗНАЧНО указывают на скрытые данные
        high_confidence_keywords = [
            'secret', 'password', 'key', 'hidden', 'stego', 'encrypt',
            'decrypt', 'cipher', 'message', 'data', 'file'
        ]

        text_lower = text.lower()

        # Если есть ключевые слова - высокий приоритет
        if any(keyword in text_lower for keyword in high_confidence_keywords):
            return True

        # Проверяем структуру текста
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text)  # Слова из 3+ букв
        if len(words) < 2:  # Мало слов - вероятно шум
            return False

        # Проверяем соотношение букв и пробелов
        alpha_count = sum(1 for c in text if c.isalpha())
        space_count = sum(1 for c in text if c.isspace())
        total_chars = len(text)

        if total_chars == 0:
            return False

        # Должно быть достаточно букв (более 60%)
        if alpha_count / total_chars < 0.6:
            return False

        # Должны быть пробелы между словами
        if space_count < len(words) - 1:
            return False

        return True

    @staticmethod
    def _text_entropy(text):
        """Вычисляет энтропию текста для определения случайности"""
        if not text:
            return 0

        char_count = {}
        total_chars = len(text)

        for char in text:
            char_count[char] = char_count.get(char, 0) + 1

        entropy = 0
        for count in char_count.values():
            probability = count / total_chars
            entropy -= probability * np.log2(probability)

        return entropy

    @staticmethod
    def _find_complete_files(lsb_data):
        """Ищет полные файловые сигнатуры"""
        if len(lsb_data) < 24:  # Минимум 24 бита для самой короткой сигнатуры
            return None

        # Конвертируем в байты
        bytes_data = bytearray()
        for i in range(0, min(len(lsb_data) - 7, 1000), 8):  # Ограничиваем объем
            try:
                byte_val = int(lsb_data[i:i + 8], 2)
                bytes_data.append(byte_val)
            except:
                continue

        if not bytes_data:
            return None

        data_bytes = bytes(bytes_data)

        # Только полные и надежные сигнатуры
        file_signatures = {
            b'\x89PNG\r\n\x1a\n': 'PNG изображение',
            b'\xff\xd8\xff': 'JPEG изображение',
            b'%PDF-': 'PDF документ',
            b'PK\x03\x04': 'ZIP архив',
        }

        found_files = []

        for signature, description in file_signatures.items():
            if signature in data_bytes:
                # Проверяем, что после сигнатуры есть данные
                pos = data_bytes.find(signature)
                remaining_data = len(data_bytes) - pos - len(signature)
                if remaining_data > 10:  # Должны быть данные после сигнатуры
                    found_files.append(f"{description} (найдено)")

        return found_files if found_files else None

    @staticmethod
    def _find_valid_base64(lsb_data):
        """Ищет только валидные Base64 данные"""
        if len(lsb_data) < 32:  # Минимум 32 бита
            return None

        # Конвертируем в байты
        bytes_data = bytearray()
        for i in range(0, min(len(lsb_data) - 7, 2000), 8):
            try:
                byte_val = int(lsb_data[i:i + 8], 2)
                bytes_data.append(byte_val)
            except:
                continue

        if not bytes_data:
            return None

        try:
            text_data = bytes_data.decode('latin-1', errors='ignore')

            # Ищем Base64 строки правильной длины
            b64_pattern = r'[A-Za-z0-9+/]{20,}={0,2}'
            matches = re.findall(b64_pattern, text_data)

            valid_b64 = []
            for match in matches:
                try:
                    # Строгая проверка Base64
                    if len(match) % 4 != 0:
                        continue

                    decoded = base64.b64decode(match, validate=True)

                    # Проверяем размер декодированных данных
                    if 10 <= len(decoded) <= 1000:
                        # Пробуем декодировать как текст
                        try:
                            decoded_text = decoded.decode('utf-8', errors='strict')
                            # Если декодировалось без ошибок - это хороший признак
                            if RealSteganalysis._looks_like_hidden_data(decoded_text):
                                valid_b64.append(f"Base64: {decoded_text[:30]}...")
                        except:
                            # Проверяем на файловые сигнатуры
                            if any(sig in decoded[:10] for sig in [b'PNG', b'JFIF', b'%PDF']):
                                valid_b64.append(f"Base64 файл ({len(decoded)} байт)")
                except:
                    continue

            return valid_b64 if valid_b64 else None
        except:
            return None

    @staticmethod
    def _looks_like_hidden_data(text):
        """Проверяет, похожи ли данные на скрытые"""
        if not text or len(text) < 5:
            return False

        text_lower = text.lower()

        # Ключевые слова для скрытых данных
        hidden_keywords = [
            'secret', 'password', 'key', 'hidden', 'stego', 'encrypt',
            'message', 'data', 'file', 'pass', 'cipher'
        ]

        if any(keyword in text_lower for keyword in hidden_keywords):
            return True

        # Проверяем на структурированные данные
        if any(marker in text for marker in ['{', '}', '<?xml', '<!DOCTYPE']):
            return True

        return False

    @staticmethod
    def extract_metadata(image_path):
        """Анализ метаданных - только реальные подозрительные данные"""
        try:
            img = Image.open(image_path)
            metadata = img.info

            suspicious_findings = []

            # Проверяем EXIF данные
            if hasattr(img, '_getexif') and img._getexif():
                exif = img._getexif()
                if exif:
                    # Только определенные подозрительные теги
                    suspicious_tags = [270, 37500, 37510]  # Description, MakerNote, UserComment
                    for tag in suspicious_tags:
                        if tag in exif:
                            value = exif[tag]
                            if isinstance(value, (str, bytes)):
                                str_value = str(value)
                                if RealSteganalysis._is_suspicious_metadata_value(str_value):
                                    tag_name = RealSteganalysis._get_exif_tag_name(tag)
                                    suspicious_findings.append(f"EXIF {tag_name}: {str_value[:50]}...")

            # Проверяем комментарии
            if 'comment' in metadata:
                comment = str(metadata['comment'])
                if RealSteganalysis._is_suspicious_metadata_value(comment):
                    suspicious_findings.append(f"Комментарий: {comment[:50]}...")

            # Проверяем другие метаданные на длинные значения
            for key, value in metadata.items():
                if isinstance(value, (str, bytes)):
                    str_value = str(value)
                    # Длинные значения в метаданных подозрительны
                    if len(str_value) > 100 and RealSteganalysis._is_suspicious_metadata_value(str_value):
                        suspicious_findings.append(f"Метаданные {key}: {str_value[:50]}...")

            return {
                'found': len(suspicious_findings) > 0,
                'data': suspicious_findings,
                'status': "ДАННЫЕ В МЕТАДАННЫХ" if suspicious_findings else "Метаданные чистые"
            }

        except Exception as e:
            return {'found': False, 'error': str(e)}

    @staticmethod
    def _is_suspicious_metadata_value(value):
        """Проверяет, является ли значение метаданных подозрительным"""
        if not value or len(str(value)) < 10:
            return False

        str_value = str(value)

        # Ключевые слова в метаданных
        metadata_keywords = [
            'secret', 'password', 'key', 'hidden', 'stego', 'encrypt'
        ]

        if any(keyword in str_value.lower() for keyword in metadata_keywords):
            return True

        # Длинные Base64 строки
        if re.match(r'^[A-Za-z0-9+/]{30,}={0,2}$', str_value.strip()):
            try:
                base64.b64decode(str_value, validate=True)
                return True
            except:
                return False

        # Очень длинные значения
        if len(str_value) > 200:
            return True

        return False

    @staticmethod
    def _get_exif_tag_name(tag):
        """Возвращает имя EXIF тега"""
        exif_tags = {
            270: 'ImageDescription',
            37500: 'MakerNote',
            37510: 'UserComment',
        }
        return exif_tags.get(tag, f'Tag_{tag}')

    @staticmethod
    def check_file_append(image_path):
        """Проверяет данные в конце файла"""
        try:
            with open(image_path, 'rb') as f:
                data = f.read()

            # Для PNG проверяем наличие данных после IEND
            if data.endswith(b'IEND\xaeB`\x82'):
                return {'found': False, 'status': "Файл не модифицирован"}

            # Ищем IEND chunk
            iend_pos = data.find(b'IEND\xaeB`\x82')
            if iend_pos != -1:
                extra_data = data[iend_pos + 8:]
                if len(extra_data) > 50:  # Значительное количество лишних данных
                    # Пробуем декодировать как текст
                    try:
                        text = extra_data.decode('utf-8', errors='ignore')
                        if text.strip():
                            return {
                                'found': True,
                                'data': [f"Данные после IEND: {text[:50]}"],
                                'status': "ДАННЫЕ В КОНЦЕ ФАЙЛА"
                            }
                    except:
                        return {
                            'found': True,
                            'data': [f"Бинарные данные после IEND ({len(extra_data)} байт)"],
                            'status': "ДАННЫЕ В КОНЦЕ ФАЙЛА"
                        }

            return {'found': False, 'status': "Файл не модифицирован"}

        except Exception as e:
            return {'found': False, 'error': str(e)}

    @staticmethod
    def analyze_pixel_correlations(image_path):
        """Анализ корреляций между пикселями для обнаружения стеганографии"""
        try:
            img = Image.open(image_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')

            pixels = np.array(img)
            height, width, channels = pixels.shape

            # Анализ корреляций между соседними пикселями
            horizontal_corr = RealSteganalysis._calculate_correlation(pixels, 'horizontal')
            vertical_corr = RealSteganalysis._calculate_correlation(pixels, 'vertical')
            diagonal_corr = RealSteganalysis._calculate_correlation(pixels, 'diagonal')

            # Анализ гистограммы цветов
            histogram_analysis = RealSteganalysis._analyze_histogram(pixels)

            findings = []

            # УВЕЛИЧИЛИ ПОРОГИ ДЛЯ СНИЖЕНИЯ ЧУВСТВИТЕЛЬНОСТИ
            # Проверяем аномальные корреляции (признак LSB-стеганографии)
            if horizontal_corr < 0.5 or vertical_corr < 0.5:  # Было 0.7
                findings.append(
                    f"Низкая корреляция между пикселями (гор: {horizontal_corr:.3f}, вер: {vertical_corr:.3f})")

            # Проверяем аномалии в гистограмме
            if histogram_analysis.get('suspicious', False):
                findings.append(f"Аномалии в гистограмме: {histogram_analysis['details']}")

            # Анализ цветовых каналов
            channel_analysis = RealSteganalysis._analyze_color_channels(pixels)
            if channel_analysis.get('suspicious', False):
                findings.append(f"Аномалии в цветовых каналах: {channel_analysis['details']}")

            return {
                'found': len(findings) > 0,
                'data': findings,
                'status': "АНАМАЛИИ В ПИКСЕЛЯХ" if findings else "Пиксельные корреляции нормальные",
                'metrics': {
                    'horizontal_correlation': horizontal_corr,
                    'vertical_correlation': vertical_corr,
                    'diagonal_correlation': diagonal_corr,
                    'histogram_analysis': histogram_analysis
                }
            }

        except Exception as e:
            return {'found': False, 'error': str(e)}

    @staticmethod
    def _calculate_correlation(pixels, direction='horizontal'):
        """Вычисляет корреляцию между соседними пикселями"""
        height, width, channels = pixels.shape

        if direction == 'horizontal':
            # Горизонтальная корреляция
            pixels1 = pixels[:, :-1, :].flatten()
            pixels2 = pixels[:, 1:, :].flatten()
        elif direction == 'vertical':
            # Вертикальная корреляция
            pixels1 = pixels[:-1, :, :].flatten()
            pixels2 = pixels[1:, :, :].flatten()
        elif direction == 'diagonal':
            # Диагональная корреляция
            pixels1 = pixels[:-1, :-1, :].flatten()
            pixels2 = pixels[1:, 1:, :].flatten()
        else:
            return 0.0

        # Ограничиваем количество пикселей для производительности
        max_pixels = min(10000, len(pixels1))
        indices = np.random.choice(len(pixels1), max_pixels, replace=False)

        corr = np.corrcoef(pixels1[indices], pixels2[indices])[0, 1]
        return corr if not np.isnan(corr) else 0.0

    @staticmethod
    def _analyze_histogram(pixels):
        """Анализирует гистограмму изображения на аномалии"""
        try:
            height, width, channels = pixels.shape
            findings = []

            for channel in range(channels):
                channel_data = pixels[:, :, channel].flatten()

                # Вычисляем гистограмму
                hist, bins = np.histogram(channel_data, bins=256, range=(0, 255))

                # Ищем аномалии в гистограмме (признаки стеганографии)
                # 1. Проверяем равномерность распределения
                entropy = -np.sum(hist / hist.sum() * np.log2(hist / hist.sum() + 1e-10))
                # УВЕЛИЧИЛИ ПОРОГ ЭНТРОПИИ ДЛЯ СНИЖЕНИЯ ЧУВСТВИТЕЛЬНОСТИ
                if entropy > 7.8:  # Было 7.5
                    findings.append(f"Высокая энтропия в канале {channel}")

                # 2. Ищем необычные пики в гистограмме
                peak_ratio = np.max(hist) / np.mean(hist)
                # УВЕЛИЧИЛИ ПОРОГ ДЛЯ ПИКОВ
                if peak_ratio > 4.0:  # Было 3.0
                    findings.append(f"Необычные пики в канале {channel}")

            return {
                'suspicious': len(findings) > 0,
                'details': "; ".join(findings) if findings else "Нормальное распределение"
            }

        except Exception as e:
            return {'suspicious': False, 'details': f'Ошибка анализа: {str(e)}'}

    @staticmethod
    def _analyze_color_channels(pixels):
        """Анализирует корреляцию между цветовыми каналами"""
        try:
            height, width, channels = pixels.shape

            if channels < 3:
                return {'suspicious': False, 'details': 'Недостаточно цветовых каналов'}

            # Корреляция между R-G, G-B, R-B каналами
            r_channel = pixels[:, :, 0].flatten()
            g_channel = pixels[:, :, 1].flatten()
            b_channel = pixels[:, :, 2].flatten()

            # Ограничиваем количество пикселей
            max_pixels = min(5000, len(r_channel))
            indices = np.random.choice(len(r_channel), max_pixels, replace=False)

            rg_corr = np.corrcoef(r_channel[indices], g_channel[indices])[0, 1]
            gb_corr = np.corrcoef(g_channel[indices], b_channel[indices])[0, 1]
            rb_corr = np.corrcoef(r_channel[indices], b_channel[indices])[0, 1]

            findings = []
            # УВЕЛИЧИЛИ ПОРОГИ ДЛЯ МЕЖКАНАЛЬНОЙ КОРРЕЛЯЦИИ
            if rg_corr < 0.7 or gb_corr < 0.7 or rb_corr < 0.7:  # Было 0.8
                findings.append(
                    f"Низкая межканальная корреляция (R-G: {rg_corr:.3f}, G-B: {gb_corr:.3f}, R-B: {rb_corr:.3f})")

            return {
                'suspicious': len(findings) > 0,
                'details': "; ".join(findings) if findings else "Нормальная межканальная корреляция",
                'correlations': {
                    'R-G': rg_corr,
                    'G-B': gb_corr,
                    'R-B': rb_corr
                }
            }

        except Exception as e:
            return {'suspicious': False, 'details': f'Ошибка анализа: {str(e)}'}

    @staticmethod
    def analyze_image_comprehensive(image_path):
        """Комплексный анализ с СТРОГОЙ логикой (менее чувствительный)"""
        methods = [
            ("LSB анализ", RealSteganalysis.extract_lsb_data),
            ("Анализ пиксельных корреляций", RealSteganalysis.analyze_pixel_correlations),
            ("Метаданные", RealSteganalysis.extract_metadata),
            ("Проверка файла", RealSteganalysis.check_file_append),
        ]

        all_results = []

        for method_name, method_func in methods:
            try:
                result = method_func(image_path)
                all_results.append({
                    'method': method_name,
                    'status': result.get('status', 'Нет данных'),
                    'data': result.get('data', []),
                    'found': result.get('found', False),
                    'metrics': result.get('metrics', {})
                })
            except Exception as e:
                all_results.append({
                    'method': method_name,
                    'status': f'Ошибка: {str(e)[:30]}',
                    'data': [],
                    'found': False,
                    'metrics': {}
                })

        # ОБНОВЛЕННАЯ СТРОГАЯ ЛОГИКА: данные считаются обнаруженными только если:
        # 1. Есть КОНКРЕТНЫЕ находки (не просто "найдено")
        # 2. Находки имеют ОСМЫСЛЕННОЕ содержание
        # 3. Несколько методов подтверждают находки
        # 4. Находки имеют ЗНАЧИТЕЛЬНЫЙ размер

        meaningful_findings = 0
        high_confidence_findings = 0

        for result in all_results:
            if result.get('found') and result.get('data'):
                # Проверяем, что данные выглядят осмысленно
                data = result['data']
                if data and any(len(str(item)) > 15 for item in data):  # Увеличили минимальный размер
                    meaningful_findings += 1

                    # Высокая достоверность для LSB и метаданных
                    if result['method'] in ["LSB анализ", "Метаданные"]:
                        # Проверяем содержание на ключевые слова
                        data_str = ' '.join([str(d) for d in data]).lower()
                        high_confidence_keywords = ['secret', 'password', 'key', 'hidden', 'stego', 'encrypt']
                        if any(keyword in data_str for keyword in high_confidence_keywords):
                            high_confidence_findings += 1

        # ТОЛЬКО если есть хотя бы 2 осмысленные находки ИЛИ 1 высокодостоверная
        has_real_data = (meaningful_findings >= 2) or (high_confidence_findings >= 1)

        overall_status = "СКРЫТЫЕ ДАННЫЕ ОБНАРУЖЕНЫ" if has_real_data else "Скрытые данные не найдены"

        return {
            'found': has_real_data,
            'results': all_results,
            'status': overall_status
        }


class PDFProcessor:
    @staticmethod
    def extract_images_from_pdf(pdf_path):
        """Извлекает все изображения из PDF в папку проекта"""
        try:
            # Создаем папку для извлеченных изображений
            if os.path.exists(EXTRACT_FOLDER):
                shutil.rmtree(EXTRACT_FOLDER)
            os.makedirs(EXTRACT_FOLDER)

            doc = fitz.open(pdf_path)
            extracted_images = []

            for page_number in range(len(doc)):
                page = doc[page_number]
                image_list = page.get_images()

                for img_index, img_info in enumerate(image_list):
                    try:
                        xref = img_info[0]
                        pix = fitz.Pixmap(doc, xref)

                        if pix.width < 20 or pix.height < 20:
                            continue

                        # Сохраняем изображение
                        filename = f"page_{page_number + 1}_img_{img_index + 1}.png"
                        output_path = os.path.join(EXTRACT_FOLDER, filename)
                        pix.save(output_path)

                        extracted_images.append({
                            'path': output_path,
                            'page': page_number + 1,
                            'index': img_index + 1,
                            'size': (pix.width, pix.height),
                            'filename': filename
                        })

                        pix = None

                    except Exception as e:
                        continue

            doc.close()
            return extracted_images

        except Exception as e:
            print(f"Ошибка извлечения: {e}")
            return []

    @staticmethod
    def analyze_extracted_images():
        """Анализирует все извлеченные изображения"""
        if not os.path.exists(EXTRACT_FOLDER):
            return []

        image_files = [f for f in os.listdir(EXTRACT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        analysis_results = []

        for img_file in image_files:
            img_path = os.path.join(EXTRACT_FOLDER, img_file)
            try:
                # Получаем информацию о странице из имени файла
                page_num = int(img_file.split('_')[1])
                img_index = int(img_file.split('_')[3].split('.')[0])

                # Анализируем изображение
                analysis_result = RealSteganalysis.analyze_image_comprehensive(img_path)

                analysis_results.append({
                    'filename': img_file,
                    'path': img_path,
                    'page': page_num,
                    'index': img_index,
                    'analysis': analysis_result
                })

            except Exception as e:
                continue

        return analysis_results


class SingleImageAnalysisDialog(QtWidgets.QDialog):
    def __init__(self, analysis_result, image_path, parent=None):
        super().__init__(parent)
        self.analysis_result = analysis_result
        self.image_path = image_path
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Анализ изображения: {Path(self.image_path).name}")
        self.setGeometry(100, 100, 800, 600)

        layout = QtWidgets.QVBoxLayout()

        # Заголовок с превью
        header_layout = QtWidgets.QHBoxLayout()

        # Превью изображения
        preview_label = QtWidgets.QLabel()
        pixmap = QtGui.QPixmap(self.image_path)
        if not pixmap.isNull():
            scaled_pixmap = pixmap.scaled(200, 150, QtCore.Qt.KeepAspectRatio)
            preview_label.setPixmap(scaled_pixmap)
        preview_label.setStyleSheet("border: 1px solid #ccc; padding: 5px;")
        header_layout.addWidget(preview_label)

        # Информация о файле
        file_info = QtWidgets.QLabel(
            f"Файл: {Path(self.image_path).name}\n"
            f"Размер: {os.path.getsize(self.image_path) / 1024:.1f} KB\n"
            f"Разрешение: {pixmap.width()}x{pixmap.height()}"
        )
        file_info.setStyleSheet("font-weight: bold; padding: 10px;")
        header_layout.addWidget(file_info)

        layout.addLayout(header_layout)

        # Статус анализа
        status = self.analysis_result.get('status', 'НЕИЗВЕСТНО')
        if "ОБНАРУЖЕНЫ" in status:
            color = "red"
            bg_color = "#FFE6E6"
        else:
            color = "green"
            bg_color = "#F0FFF0"

        status_label = QtWidgets.QLabel(status)
        status_label.setStyleSheet(f"""
            color: {color}; 
            font-weight: bold; 
            font-size: 14pt; 
            padding: 15px; 
            background-color: {bg_color};
            border: 2px solid {color};
            border-radius: 10px;
        """)
        status_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(status_label)

        # Детальные результаты
        if self.analysis_result.get('results'):
            results_group = QtWidgets.QGroupBox("Результаты анализа:")
            results_layout = QtWidgets.QVBoxLayout()

            for result in self.analysis_result['results']:
                method_frame = QtWidgets.QFrame()
                method_frame.setFrameStyle(QtWidgets.QFrame.Box)
                method_layout = QtWidgets.QVBoxLayout()

                method_label = QtWidgets.QLabel(f"🔍 {result['method']}: {result['status']}")
                if result.get('found'):
                    method_label.setStyleSheet(
                        "font-weight: bold; color: red; padding: 5px; background-color: #FFF0F0;")
                else:
                    method_label.setStyleSheet("padding: 5px; color: gray; background-color: #F5F5F5;")
                method_layout.addWidget(method_label)

                if result.get('data'):
                    for data_item in result['data']:
                        data_text = QtWidgets.QTextEdit(str(data_item))
                        data_text.setMaximumHeight(80)
                        data_text.setStyleSheet("background-color: #FFF8F8; border: 1px solid #FFCCCC; padding: 5px;")
                        data_text.setReadOnly(True)
                        method_layout.addWidget(data_text)

                # Показываем метрики для анализа пиксельных корреляций
                if result.get('metrics') and result['method'] == "Анализ пиксельных корреляций":
                    metrics = result['metrics']
                    metrics_text = f"Корреляции: гор. {metrics.get('horizontal_correlation', 0):.3f}, " \
                                   f"вер. {metrics.get('vertical_correlation', 0):.3f}, " \
                                   f"диаг. {metrics.get('diagonal_correlation', 0):.3f}"
                    metrics_label = QtWidgets.QLabel(metrics_text)
                    metrics_label.setStyleSheet("color: #666; font-size: 10pt; padding: 2px;")
                    method_layout.addWidget(metrics_label)

                method_frame.setLayout(method_layout)
                results_layout.addWidget(method_frame)

            results_group.setLayout(results_layout)
            layout.addWidget(results_group)
        else:
            no_results_label = QtWidgets.QLabel("Нет результатов анализа")
            no_results_label.setStyleSheet("padding: 20px; color: gray;")
            no_results_label.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(no_results_label)

        # Кнопки
        button_layout = QtWidgets.QHBoxLayout()

        save_report_btn = QtWidgets.QPushButton("💾 Сохранить отчет")
        save_report_btn.clicked.connect(self.save_report)
        button_layout.addWidget(save_report_btn)

        close_btn = QtWidgets.QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)
        self.setLayout(layout)

    def save_report(self):
        """Сохраняет отчет анализа в файл"""
        try:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Сохранить отчет",
                f"анализ_{Path(self.image_path).stem}.txt",
                "Text Files (*.txt)"
            )

            if filename:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(f"ОТЧЕТ АНАЛИЗА ИЗОБРАЖЕНИЯ\n")
                    f.write(f"Файл: {Path(self.image_path).name}\n")
                    f.write(f"Путь: {self.image_path}\n")
                    f.write(f"Размер: {os.path.getsize(self.image_path) / 1024:.1f} KB\n")
                    f.write(f"Статус: {self.analysis_result.get('status', 'НЕИЗВЕСТНО')}\n")
                    f.write("\n" + "=" * 50 + "\n\n")

                    for result in self.analysis_result.get('results', []):
                        f.write(f"МЕТОД: {result['method']}\n")
                        f.write(f"Статус: {result['status']}\n")

                        if result.get('data'):
                            f.write("Найденные данные:\n")
                            for data_item in result['data']:
                                f.write(f"  • {data_item}\n")

                        if result.get('metrics'):
                            f.write("Метрики:\n")
                            for key, value in result['metrics'].items():
                                if isinstance(value, dict):
                                    for subkey, subvalue in value.items():
                                        f.write(f"  • {key}.{subkey}: {subvalue}\n")
                                else:
                                    f.write(f"  • {key}: {value}\n")
                        f.write("\n")

                QtWidgets.QMessageBox.information(self, "Успех", f"Отчет сохранен в:\n{filename}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить отчет: {str(e)}")


class ExtractionResultsDialog(QtWidgets.QDialog):
    def __init__(self, analysis_results, pdf_name, parent=None):
        super().__init__(parent)
        self.analysis_results = analysis_results
        self.pdf_name = pdf_name
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Результаты анализа: {self.pdf_name}")
        self.setGeometry(100, 100, 1000, 800)

        layout = QtWidgets.QVBoxLayout()

        # Статистика
        total_images = len(self.analysis_results)
        suspicious_images = len([r for r in self.analysis_results if r['analysis']['found']])

        stats_text = f"PDF: {self.pdf_name}\nИзвлечено изображений: {total_images}\nПодозрительных: {suspicious_images}"
        stats_label = QtWidgets.QLabel(stats_text)
        stats_label.setStyleSheet("font-size: 14pt; font-weight: bold; padding: 10px;")
        stats_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(stats_label)

        if suspicious_images > 0:
            status_label = QtWidgets.QLabel("🚨 ОБНАРУЖЕНЫ СКРЫТЫЕ ДАННЫЕ!")
            status_label.setStyleSheet(
                "color: red; font-size: 16pt; font-weight: bold; padding: 10px; background-color: #FFE6E6;")
        else:
            status_label = QtWidgets.QLabel("✅ Скрытые данные не обнаружены")
            status_label.setStyleSheet(
                "color: green; font-size: 16pt; font-weight: bold; padding: 10px; background-color: #F0FFF0;")
        status_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(status_label)

        # Таблица с результатами
        if self.analysis_results:
            table = QtWidgets.QTableWidget()
            table.setColumnCount(5)
            table.setHorizontalHeaderLabels(["Страница", "Изобр.", "Размер", "Статус", "Найдено"])

            for row, result in enumerate(self.analysis_results):
                table.insertRow(row)

                # Страница
                table.setItem(row, 0, QtWidgets.QTableWidgetItem(str(result['page'])))

                # Номер изображения
                table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(result['index'])))

                # Размер
                size_str = f"{result.get('size', ('N/A', 'N/A'))[0]}x{result.get('size', ('N/A', 'N/A'))[1]}"
                table.setItem(row, 2, QtWidgets.QTableWidgetItem(size_str))

                # Статус
                status = result['analysis']['status']
                status_item = QtWidgets.QTableWidgetItem(status)
                if "ОБНАРУЖЕНЫ" in status:
                    status_item.setBackground(QtGui.QColor(255, 200, 200))
                table.setItem(row, 3, status_item)

                # Найденные данные
                found_data = []
                for method_result in result['analysis'].get('results', []):
                    if method_result.get('found') and method_result.get('data'):
                        found_data.extend([str(d) for d in method_result['data']])

                data_text = "\n".join(found_data[:2])  # Первые 2 находки
                table.setItem(row, 4, QtWidgets.QTableWidgetItem(data_text))

                # Двойной клик для деталей
                table.itemDoubleClicked.connect(lambda item, r=row: self.show_details(self.analysis_results[r]))

            table.resizeColumnsToContents()
            table.setMinimumHeight(400)
            layout.addWidget(table)

        # Кнопки
        button_layout = QtWidgets.QHBoxLayout()

        open_folder_btn = QtWidgets.QPushButton("📁 Открыть папку с изображениями")
        open_folder_btn.clicked.connect(self.open_extracted_folder)
        button_layout.addWidget(open_folder_btn)

        close_btn = QtWidgets.QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)
        self.setLayout(layout)

    def show_details(self, result):
        """Показывает детали анализа для конкретного изображения"""
        dialog = SingleImageAnalysisDialog(result['analysis'], result['path'], self)
        dialog.exec_()

    def open_extracted_folder(self):
        """Открывает папку с извлеченными изображениями"""
        if os.path.exists(EXTRACT_FOLDER):
            os.startfile(EXTRACT_FOLDER)
        else:
            QtWidgets.QMessageBox.information(self, "Информация", "Папка с изображениями не найдена")


class SteganoApp:
    def __init__(self):
        self.app = QtWidgets.QApplication(sys.argv)
        self.window = QtWidgets.QWidget()
        self.window.resize(600, 500)
        self.window.setWindowTitle("Steganography Analyzer")

        self.current_file_path = None
        self.init_ui()

    def init_ui(self):
        layout = QtWidgets.QVBoxLayout()

        # Заголовок
        title = QtWidgets.QLabel("АНАЛИЗАТОР СКРЫТЫХ ДАННЫХ")
        title.setStyleSheet("font-size: 18pt; font-weight: bold; padding: 20px; color: #8B0000;")
        title.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title)

        # Описание
        desc = QtWidgets.QLabel(
            "Анализ PDF файлов и отдельных изображений на скрытые данные\n"
            "• LSB анализ • Пиксельные корреляции • Метаданные • Проверка целостности файлов"
        )
        desc.setAlignment(QtCore.Qt.AlignCenter)
        desc.setStyleSheet("padding: 10px; color: #666;")
        layout.addWidget(desc)

        # Кнопки выбора файлов
        file_buttons_layout = QtWidgets.QHBoxLayout()

        self.select_pdf_btn = QtWidgets.QPushButton("📄 ВЫБРАТЬ PDF")
        self.select_pdf_btn.setStyleSheet("""
            QPushButton {
                padding: 15px; 
                font-size: 12pt; 
                font-weight: bold;
                background-color: #8B0000;
                color: white;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #A52A2A;
            }
        """)
        self.select_pdf_btn.clicked.connect(self.select_pdf)
        file_buttons_layout.addWidget(self.select_pdf_btn)

        self.select_image_btn = QtWidgets.QPushButton("🖼 ВЫБРАТЬ ИЗОБРАЖЕНИЕ")
        self.select_image_btn.setStyleSheet("""
            QPushButton {
                padding: 15px; 
                font-size: 12pt; 
                font-weight: bold;
                background-color: #006400;
                color: white;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #228B22;
            }
        """)
        self.select_image_btn.clicked.connect(self.select_image)
        file_buttons_layout.addWidget(self.select_image_btn)

        layout.addLayout(file_buttons_layout)

        # Информация о файле
        self.file_info = QtWidgets.QLabel("Файл не выбран")
        self.file_info.setAlignment(QtCore.Qt.AlignCenter)
        self.file_info.setStyleSheet("padding: 10px; background-color: #F5F5F5; font-weight: bold;")
        layout.addWidget(self.file_info)

        # Превью изображения (только для одиночных изображений)
        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setStyleSheet("border: 2px solid #ccc; background-color: white;")
        self.preview_label.setText("Превью изображения")
        self.preview_label.setMinimumSize(400, 200)
        self.preview_label.setVisible(False)
        layout.addWidget(self.preview_label)

        # Прогресс-бар
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Статус
        self.status_label = QtWidgets.QLabel("Готов к работе")
        self.status_label.setAlignment(QtCore.Qt.AlignCenter)
        self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: green;")
        layout.addWidget(self.status_label)

        # Кнопка анализа
        self.analyze_btn = QtWidgets.QPushButton("🔍 НАЧАТЬ АНАЛИЗ")
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                padding: 15px; 
                font-size: 14pt; 
                font-weight: bold;
                background-color: #1E3A8A;
                color: white;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #3730A3;
            }
            QPushButton:disabled {
                background-color: #CCCCCC;
            }
        """)
        self.analyze_btn.clicked.connect(self.analyze_file)
        self.analyze_btn.setEnabled(False)
        layout.addWidget(self.analyze_btn)

        self.window.setLayout(layout)
        self.window.show()

        sys.exit(self.app.exec_())

    def select_pdf(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, "Выберите PDF файл", "",
            "PDF Files (*.pdf)"
        )

        if file_path:
            self.current_file_path = file_path
            file_size = os.path.getsize(file_path) / 1024
            self.file_info.setText(f"📄 PDF: {Path(file_path).name} ({file_size:.1f} KB)")
            self.analyze_btn.setEnabled(True)
            self.status_label.setText("PDF загружен. Готов к анализу.")
            self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: green;")
            self.preview_label.setVisible(False)

    def select_image(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, "Выберите изображение", "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.gif *.tiff)"
        )

        if file_path:
            self.current_file_path = file_path
            file_size = os.path.getsize(file_path) / 1024

            # Показываем превью
            pixmap = QtGui.QPixmap(file_path)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(400, 200, QtCore.Qt.KeepAspectRatio)
                self.preview_label.setPixmap(scaled_pixmap)
                self.preview_label.setVisible(True)

            self.file_info.setText(f"🖼 Изображение: {Path(file_path).name} ({file_size:.1f} KB)")
            self.analyze_btn.setEnabled(True)
            self.status_label.setText("Изображение загружено. Готов к анализу.")
            self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: green;")

    def analyze_file(self):
        if not self.current_file_path:
            return

        is_pdf = self.current_file_path.lower().endswith('.pdf')

        if is_pdf:
            self.status_label.setText("ИЗВЛЕКАЕМ ИЗОБРАЖЕНИЯ ИЗ PDF...")
        else:
            self.status_label.setText("АНАЛИЗИРУЕМ ИЗОБРАЖЕНИЕ...")

        self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: blue;")
        self.analyze_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        QtWidgets.QApplication.processEvents()

        # Запускаем в отдельном потоке
        if is_pdf:
            self.analysis_thread = PDFAnalysisThread(self.current_file_path)
        else:
            self.analysis_thread = ImageAnalysisThread(self.current_file_path)

        self.analysis_thread.progress_signal.connect(self.update_progress)
        self.analysis_thread.finished_signal.connect(self.analysis_finished)
        self.analysis_thread.start()

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def analysis_finished(self, result):
        self.progress_bar.setVisible(False)
        self.analyze_btn.setEnabled(True)

        is_pdf = self.current_file_path.lower().endswith('.pdf')

        if is_pdf:
            # Анализ PDF
            if any(r['analysis']['found'] for r in result):
                self.status_label.setText("АНАЛИЗ ЗАВЕРШЕН - ДАННЫЕ ОБНАРУЖЕНЫ!")
                self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: red;")
            else:
                self.status_label.setText("Анализ завершен - данные не обнаружены")
                self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: green;")

            # Показываем результаты PDF
            pdf_name = Path(self.current_file_path).name
            dialog = ExtractionResultsDialog(result, pdf_name, self.window)
            dialog.exec_()
        else:
            # Анализ одиночного изображения
            if result.get('found'):
                self.status_label.setText("АНАЛИЗ ЗАВЕРШЕН - ДАННЫЕ ОБНАРУЖЕНЫ!")
                self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: red;")
            else:
                self.status_label.setText("Анализ завершен - данные не обнаружены")
                self.status_label.setStyleSheet("padding: 10px; font-weight: bold; color: green;")

            # Показываем результаты изображения
            dialog = SingleImageAnalysisDialog(result, self.current_file_path, self.window)
            dialog.exec_()


class PDFAnalysisThread(QtCore.QThread):
    progress_signal = QtCore.pyqtSignal(int)
    finished_signal = QtCore.pyqtSignal(list)

    def __init__(self, pdf_path):
        super().__init__()
        self.pdf_path = pdf_path

    def run(self):
        try:
            # Шаг 1: Извлекаем изображения
            self.progress_signal.emit(10)
            extracted_images = PDFProcessor.extract_images_from_pdf(self.pdf_path)

            if not extracted_images:
                self.finished_signal.emit([])
                return

            # Шаг 2: Анализируем изображения
            self.progress_signal.emit(50)
            analysis_results = PDFProcessor.analyze_extracted_images()

            self.progress_signal.emit(100)
            self.finished_signal.emit(analysis_results)

        except Exception as e:
            self.finished_signal.emit([])


class ImageAnalysisThread(QtCore.QThread):
    progress_signal = QtCore.pyqtSignal(int)
    finished_signal = QtCore.pyqtSignal(dict)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            self.progress_signal.emit(30)
            # Анализируем одиночное изображение
            analysis_result = RealSteganalysis.analyze_image_comprehensive(self.image_path)
            self.progress_signal.emit(100)
            self.finished_signal.emit(analysis_result)

        except Exception as e:
            self.finished_signal.emit({
                'found': False,
                'status': f'Ошибка анализа: {str(e)}',
                'results': []
            })


if __name__ == '__main__':
    app = SteganoApp()