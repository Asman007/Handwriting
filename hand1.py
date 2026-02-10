import cv2
import pytesseract
from pytesseract import Output
from deep_translator import GoogleTranslator
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog, Button, Label, Text, Frame, Scrollbar, END
from PIL import Image, ImageTk
import numpy as np

class OCRTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("📸 OCR & Translator")
        self.root.geometry("900x700")
        
        self.image_path = None
        self.processed_image = None
        
        # UI элементы
        self.create_widgets()
    
    def create_widgets(self):
        # Кнопка выбора изображения
        btn_frame = Frame(self.root)
        btn_frame.pack(pady=10)
        
        self.btn_select = Button(btn_frame, text="📁 Выбрать изображение", 
                                 command=self.select_image, 
                                 font=("Arial", 12), 
                                 bg="#4CAF50", 
                                 fg="white", 
                                 padx=20, 
                                 pady=10)
        self.btn_select.pack(side="left", padx=5)
        
        self.btn_process = Button(btn_frame, text="🔍 Распознать текст", 
                                  command=self.process_image, 
                                  font=("Arial", 12), 
                                  bg="#2196F3", 
                                  fg="white", 
                                  padx=20, 
                                  pady=10,
                                  state="disabled")
        self.btn_process.pack(side="left", padx=5)
        
        # Метка для отображения выбранного файла
        self.label_file = Label(self.root, text="Файл не выбран", font=("Arial", 10))
        self.label_file.pack(pady=5)
        
        # Текстовое поле для распознанного текста
        text_frame = Frame(self.root)
        text_frame.pack(pady=10, padx=10, fill="both", expand=True)
        
        Label(text_frame, text="📜 Распознанный текст:", font=("Arial", 11, "bold")).pack(anchor="w")
        
        scrollbar = Scrollbar(text_frame)
        scrollbar.pack(side="right", fill="y")
        
        self.text_output = Text(text_frame, height=10, font=("Arial", 10), 
                               yscrollcommand=scrollbar.set, wrap="word")
        self.text_output.pack(fill="both", expand=True)
        scrollbar.config(command=self.text_output.yview)
        
        # Текстовое поле для перевода
        trans_frame = Frame(self.root)
        trans_frame.pack(pady=10, padx=10, fill="both", expand=True)
        
        Label(trans_frame, text="🌐 Перевод на русский:", font=("Arial", 11, "bold")).pack(anchor="w")
        
        scrollbar2 = Scrollbar(trans_frame)
        scrollbar2.pack(side="right", fill="y")
        
        self.text_translation = Text(trans_frame, height=10, font=("Arial", 10), 
                                    yscrollcommand=scrollbar2.set, wrap="word")
        self.text_translation.pack(fill="both", expand=True)
        scrollbar2.config(command=self.text_translation.yview)
        
        # Кнопка показа результата
        self.btn_show = Button(self.root, text="🖼️ Показать результат", 
                              command=self.show_result, 
                              font=("Arial", 12), 
                              bg="#FF9800", 
                              fg="white", 
                              padx=20, 
                              pady=10,
                              state="disabled")
        self.btn_show.pack(pady=10)
    
    def select_image(self):
        """Выбор изображения через диалог"""
        self.image_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("Все файлы", "*.*")]
        )
        
        if self.image_path:
            self.label_file.config(text=f"Выбран файл: {self.image_path.split('/')[-1]}")
            self.btn_process.config(state="normal")
            self.text_output.delete(1.0, END)
            self.text_translation.delete(1.0, END)
            self.btn_show.config(state="disabled")
    
    def process_image(self):
        """Обработка изображения и распознавание текста"""
        if not self.image_path:
            return
        
        try:
            # 1️⃣ Загружаем изображение
            img = cv2.imread(self.image_path)
            
            # 2️⃣ Предобработка изображения
            img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 3)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # 3️⃣ OCR через Tesseract
            custom_config = r'--oem 3 --psm 6'
            results = pytesseract.image_to_data(thresh, output_type=Output.DICT, 
                                               config=custom_config, lang='eng+rus')
            
            # 4️⃣ Собираем распознанный текст
            recognized_text = ""
            n_boxes = len(results['text'])
            for i in range(n_boxes):
                if int(results['conf'][i]) > 40:
                    recognized_text += results['text'][i] + " "
            
            # 5️⃣ Перевод текста на русский
            translated = ""
            if recognized_text.strip():
                try:
                    translated = GoogleTranslator(source='auto', target='ru').translate(recognized_text)
                except Exception as e:
                    translated = f"Ошибка перевода: {str(e)}"
            
            # 6️⃣ Выводим текст
            self.text_output.delete(1.0, END)
            self.text_output.insert(END, recognized_text if recognized_text.strip() else "Текст не распознан")
            
            self.text_translation.delete(1.0, END)
            self.text_translation.insert(END, translated if translated else "Нет текста для перевода")
            
            # 7️⃣ Визуализация: прямоугольники
            for i in range(n_boxes):
                if int(results['conf'][i]) > 40:
                    (x, y, w, h) = (results['left'][i], results['top'][i], 
                                   results['width'][i], results['height'][i])
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            self.processed_image = img
            self.btn_show.config(state="normal")
            
        except Exception as e:
            self.text_output.delete(1.0, END)
            self.text_output.insert(END, f"Ошибка обработки: {str(e)}")
    
    def show_result(self):
        """Показать обработанное изображение"""
        if self.processed_image is not None:
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2RGB))
            plt.title("Распознанный текст")
            plt.axis("off")
            plt.show()

if __name__ == "__main__":
    root = Tk()
    app = OCRTranslatorApp(root)
    root.mainloop()