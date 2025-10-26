# scoliosis_analyzer_ctk_fixed.py
# Полностью локализованная версия на русский язык с поддержкой кириллицы в GUI и на изображении

import cv2
import numpy as np
import math
import customtkinter
from ultralytics import YOLO
from tkinter import Canvas, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import traceback
import os


class ScoliosisAnalyzer:
    MIN_CURVATURE_THRESHOLD = 5.0  # Градусы. Ниже этого порога позвоночник считается прямым.

    def __init__(self, master):
        self.master = master
        self.master.title("Анализатор сколиоза v0.2")
        self.master.geometry("1000x800")

        # --- Переменные класса ---
        self.tk_img = None
        self.processed_image = None
        self.original_filepath = None

        # --- Настройка темы и макета ---
        customtkinter.set_appearance_mode("System")
        customtkinter.set_default_color_theme("blue")
        self.master.grid_columnconfigure(0, weight=1)
        self.master.grid_rowconfigure(2, weight=1)

        # --- Заголовок ---
        self.title_label = customtkinter.CTkLabel(
            master,
            text="Автоматическое измерение угла Кобба",
            font=customtkinter.CTkFont(size=20, weight="bold")
        )
        self.title_label.grid(row=0, column=0, padx=20, pady=(10, 0), sticky="ew")

        # --- Верхняя панель управления ---
        self.top_frame = customtkinter.CTkFrame(master, corner_radius=0)
        self.top_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=10)
        self.top_frame.grid_columnconfigure(3, weight=1)

        self.browse_button = customtkinter.CTkButton(
            self.top_frame,
            text="Выбрать рентгеновский снимок",
            command=self.load_image
        )
        self.browse_button.grid(row=0, column=0, padx=10, pady=10)

        self.save_button = customtkinter.CTkButton(
            self.top_frame,
            text="Сохранить результат",
            command=self.save_image,
            state="disabled"
        )
        self.save_button.grid(row=0, column=1, padx=10, pady=10)

        self.info_label = customtkinter.CTkLabel(
            self.top_frame,
            text="Загрузите изображение для начала анализа."
        )
        self.info_label.grid(row=0, column=2, padx=20, pady=10)

        self.theme_switch = customtkinter.CTkSwitch(
            self.top_frame,
            text="Тёмная тема",
            command=self.toggle_theme
        )
        self.theme_switch.grid(row=0, column=4, padx=10, pady=10, sticky="e")

        # --- Фрейм для холста ---
        self.canvas_frame = customtkinter.CTkFrame(master)
        self.canvas_frame.grid(row=2, column=0, sticky="nsew", padx=10, pady=10)
        self.canvas_frame.grid_rowconfigure(0, weight=1)
        self.canvas_frame.grid_columnconfigure(0, weight=1)

        bg_color = "#2B2B2B" if customtkinter.get_appearance_mode().lower() == "dark" else "#DBDBDB"
        self.canvas = Canvas(self.canvas_frame, bg=bg_color, highlightthickness=0)
        self.v_scroll = customtkinter.CTkScrollbar(self.canvas_frame, command=self.canvas.yview)
        self.h_scroll = customtkinter.CTkScrollbar(
            self.canvas_frame,
            orientation="horizontal",
            command=self.canvas.xview
        )
        self.canvas.configure(yscrollcommand=self.v_scroll.set, xscrollcommand=self.h_scroll.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scroll.grid(row=0, column=1, sticky="ns")
        self.h_scroll.grid(row=1, column=0, sticky="ew")

        try:
            self.model = YOLO("v2.pt")
        except Exception as e:
            messagebox.showerror(
                "Ошибка модели",
                f"Не удалось загрузить модель YOLO.\nОшибка: {e}"
            )
            self.master.destroy()

    def toggle_theme(self):
        mode = "dark" if self.theme_switch.get() == 1 else "light"
        customtkinter.set_appearance_mode(mode)
        bg_color = "#2B2B2B" if mode == "dark" else "#DBDBDB"
        self.canvas.configure(bg=bg_color)

    def load_image(self):
        self.original_filepath = customtkinter.filedialog.askopenfilename(
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg"),
                ("Все файлы", "*.*")
            ]
        )
        if not self.original_filepath:
            return

        try:
            self.info_label.configure(text="Обработка, пожалуйста, подождите...")
            self.master.update_idletasks()
            image = cv2.imread(self.original_filepath)
            if image is None:
                messagebox.showerror(
                    "Ошибка",
                    f"Не удалось прочитать изображение: {self.original_filepath}"
                )
                self.info_label.configure(text="Не удалось загрузить изображение.")
                return
            self.process_image(image, self.original_filepath)
        except Exception as e:
            messagebox.showerror(
                "Ошибка обработки",
                f"Произошла ошибка:\n{e}\n\n{traceback.format_exc()}"
            )
            self.info_label.configure(text="Ошибка во время обработки.")

    def cv2_to_pil(self, cv2_img):
        """Преобразует BGR OpenCV изображение в RGB PIL Image."""
        rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def pil_to_cv2(self, pil_img):
        """Преобразует RGB PIL Image в BGR OpenCV изображение."""
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def draw_text_pil(self, pil_img, text, position, font_size=20, color=(255, 255, 255)):
        """Рисует текст на PIL изображении с поддержкой кириллицы."""
        draw = ImageDraw.Draw(pil_img)
        font = None
        try:
            # Попытка использовать системный шрифт Arial на macOS
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
            except:
                try:
                    # Аварийный вариант: DejaVu (часто есть в системах)
                    font = ImageFont.truetype("DejaVuSans.ttf", font_size)
                except:
                    # Последний fallback — стандартный шрифт (без кириллицы, но лучше, чем падение)
                    font = ImageFont.load_default()
        draw.text(position, text, fill=color, font=font)
        return pil_img

    def process_image(self, image, file_path):
        results = self.model.predict(source=file_path, conf=0.4)[0]
        boxes = results.boxes.xyxy.cpu().numpy()

        if len(boxes) < 4:
            messagebox.showwarning(
                "Предупреждение",
                "Обнаружено недостаточно позвонков для надёжного анализа."
            )
            self.info_label.configure(text="Анализ завершён: недостаточно позвонков.")
            self.display_image(image)
            return

        vertebrae = [
            {
                "box": box,
                "center": ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            }
            for box in boxes
        ]
        vertebrae = self.assign_anatomical_labels(vertebrae)

        # Рисуем bounding boxes и латинские метки через OpenCV
        for v in vertebrae:
            x1, y1, x2, y2 = map(int, v["box"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                v["id"],
                (int(v["box"][0]) - 10, int(v["box"][1]) + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        self.draw_vertical_reference_from_s1(image, vertebrae)
        self.draw_plumb_line(image, vertebrae)

        cobb_data = self.find_cobb_angle(vertebrae, image)

        # Преобразуем в PIL для русского текста
        pil_image = self.cv2_to_pil(image)

        if cobb_data and 'angle' in cobb_data:
            angle = cobb_data['angle']
            pil_image = self.draw_text_pil(
                pil_image,
                f"Угол Кобба: {angle:.2f}°",
                (30, 50),
                font_size=40,
                color=(0, 0, 255)
            )
            self.info_label.configure(text=f"Анализ завершён. Угол Кобба: {angle:.2f}°")
        elif cobb_data and 'message' in cobb_data:
            message = cobb_data['message']
            pil_image = self.draw_text_pil(
                pil_image,
                message,
                (30, 50),
                font_size=32,
                color=(0, 255, 0)
            )
            self.info_label.configure(text=f"Анализ завершён. {message}")
        else:
            self.info_label.configure(text="Анализ завершён. Не удалось вычислить угол Кобба.")

        # Обратно в OpenCV формат
        self.processed_image = self.pil_to_cv2(pil_image)
        self.save_button.configure(state="normal")
        self.display_image(self.processed_image)

    def assign_anatomical_labels(self, vertebrae):
        labels = (
            ["S1"] +
            [f"L{i}" for i in range(5, 0, -1)] +
            [f"T{i}" for i in range(12, 0, -1)] +
            [f"C{i}" for i in range(7, 0, -1)]
        )
        vertebrae.sort(key=lambda v: v["center"][1], reverse=True)
        for i, v in enumerate(vertebrae):
            v["id"] = labels[i] if i < len(labels) else f"Неизвестный{i+1}"
        return vertebrae

    def get_local_tangent_angles(self, vertebrae, neighbor_span=1):
        centers = [v['center'] for v in vertebrae]
        n = len(centers)
        angles = np.zeros(n, dtype=float)

        for i in range(n):
            i_prev = max(0, i - neighbor_span)
            i_next = min(n - 1, i + neighbor_span)
            if i_prev == i_next:
                angles[i] = 0.0
                continue
            x_prev, y_prev = centers[i_prev]
            x_next, y_next = centers[i_next]
            dx = x_next - x_prev
            dy = y_next - y_prev
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                angles[i] = 0.0
            else:
                ang = math.degrees(math.atan2(dy, dx))
                angles[i] = ang
        return angles

    def find_cobb_angle(self, vertebrae, image):
        try:
            if len(vertebrae) < 2:
                return None

            tangent_angles = self.get_local_tangent_angles(vertebrae, neighbor_span=1)
            tilt_range = np.max(tangent_angles) - np.min(tangent_angles)
            if tilt_range < self.MIN_CURVATURE_THRESHOLD:
                return {
                    'message': f"Значимое искривление не обнаружено (< {self.MIN_CURVATURE_THRESHOLD}°)"
                }

            v_upper_idx = int(np.argmin(tangent_angles))
            v_lower_idx = int(np.argmax(tangent_angles))

            if vertebrae[v_upper_idx]['center'][1] > vertebrae[v_lower_idx]['center'][1]:
                v_upper_idx, v_lower_idx = v_lower_idx, v_upper_idx

            if v_lower_idx == v_upper_idx:
                messagebox.showwarning(
                    "Информация об анализе",
                    "Не удалось определить разные концевые позвонки."
                )
                return None

            upper_v = vertebrae[v_upper_idx]
            lower_v = vertebrae[v_lower_idx]

            angle_upper = tangent_angles[v_upper_idx]
            angle_lower = tangent_angles[v_lower_idx]
            cobb_angle = abs(angle_upper - angle_lower)
            if cobb_angle > 90:
                cobb_angle = 180 - cobb_angle

            # Рисуем линии Кобба (без текста на изображении)
            self.draw_line_through_center_with_angle(
                image,
                upper_v["center"],
                angle_upper,
                (255, 0, 255),
                3,
                draw_label=False
            )
            self.draw_line_through_center_with_angle(
                image,
                lower_v["center"],
                angle_lower,
                (255, 0, 255),
                3,
                draw_label=False
            )

            return {"angle": cobb_angle}
        except Exception as e:
            messagebox.showerror(
                "Ошибка расчёта угла Кобба",
                f"Сбой при вычислении угла Кобба:\n{e}\n\n{traceback.format_exc()}"
            )
            return None

    def draw_line_through_center_with_angle(self, img, center, angle_deg, color, thickness, draw_label=False):
        cx, cy = center
        angle_rad = math.radians(angle_deg)

        if abs(math.cos(angle_rad)) < 1e-3:
            x = int(round(cx))
            cv2.line(img, (x, 0), (x, img.shape[0]), color, thickness)
        else:
            m = math.tan(angle_rad)
            b = cy - m * cx
            x0, x1 = 0, img.shape[1]
            y0 = int(round(m * x0 + b))
            y1 = int(round(m * x1 + b))
            cv2.line(img, (x0, y0), (x1, y1), color, thickness)

    def draw_vertical_reference_from_s1(self, image, vertebrae):
        s1 = next((v for v in vertebrae if v.get("id") == "S1"), None)
        if s1:
            cx, cy = map(int, s1["center"])
            for y in range(cy, 0, -20):
                cv2.line(image, (cx, y), (cx, y - 10), (255, 0, 0), 2)
            cv2.circle(image, (cx, cy), 8, (255, 0, 0), -1)

    def draw_plumb_line(self, image, vertebrae):
        highest_v = vertebrae[-1] if vertebrae else None
        if highest_v:
            cx, cy = map(int, highest_v["center"])
            for y in range(cy, image.shape[0], 20):
                cv2.line(image, (cx, y), (cx, y + 10), (0, 255, 255), 2)
            cv2.circle(image, (cx, cy), 8, (0, 255, 255), -1)

    def display_image(self, cv2_image):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 50 or h < 50:
            w, h = 800, 600

        rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_image)
        img.thumbnail((w, h))

        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor='nw', image=self.tk_img)
        self.canvas.config(scrollregion=self.canvas.bbox("all"))

    def save_image(self):
        if self.processed_image is None or self.original_filepath is None:
            messagebox.showwarning("Предупреждение", "Нет обработанного изображения для сохранения.")
            return

        original_path, original_ext = self.original_filepath.rsplit('.', 1)
        save_path = customtkinter.filedialog.asksaveasfilename(
            initialfile=f"{original_path.rsplit('/', 1)[-1]}_анализ.{original_ext}",
            defaultextension=f".{original_ext}",
            filetypes=[
                ("Изображение PNG", "*.png"),
                ("Изображение JPG", "*.jpg"),
                ("Все файлы", "*.*")
            ]
        )

        if save_path:
            try:
                cv2.imwrite(save_path, self.processed_image)
                messagebox.showinfo("Успех", f"Изображение успешно сохранено:\n{save_path}")
            except Exception as e:
                messagebox.showerror("Ошибка сохранения", f"Не удалось сохранить изображение.\nОшибка: {e}")

if __name__ == '__main__':
    app = customtkinter.CTk()
    ScoliosisAnalyzer(app)
    app.mainloop()