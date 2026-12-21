from __future__ import annotations

import os
import queue
import re
import threading
from tkinter import filedialog, messagebox
import tkinter as tk

from . import config, domain, image_pipeline, local_vision, sensor_logic, telemetry_db
from .config import Theme
from .detection import filter_by_confidence, format_sensor_context
from .image_pipeline import HAS_PIL

if HAS_PIL:
    from PIL import Image, ImageTk

_LOG_TAG_PATTERN = re.compile(r"^\[([^\]]+)\]")


class MarsRoverApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{config.APP_TITLE} ({config.APP_VERSION})")
        self.root.geometry("1400x850")

        self.db = telemetry_db.get_default_db()
        self.local_detector = local_vision.LocalAnomalyDetector()

        if not HAS_PIL:
            messagebox.showwarning("Uyarı", "Pillow kütüphanesi bulunamadı. Lütfen terminale 'pip install pillow' yazarak yükleyin.")
        if not self.local_detector.is_available:
            messagebox.showwarning(
                "Yapay Zekâ Yapılandırması",
                "PROVISION karar motoru yüklenemedi. 'provision_ai' paketinin depo kökünde "
                "bulunduğundan emin olun.",
            )
        elif self.local_detector.model is None:
            messagebox.showwarning(
                "Model Bulunamadı",
                f"{self.local_detector.model_error}\n\n"
                "Sistem geometrik tespit kipinde çalışacak. Modeli üretmek için "
                "terminalde 'python egit.py' komutunu çalıştırın.",
            )

        self.saved_hd_images = {}
        self.last_ext_temp = None
        self.last_methane = None
        self.last_organic = None
        self.log_images = []
        self.img1_path = None
        self.img2_path = None
        self.ui_photo1 = None
        self.ui_photo2 = None
        self.app_fullscreen = False
        self.log_fullscreen = False
        self._busy = False

        self._ui_queue: queue.Queue = queue.Queue()

        self.root.bind("<F10>", lambda e: self.toggle_app_fullscreen())
        self.root.bind("<F11>", lambda e: self.toggle_log_fullscreen())
        self.root.bind("<Escape>", lambda e: self.handle_escape())

        self.create_widgets()
        self.root.after(80, self._poll_queue)

    def create_hover_btn(self, parent, text, bg_color, hover_color, active_color, command, **kwargs):
        btn = tk.Button(parent, text=text, command=command, bg=bg_color, fg="white",
                        activebackground=active_color, activeforeground="white",
                        disabledforeground=Theme.MUTED, relief="flat", cursor="hand2", bd=0, **kwargs)

        def on_enter(_e):
            if str(btn["state"]) != "disabled":
                btn.config(bg=hover_color)

        def on_leave(_e):
            if str(btn["state"]) != "disabled":
                btn.config(bg=bg_color)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    def create_widgets(self):
        self.root.configure(bg=Theme.BG)

        self._build_status_bar()

        self.main_container = tk.Frame(self.root, bg=Theme.BG)
        self.main_container.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.left_panel = tk.Frame(self.main_container, bg=Theme.BG)
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.right_panel = tk.Frame(self.main_container, bg=Theme.BG)
        self.right_panel.pack(side="right", fill="both", expand=True, padx=(10, 0))

        self._build_sensor_card()
        self._build_camera_card()
        self._build_log_card()

        self.log(
            "SİSTEM_ÇEKİRDEĞİ: Mars Rover Araç Yazılımı "
            f"{config.APP_VERSION} Başlatıldı.\nBAŞLANGIÇ: Cihaz Hafızası: "
            f"{config.DEVICE_MEMORY_GB}GB. Kriptolama Protokolü Aktif. Sistem Hazır.\n>_ Beklemede..."
        )

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=Theme.BG)
        bar.pack(fill="x", padx=20, pady=(16, 12))

        tk.Label(
            bar, text="🛰  MARS ROVER - EDGE COMPUTING SİMÜLATÖRÜ", bg=Theme.BG,
            fg=Theme.TEXT, font=(Theme.FONT_FAMILY, 13, "bold"),
        ).pack(side="left")
        tk.Label(
            bar, text=f"  {config.APP_VERSION}", bg=Theme.BG,
            fg=Theme.TEXT_DIM, font=Theme.FONT_LABEL,
        ).pack(side="left")

        status_frame = tk.Frame(bar, bg=Theme.CARD_BG)
        status_frame.pack(side="right")

        if self.local_detector.model_active:
            local_color = Theme.OK
        elif self.local_detector.is_available:
            local_color = Theme.WARN
        else:
            local_color = Theme.MUTED
        tk.Label(status_frame, text="●", bg=Theme.CARD_BG, fg=local_color, font=(Theme.FONT_FAMILY, 11)).pack(side="left", padx=(10, 2), pady=5)
        self.ai_status_label = tk.Label(
            status_frame, text=self.local_detector.status_text, bg=Theme.CARD_BG,
            fg=Theme.TEXT, font=Theme.FONT_STATUS,
        )
        self.ai_status_label.pack(side="left", padx=(0, 15), pady=5)

        tk.Label(status_frame, text="●", bg=Theme.CARD_BG, fg=Theme.OK, font=(Theme.FONT_FAMILY, 11)).pack(side="left", padx=(0, 2), pady=5)
        tk.Label(
            status_frame, text="ÇEVRİMDIŞI: İNTERNET GEREKMİYOR", bg=Theme.CARD_BG,
            fg=Theme.TEXT, font=Theme.FONT_STATUS,
        ).pack(side="left", padx=(0, 12), pady=5)

    def _build_sensor_card(self):
        card_bg = Theme.CARD_BG
        self.env_card = tk.Frame(self.left_panel, bg=card_bg, bd=0)
        self.env_card.pack(fill="x", pady=(0, 10))

        tk.Label(self.env_card, text="ASTROBİYOLOJİ VE GEZEGEN VERİLERİ", bg=card_bg, fg=Theme.TEXT_DIM, font=Theme.FONT_TITLE).pack(anchor="w", padx=20, pady=(15, 5))
        tk.Frame(self.env_card, bg=Theme.PANEL_BORDER, height=1).pack(fill="x", padx=20, pady=(0, 10))

        self.env_grid = tk.Frame(self.env_card, bg=card_bg)
        self.env_grid.pack(fill="x", padx=20, pady=(0, 15))

        entry_kwargs = {
            "bg": "#0F172A", "fg": Theme.TEXT, "insertbackground": Theme.ACCENT, "bd": 0,
            "highlightthickness": 1, "highlightbackground": Theme.PANEL_BORDER,
            "highlightcolor": Theme.ACCENT, "font": Theme.FONT_LABEL, "width": 24,
        }

        fields = [
            ("Gezegen Sıcaklığı (°C):", self.send_ext_temp, "📡 Dış Sıcaklığı İşle", domain.MARS_SURFACE_TEMP_RANGE_C),
            ("Atmosfer Metan Gazı (ppb):", self.send_methane_data, "🧪 Metan Analizi", domain.MARS_METHANE_BACKGROUND_RANGE_PPB),
            ("Toprak Organik Madde (%):", self.send_organic_data, "⚠️ Organik Tarama", domain.MARS_ORGANIC_CARBON_RANGE_PCT),
            ("Aracın İç Sıcaklığı (°C):", self.send_int_temp, "📟 İç Sıcaklığı İşle", domain.ROVER_INTERNAL_SAFE_RANGE_C),
        ]

        self.entries = {}
        row = 0
        for i, (l_text, cmd, b_text, ref_range) in enumerate(fields):
            tk.Label(self.env_grid, text=l_text, bg=card_bg, fg=Theme.TEXT, font=Theme.FONT_LABEL).grid(row=row, column=0, sticky="w", pady=(6, 0))
            ent = tk.Entry(self.env_grid, **entry_kwargs)
            ent.grid(row=row, column=1, padx=15, pady=(6, 0))
            self.entries[i] = ent
            self.create_hover_btn(
                self.env_grid, b_text, Theme.NEUTRAL, Theme.NEUTRAL_HOVER, Theme.NEUTRAL_ACTIVE, cmd,
                font=Theme.FONT_BTN, padx=15, pady=4,
            ).grid(row=row, column=2, padx=5, pady=(6, 0), sticky="w")
            row += 1
            tk.Label(self.env_grid, text=ref_range.label(), bg=card_bg, fg=Theme.MUTED, font=Theme.FONT_HINT).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 4))
            row += 1

        self.ext_temp_entry = self.entries[0]
        self.methane_entry = self.entries[1]
        self.organic_entry = self.entries[2]
        self.int_temp_entry = self.entries[3]

    def _build_camera_card(self):
        card_bg = Theme.CARD_BG
        self.cam_card = tk.Frame(self.left_panel, bg=card_bg, bd=0)
        self.cam_card.pack(fill="both", expand=True, pady=(10, 0))

        tk.Label(self.cam_card, text="YAPAY ZEKA GÖRÜNTÜ İŞLEME VE TELEMETRİ", bg=card_bg, fg=Theme.TEXT_DIM, font=Theme.FONT_TITLE).pack(anchor="w", padx=20, pady=(15, 5))
        tk.Frame(self.cam_card, bg=Theme.PANEL_BORDER, height=1).pack(fill="x", padx=20, pady=(0, 10))

        self.cam_grid = tk.Frame(self.cam_card, bg=card_bg)
        self.cam_grid.pack(fill="x", padx=20, pady=(0, 5))

        self.btn_img1 = self.create_hover_btn(self.cam_grid, "📷 1. Fotoğraf (Eski)", "#0F172A", Theme.CARD_BG, "#0B1121", self.select_image_1, font=Theme.FONT_BTN, height=2)
        self.btn_img1.grid(row=0, column=0, pady=5, padx=5, sticky="ew")

        self.lbl_img1 = tk.Label(self.cam_grid, text="SİNYAL\nYOK", bg="#0F172A", fg=Theme.MUTED, width=20, height=5, font=(Theme.FONT_FAMILY, 8, "bold"), bd=1, relief="solid", highlightbackground=Theme.PANEL_BORDER)
        self.lbl_img1.grid(row=0, column=1, padx=10)

        self.btn_img2 = self.create_hover_btn(self.cam_grid, "📷 2. Fotoğraf (Yeni)", "#0F172A", Theme.CARD_BG, "#0B1121", self.select_image_2, font=Theme.FONT_BTN, height=2)
        self.btn_img2.grid(row=0, column=2, pady=5, padx=5, sticky="ew")

        self.lbl_img2 = tk.Label(self.cam_grid, text="SİNYAL\nYOK", bg="#0F172A", fg=Theme.MUTED, width=20, height=5, font=(Theme.FONT_FAMILY, 8, "bold"), bd=1, relief="solid", highlightbackground=Theme.PANEL_BORDER)
        self.lbl_img2.grid(row=0, column=3, padx=10)

        for col in range(4):
            self.cam_grid.grid_columnconfigure(col, weight=1)

        act_frame = tk.Frame(self.cam_card, bg=card_bg)
        act_frame.pack(fill="x", padx=20, pady=(5, 15))
        act_frame.grid_columnconfigure(0, weight=1)
        act_frame.grid_columnconfigure(1, weight=1)

        self.btn_start = self.create_hover_btn(act_frame, "🚀 Otonom Veri Aktarımını Başlat", Theme.PRIMARY, Theme.PRIMARY_HOVER, Theme.PRIMARY_ACTIVE, self.process_images_demo, font=Theme.FONT_BTN_BIG, pady=10)
        self.btn_start.grid(row=0, column=0, pady=5, padx=5, sticky="ew")

        self.btn_request_hd = self.create_hover_btn(act_frame, "🛰️ Dünyadan Orijinal Fotoğrafı İste", Theme.PRIMARY, Theme.PRIMARY_HOVER, Theme.PRIMARY_ACTIVE, self.request_original_images, font=Theme.FONT_BTN_BIG, pady=10)
        self.btn_request_hd.config(state="disabled")
        self.btn_request_hd.grid(row=0, column=1, pady=5, padx=5, sticky="ew")

        self.create_hover_btn(act_frame, "🔄 Görselleri Temizle", "#0F172A", Theme.CARD_BG, "#0B1121", self.reset_ui, font=Theme.FONT_BTN, pady=6).grid(row=1, column=0, pady=2, padx=5, sticky="ew")
        self.btn_app_fs = self.create_hover_btn(act_frame, "🖥️ Tam Ekrana Geç (F10)", "#0F172A", Theme.CARD_BG, "#0B1121", self.toggle_app_fullscreen, font=Theme.FONT_BTN, pady=6)
        self.btn_app_fs.grid(row=1, column=1, pady=2, padx=5, sticky="ew")

    def _build_log_card(self):
        card_bg = Theme.CARD_BG
        self.log_card = tk.Frame(self.right_panel, bg=card_bg, bd=0)
        self.log_card.pack(fill="both", expand=True)

        self.log_top = tk.Frame(self.log_card, bg=card_bg)
        self.log_top.pack(side="top", fill="x", padx=20, pady=(15, 5))

        tk.Label(self.log_top, text="DSN İLETİŞİM TERMİNALİ", bg=card_bg, fg=Theme.TEXT_DIM, font=Theme.FONT_TITLE).pack(side="left")

        self.btn_log_fs = self.create_hover_btn(self.log_top, "💻 Büyüt (F11)", Theme.NEUTRAL, Theme.NEUTRAL_HOVER, Theme.NEUTRAL_ACTIVE, self.toggle_log_fullscreen, font=Theme.FONT_BTN, padx=8, pady=3)
        self.btn_log_fs.pack(side="right", padx=(4, 0))

        self.btn_show_stats = self.create_hover_btn(self.log_top, "📈 İstatistikler", Theme.NEUTRAL, Theme.NEUTRAL_HOVER, Theme.NEUTRAL_ACTIVE, self.show_telemetry_stats, font=Theme.FONT_BTN, padx=8, pady=3)
        self.btn_show_stats.pack(side="right", padx=(4, 0))

        self.btn_export_csv = self.create_hover_btn(self.log_top, "📊 CSV İhraç", Theme.NEUTRAL, Theme.NEUTRAL_HOVER, Theme.NEUTRAL_ACTIVE, self.export_telemetry_csv, font=Theme.FONT_BTN, padx=8, pady=3)
        self.btn_export_csv.pack(side="right", padx=(4, 0))

        self.btn_exit_log_fs = self.create_hover_btn(self.log_top, "🔙 Normale Dön (ESC)", Theme.DANGER, Theme.DANGER_HOVER, Theme.DANGER_ACTIVE, self.exit_log_fullscreen, font=Theme.FONT_BTN, padx=10, pady=3)

        self.log_internal = tk.Frame(self.log_card, bg=Theme.LOG_BG, bd=1, relief="solid")
        self.log_internal.pack(fill="both", expand=True, padx=20, pady=(0, 15))

        self.log_text = tk.Text(self.log_internal, width=80, height=10, state="disabled", bg=Theme.LOG_BG, fg=Theme.LOG_DEFAULT, font=Theme.FONT_LOG, wrap="none", bd=0, relief="flat", padx=15, pady=15, insertbackground=Theme.LOG_DEFAULT)
        for tag_name, color in Theme.LOG_TAG_COLORS.items():
            self.log_text.tag_configure(tag_name, foreground=color)

        self.v_scroll = tk.Scrollbar(self.log_internal, orient="vertical", command=self.log_text.yview)
        self.h_scroll = tk.Scrollbar(self.log_internal, orient="horizontal", command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=self.v_scroll.set, xscrollcommand=self.h_scroll.set)

        self.h_scroll.pack(side="bottom", fill="x")
        self.v_scroll.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

    def reset_ui(self):
        self.img1_path = None
        self.img2_path = None
        self.ui_photo1 = None
        self.ui_photo2 = None
        self.saved_hd_images.clear()
        self.btn_request_hd.config(state="disabled")
        self.lbl_img1.config(image="", text="SİNYAL\nYOK", width=20, height=5)
        self.lbl_img2.config(image="", text="SİNYAL\nYOK", width=20, height=5)
        self.ext_temp_entry.delete(0, tk.END)
        self.int_temp_entry.delete(0, tk.END)
        self.methane_entry.delete(0, tk.END)
        self.organic_entry.delete(0, tk.END)

    def toggle_app_fullscreen(self):
        if self.log_fullscreen:
            return
        self.app_fullscreen = not self.app_fullscreen
        self.root.attributes("-fullscreen", self.app_fullscreen)
        self.btn_app_fs.config(text="🔙 Tam Ekrandan Çık (F10 / ESC)" if self.app_fullscreen else "🖥️ Tam Ekrana Geç (F10)")

    def toggle_log_fullscreen(self):
        if self.log_fullscreen:
            return
        self.log_fullscreen = True
        self.left_panel.pack_forget()
        self.main_container.pack_configure(padx=0, pady=0)
        self.right_panel.pack_configure(padx=0, pady=0)
        self.root.attributes("-fullscreen", True)
        self.btn_log_fs.pack_forget()
        self.btn_exit_log_fs.pack(side="right", padx=5)

    def exit_log_fullscreen(self):
        if not self.log_fullscreen:
            return
        self.log_fullscreen = False
        self.root.attributes("-fullscreen", self.app_fullscreen)
        self.btn_exit_log_fs.pack_forget()
        self.btn_log_fs.pack(side="right", padx=5)
        self.main_container.pack_configure(padx=20, pady=20)
        self.right_panel.pack_configure(padx=(10, 0))
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10), before=self.right_panel)

    def handle_escape(self):
        if self.log_fullscreen:
            self.exit_log_fullscreen()
        elif self.app_fullscreen:
            self.toggle_app_fullscreen()

    def log(self, message: str):
        self.log_text.config(state="normal")
        for line in message.split("\n"):
            match = _LOG_TAG_PATTERN.match(line)
            tag = match.group(1) if match and match.group(1) in Theme.LOG_TAG_COLORS else None
            if tag:
                self.log_text.insert(tk.END, line + "\n", tag)
            else:
                self.log_text.insert(tk.END, line + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def log_image(self, img, text_label: str, crisp: bool = False):
        display_img = img.copy()
        sinir = config.LOG_IMAGE_MAX_PX
        if not crisp and max(display_img.size) > sinir:
            display_img.thumbnail((sinir, sinir), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(display_img)
        self.log_images.append(tk_img)

        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, f"{text_label}\n")
        self.log_text.image_create(tk.END, image=tk_img)
        self.log_text.insert(tk.END, "\n\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def send_ext_temp(self):
        try:
            temp = float(self.ext_temp_entry.get())
        except ValueError:
            messagebox.showerror("Hata", "Lütfen geçerli bir dış sıcaklık değeri girin.")
            return
        self.log("--- DIŞ SICAKLIK VERİ İŞLEMİ (Gezegen Sıcaklığı) ---")
        delta = abs(temp - self.last_ext_temp) if self.last_ext_temp is not None else None
        decision = sensor_logic.evaluate_ext_temp(temp, self.last_ext_temp)
        for line in decision.messages:
            self.log(line)
        if decision.should_send:
            self.last_ext_temp = temp
        self.db.log_sensor_reading(
            sensor_name="Dış Sıcaklık",
            raw_value=temp,
            unit="°C",
            delta_value=delta,
            transmitted=decision.should_send,
            compressed_bytes=len(decision.compressed) if decision.compressed else 0,
            summary_message=" | ".join(decision.messages[-2:]),
        )
        self.log("")

    def send_methane_data(self):
        try:
            methane_val = float(self.methane_entry.get())
        except ValueError:
            messagebox.showerror("Hata", "Lütfen geçerli bir metan değeri (ppb) girin.")
            return
        self.log("--- ASTROBİYOLOJİ İŞLEMİ: METAN (CH4) ANALİZİ ---")
        delta = abs(methane_val - self.last_methane) if self.last_methane is not None else None
        decision = sensor_logic.evaluate_methane(methane_val, self.last_methane)
        for line in decision.messages:
            self.log(line)
        if decision.should_send:
            self.last_methane = methane_val
        self.db.log_sensor_reading(
            sensor_name="Atmosferik Metan",
            raw_value=methane_val,
            unit="ppb",
            delta_value=delta,
            transmitted=decision.should_send,
            compressed_bytes=len(decision.compressed) if decision.compressed else 0,
            summary_message=" | ".join(decision.messages[-2:]),
        )
        self.log("")

    def send_organic_data(self):
        try:
            organic_val = float(self.organic_entry.get())
        except ValueError:
            messagebox.showerror("Hata", "Lütfen geçerli bir organik madde oranı (%) girin.")
            return
        self.log("--- ASTROBİYOLOJİ İŞLEMİ: ORGANİK MADDE (AMİNOASİT) TARAMASI ---")
        decision = sensor_logic.evaluate_organic(organic_val)
        for line in decision.messages:
            self.log(line)
        self.last_organic = organic_val
        self.db.log_sensor_reading(
            sensor_name="Organik Madde",
            raw_value=organic_val,
            unit="%",
            delta_value=None,
            transmitted=decision.should_send,
            compressed_bytes=len(decision.compressed) if decision.compressed else 0,
            summary_message=" | ".join(decision.messages[-2:]),
        )
        self.log("")

    def send_int_temp(self):
        try:
            temp = float(self.int_temp_entry.get())
        except ValueError:
            messagebox.showerror("Hata", "Lütfen geçerli bir iç sıcaklık değeri girin.")
            return
        self.log("--- İÇ SICAKLIK VERİ İŞLEMİ (Aracın İç Sıcaklığı) ---")
        decision = sensor_logic.evaluate_int_temp(temp)
        for line in decision.messages:
            self.log(line)
        self.db.log_sensor_reading(
            sensor_name="İç Sıcaklık",
            raw_value=temp,
            unit="°C",
            delta_value=None,
            transmitted=decision.should_send,
            compressed_bytes=len(decision.compressed) if decision.compressed else 0,
            summary_message=" | ".join(decision.messages[-2:]),
        )
        self.log("")

    def select_image_1(self):
        filepath = filedialog.askopenfilename(title="1. Fotoğrafı Seç", filetypes=[("Resim Dosyaları", "*.png;*.jpg;*.jpeg;*.bmp")])
        if filepath:
            self.img1_path = filepath
            img = Image.open(filepath).convert("RGB")
            img.thumbnail((130, 130))
            self.ui_photo1 = ImageTk.PhotoImage(img)
            self.lbl_img1.config(image=self.ui_photo1, width=130, height=130)

    def select_image_2(self):
        filepath = filedialog.askopenfilename(title="2. Fotoğrafı Seç", filetypes=[("Resim Dosyaları", "*.png;*.jpg;*.jpeg;*.bmp")])
        if filepath:
            self.img2_path = filepath
            img = Image.open(filepath).convert("RGB")
            img.thumbnail((130, 130))
            self.ui_photo2 = ImageTk.PhotoImage(img)
            self.lbl_img2.config(image=self.ui_photo2, width=130, height=130)

    def request_original_images(self):
        if not self.saved_hd_images:
            return

        self.log("\n!!! DÜNYA MERKEZ KOMUTA İSTASYONU TALEBİ !!!")
        self.log("[TALEP] Düşük çözünürlüklü parçaların veya görsellerin Orijinal (Yüksek Çözünürlük) halleri hedefleniyor.")
        self.log(f"[SİSTEM] Toplam {len(self.saved_hd_images)} adet tam çözünürlüklü ham veri (HD) Mars'tan istendi.")
        self.log("[YÖNLENDİRME AKTİF] Mars (Edge) > Uzay Ağı (DSN) > Dünya Merkez İletimi başlatıldı...")
        self.log("[UYARI] Bant genişliği limiti aşılıyor! Yüksek paket transferi sağlanıyor...")

        for name, img in self.saved_hd_images.items():
            comp = image_pipeline.advanced_image_compress(img, quality_level=config.JPEG_QUALITY_HD)
            self.log(f"[BAŞARILI] '{name}' Orijinal 4K-HD Boyutta Dünya'ya yönlendirildi! (Gerçek İletim Boyutu: {len(comp)} bayt)")
            self.log_image(img, f"📡 TAM ÇÖZÜNÜRLÜKLÜ ORİJİNAL GÖRSEL ({name}):")

        self.log("--- Bütün yüksek çözünürlüklü orijinal veri aktarımları başarıyla Dünya'ya yönlendirildi. ---\n")
        self.saved_hd_images.clear()
        self.btn_request_hd.config(state="disabled")

    def _set_busy(self, busy: bool):
        self._busy = busy
        self.btn_start.config(
            state="disabled" if busy else "normal",
            text="⏳ Analiz Ediliyor..." if busy else "🚀 Otonom Veri Aktarımını Başlat",
        )

    def process_images_demo(self):
        if not HAS_PIL:
            messagebox.showerror("Hata", "Pillow yüklü değil.")
            return
        if not self.local_detector.is_available:
            messagebox.showerror("Hata", "PROVISION karar motoru yüklenemedi.")
            return
        if self._busy:
            return
        if not self.img1_path and not self.img2_path:
            messagebox.showwarning("Eksik", "Lütfen en az bir fotoğraf seçin.")
            return

        self._set_busy(True)
        if self.img1_path and self.img2_path:
            self._start_worker(self._run_dual_analysis, self.img1_path, self.img2_path)
        else:
            path = self.img1_path or self.img2_path
            self._start_worker(self._run_single_analysis, path)

    def _start_worker(self, hedef, *args):
        def sarmalayici():
            try:
                hedef(*args)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._ui_queue.put(("error", f"Analiz sırasında beklenmeyen hata: {exc}"))
                self._ui_queue.put(("busy", False))

        threading.Thread(target=sarmalayici, daemon=True).start()

    def _sensor_context(self) -> str:
        return format_sensor_context(self.last_ext_temp, self.last_methane, self.last_organic)

    def _ai_mode_note(self) -> str:
        if self.local_detector.model_active:
            accuracy = self.local_detector.model_info.get("test_dogrulugu")
            suffix = f" (test doğruluğu %{accuracy * 100:.1f})" if accuracy else ""
            return (
                "Analiz rover üzerindeki PROVISION sinir ağıyla yapılıyor"
                f"{suffix} - internet bağlantısı kullanılmıyor."
            )
        reason = (
            "devre kesici açık" if self.local_detector.breaker.state == "OPEN"
            else "model yüklü değil"
        )
        return (
            f"PROVISION sinir ağı devre dışı ({reason}). Sistem GEOMETRİK KİP'e düştü: "
            "bölgeler bulunuyor ancak sınıflandırılmıyor."
        )

    def _analysis_mode_name(self, base: str) -> str:
        return base if self.local_detector.model_active else f"{base} (GEOMETRİK)"

    def _run_single_analysis(self, img_path: str):
        q = self._ui_queue
        file_name = os.path.basename(img_path)
        q.put(("log", f"--- TEKLİ FOTOĞRAF (PROVISION YEREL KEŞİF) ANALİZİ: '{file_name}' ---"))

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as exc:
            q.put(("error", f"Fotoğraf okunamadı: {exc}"))
            q.put(("busy", False))
            return

        if not self.local_detector.is_available:
            q.put(("error", "PROVISION karar motoru yüklenemedi."))
            q.put(("busy", False))
            return

        analysis_img = image_pipeline.resize_for_analysis(img)
        mode_note = self._ai_mode_note()
        q.put(("log", f"[SİSTEM] {mode_note}"))

        detections = self.local_detector.detect_single_anomalies(analysis_img)
        analysis_mode = self._analysis_mode_name("TEKLİ_ANOMALİ")

        detections, dropped = filter_by_confidence(detections)
        if dropped:
            q.put(("log", f"[SİSTEM] Güven eşiğinin (%{config.MIN_DETECTION_CONFIDENCE}) altında kalan {dropped} düşük güvenilirlikli tespit filtrelendi."))

        if not detections:
            q.put(("log", "[PROVISION-SONUÇ] Kayda değer bir anomali bulunamadı."))
            q.put(("log", "[ATLANDI] Dünya'ya görüntü gönderilmedi.\n"))
            self.db.log_vision_analysis(
                analysis_mode=analysis_mode,
                detection_count=0,
                transmitted=False,
                crop_bytes=0,
                labels_summary="Anomali yok",
                top_confidence=0,
            )
            q.put(("busy", False))
            return

        valid = 0
        total_crop_bytes = 0
        for det in detections:
            if valid >= config.MAX_ANOMALIES_PER_PASS:
                q.put(("log", "[SİSTEM] Maksimum anomali tespit kısıtına ulaşıldı. Geri kalan önemsiz detaylar filtrelendi."))
                break

            box = image_pipeline.crop_with_padding(img, det.ymin, det.xmin, det.ymax, det.xmax, motion=False)
            if box is None:
                q.put(("log", "[ATLANDI] İşlenemeyen sınır (BBOX) tespit edildi.\n"))
                continue

            transmitted = image_pipeline.make_transmission_preview(img, box)
            valid += 1
            crop_size = len(transmitted.compressed_bytes)
            total_crop_bytes += crop_size
            hd_key = f"{file_name}_Anomali_{valid}"
            q.put(("save_hd", hd_key, img))
            q.put(("log", f"[GÖREV BAŞARILI - Hedef #{valid}] {det.label} | Güven: %{det.confidence}"))
            q.put(("log", f"  > Gerekçe: {det.justification}"))
            q.put(("log", f"  > Format: {transmitted.format_used} | Boyut: {crop_size} bayt | Bant Genişliği Tasarrufu: %{transmitted.savings_pct}"))
            q.put(("log_image", transmitted.display_image,
                   f"Kırpılmış Hazır Çıktı #{valid} ({transmitted.format_used}):",
                   True))

        self.db.log_vision_analysis(
            analysis_mode=analysis_mode,
            detection_count=len(detections),
            transmitted=(valid > 0),
            crop_bytes=total_crop_bytes,
            labels_summary=", ".join(d.label for d in detections[:valid]),
            top_confidence=max((d.confidence for d in detections), default=0),
        )

        if valid == 0:
            q.put(("log", "[ATLANDI] İşlenebilir koordinatlara sahip geçerli bir biyolojik iz tespit edilemedi.\n"))
        else:
            q.put(("log", f"[ÇOKLU HEDEF BİLDİRİMİ] Toplam {valid} adet farklı formasyon tek tek ayrıştırılıp merkeze bağımsız kulelerle iletildi!\n"))
        q.put(("busy", False))

    def _run_dual_analysis(self, path1: str, path2: str):
        q = self._ui_queue
        file1, file2 = os.path.basename(path1), os.path.basename(path2)
        q.put(("log", f"--- ÇİFT FOTOĞRAF (FARKLILIK TESPİTİ) ANALİZİ: '{file1}' vs '{file2}' ---"))

        try:
            img1 = Image.open(path1).convert("RGB")
            img2 = Image.open(path2).convert("RGB")
        except Exception as exc:
            q.put(("error", f"Fotoğraf okunamadı: {exc}"))
            q.put(("busy", False))
            return

        if not self.local_detector.is_available:
            q.put(("error", "PROVISION karar motoru yüklenemedi."))
            q.put(("busy", False))
            return

        analysis_img1 = image_pipeline.resize_for_analysis(img1)
        analysis_img2 = image_pipeline.resize_for_analysis(img2)
        q.put(("log", f"[SİSTEM] {self._ai_mode_note()}"))

        detections = self.local_detector.detect_dual_changes(analysis_img1, analysis_img2)
        analysis_mode = self._analysis_mode_name("ÇİFTLİ_DEĞİŞİM")

        kip = self.local_detector.last_mode
        oran = self.local_detector.last_change_ratio
        if kip == "bolge_esleme":
            q.put(("log",
                   f"[SİSTEM] Kareler arası fark %{oran * 100:.1f} - kameranın kaydığı "
                   "anlaşıldı. Piksel karşılaştırması güvenilmez olacağı için BÖLGE EŞLEME "
                   "kipine geçildi: her karede anomali bölgeleri ayrı bulunup eşleştiriliyor. "
                   "Araca sabit bağlı donanım (güverte, tekerlek, robot kolu) her iki karede "
                   "de aynı yerde çıktığı için kendiliğinden eleniyor."))
        elif kip == "piksel_farki":
            q.put(("log",
                   f"[SİSTEM] Kareler hizalı (fark %{oran * 100:.1f}) - piksel karşılaştırması "
                   "kipi kullanılıyor."))

        detections, dropped = filter_by_confidence(detections)
        if dropped:
            q.put(("log", f"[SİSTEM] Güven eşiğinin (%{config.MIN_DETECTION_CONFIDENCE}) altında kalan {dropped} düşük güvenilirlikli tespit filtrelendi."))

        if not detections:
            q.put(("log", "[PROVISION-SONUÇ] İki görüntü arasında anlamlı değişiklik saptanmadı."))
            q.put(("log", "[ATLANDI] Telemetri aktarım tamamen engellendi.\n"))
            self.db.log_vision_analysis(
                analysis_mode=analysis_mode,
                detection_count=0,
                transmitted=False,
                crop_bytes=0,
                labels_summary="Değişim yok",
                top_confidence=0,
            )
            q.put(("busy", False))
            return

        valid = 0
        total_crop_bytes = 0
        for det in detections:
            if valid >= config.MAX_ANOMALIES_PER_PASS:
                q.put(("log", "[SİSTEM] Maksimum değişim tespit kısıtına ulaşıldı. Geri kalan ufak farklılıklar filtrelendi."))
                break

            is_motion = True
            q.put(("log", f"[KİNETİK ANALİZ EŞLEŞMESİ - Hedef #{valid + 1}] '{det.label}' değişimi! Hedef takibi için çerçeve bir miktar genişletiliyor."))

            box = image_pipeline.crop_with_padding(img2, det.ymin, det.xmin, det.ymax, det.xmax, motion=is_motion)
            if box is None:
                q.put(("log", "[ATLANDI] İşlenemeyen sınır (BBOX) tespit edildi.\n"))
                continue

            transmitted = image_pipeline.make_transmission_preview(img2, box)
            valid += 1
            crop_size = len(transmitted.compressed_bytes)
            total_crop_bytes += crop_size
            hd_key = f"{file2}_Dinamik_Iz_{valid}"
            q.put(("save_hd", hd_key, img2))
            q.put(("log", f"[GÖREV BAŞARILI - Hedef #{valid}] Tür: {det.label} | Güven: %{det.confidence}"))
            q.put(("log", f"  > Gerekçe: {det.justification}"))
            q.put(("log", f"  > Format: {transmitted.format_used} | Boyut: {crop_size} bayt | Bant Genişliği Tasarrufu: %{transmitted.savings_pct}"))
            q.put(("log_image", transmitted.display_image,
                   f"Kırpılmış Sonuç #{valid} ({det.label} / {transmitted.format_used}):",
                   True))

        self.db.log_vision_analysis(
            analysis_mode=analysis_mode,
            detection_count=len(detections),
            transmitted=(valid > 0),
            crop_bytes=total_crop_bytes,
            labels_summary=", ".join(d.label for d in detections[:valid]),
            top_confidence=max((d.confidence for d in detections), default=0),
        )

        if valid == 0:
            q.put(("log", "[ATLANDI] İşlenebilir koordinatlara sahip geçerli değişim tespit edilemedi.\n"))
        else:
            q.put(("log", f"[ÇOKLU HEDEF BİLDİRİMİ] Toplamda {valid} adet dinamik değişiklik/hareket ayrıştırılıp bağımsız paketler olarak Dünya'ya iletildi!\n"))
        q.put(("busy", False))

    def export_telemetry_csv(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Dosyaları", "*.csv")],
            initialfile="mars_rover_telemetri.csv",
            title="Telemetri Verilerini CSV Olarak Kaydet",
        )
        if filepath:
            try:
                count = self.db.export_sensor_logs_to_csv(filepath)
                self.log(f"[BİLGİ] Toplam {count} adet telemetri kaydı '{os.path.basename(filepath)}' dosyasına ihraç edildi.")
                messagebox.showinfo("Başarılı", f"{count} kayıt başarıyla kaydedildi:\n{filepath}")
            except Exception as exc:
                messagebox.showerror("Hata", f"Dışa aktarma başarısız: {exc}")

    def show_telemetry_stats(self):
        stats = self.db.get_telemetry_stats()
        self.log("--- EDGE COMPUTING & TELEMETRİ İSTATİSTİKLERİ ---")
        self.log(f"  > Toplam Sensör Okuması: {stats['total_sensor_readings']} adet")
        self.log(f"  > İletilen Sensör Verisi: {stats['sensor_transmitted']} adet")
        self.log(f"  > Engellenen/Tasarruf Sağlanan: {stats['sensor_skipped']} adet (Sensör Tasarrufu: %{stats['sensor_savings_pct']})")
        self.log(f"  > Toplam Görsel Analiz: {stats['total_vision_analyses']} adet (İletilen: {stats['vision_transmitted']})")
        self.log(f"  > Merkez İstasyonuna Aktarılan Toplam Veri: {stats['total_transmitted_bytes']} bayt")
        self.log("")

    def _poll_queue(self):
        try:
            while True:
                item = self._ui_queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.log(item[1])
                elif kind == "log_image":
                    self.log_image(item[1], item[2], crisp=(len(item) > 3 and item[3]))
                elif kind == "save_hd":
                    _, key, img = item
                    self.saved_hd_images[key] = img
                    self.btn_request_hd.config(state="normal")
                elif kind == "error":
                    self.log(f"[HATA] {item[1]}")
                    messagebox.showerror("Analiz Hatası", item[1])
                elif kind == "busy":
                    self._set_busy(item[1])
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)
