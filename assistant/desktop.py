from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from .config import AppSettings
from .service import AssistantService

DEFAULT_SETTINGS_PATH = Path.home() / ".tiny-assistant" / "settings.json"

PIXEL_FACE = [
    "................",
    ".....HHHHHH.....",
    "...HHHHHHHHHH...",
    "..HHSSSSSSSSHH..",
    ".HSSSSSSSSSSSSH.",
    ".HSSSSSSSSSSSSH.",
    ".HSSEESSSSEESSH.",
    ".HSSEESSSSEESSH.",
    ".HSSSSSSSSSSSSH.",
    ".HSSSMMMMSSSSH..",
    ".HSSSSSSSSSSSSH.",
    "..HSSSSSSSSHH...",
    "...HHHHHHHHHH...",
    ".....SSSSSS.....",
    "......SSSS......",
    "................",
]

FACE_COLORS = {
    "H": "#5b3a29",
    "S": "#f2c49b",
    "E": "#222222",
    "M": "#b34a4a",
}


def draw_pixel_face(canvas: tk.Canvas) -> None:
    cell_size = 8
    canvas.delete("all")
    for row_index, row in enumerate(PIXEL_FACE):
        for column_index, pixel in enumerate(row):
            if pixel == ".":
                continue
            color = FACE_COLORS[pixel]
            canvas.create_rectangle(
                column_index * cell_size,
                row_index * cell_size,
                (column_index + 1) * cell_size,
                (row_index + 1) * cell_size,
                fill=color,
                outline=color,
            )
    canvas.configure(width=16 * cell_size, height=16 * cell_size)


class AssistantApp:
    def __init__(self, root: tk.Tk, settings_path: Path = DEFAULT_SETTINGS_PATH) -> None:
        self.root = root
        self.settings_path = settings_path
        try:
            self.settings = AppSettings.load(settings_path)
        except (OSError, ValueError):
            self.settings = AppSettings()
        self.service = AssistantService(self.settings)
        self.result_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.root.title("Tiny Assistant")
        self.root.geometry("960x640")
        self.root.minsize(760, 480)
        self._build_ui()
        self._append_chat("Assistant", "Merhaba! Sorunuzu yazın.")
        self._poll_results()

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(container, width=180)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        sidebar.grid_propagate(False)
        face_canvas = tk.Canvas(
            sidebar,
            width=128,
            height=128,
            highlightthickness=0,
            background="#f4f4f4",
        )
        face_canvas.pack(pady=(0, 12))
        draw_pixel_face(face_canvas)
        ttk.Label(
            sidebar,
            text=self.settings.assistant_type,
            font=("Arial", 12, "bold"),
        ).pack()
        ttk.Label(sidebar, text="Yerel asistan").pack(pady=(4, 0))

        notebook = ttk.Notebook(container)
        notebook.grid(row=0, column=1, sticky="nsew")
        self.chat_tab = ttk.Frame(notebook, padding=12)
        self.settings_tab = ttk.Frame(notebook, padding=12)
        notebook.add(self.chat_tab, text="Asistan")
        notebook.add(self.settings_tab, text="Ayarlar")
        self._build_chat_tab()
        self._build_settings_tab()

    def _build_chat_tab(self) -> None:
        self.chat_tab.rowconfigure(0, weight=1)
        self.chat_tab.columnconfigure(0, weight=1)
        self.chat_output = tk.Text(self.chat_tab, wrap="word", state="disabled")
        self.chat_output.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.chat_input = tk.Entry(self.chat_tab)
        self.chat_input.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(8, 0))
        self.chat_input.bind("<Return>", lambda event: self._send_message())
        self.send_button = ttk.Button(
            self.chat_tab,
            text="Gönder",
            command=self._send_message,
        )
        self.send_button.grid(row=1, column=1, sticky="e", pady=(8, 0))

    def _build_settings_tab(self) -> None:
        self.settings_tab.columnconfigure(1, weight=1)
        self.assistant_type_var = tk.StringVar(value=self.settings.assistant_type)
        self.model_path_var = tk.StringVar(value=self.settings.model_path)
        self.server_url_var = tk.StringVar(value=self.settings.server_url)
        self.context_size_var = tk.IntVar(value=self.settings.context_size)
        self.threads_var = tk.IntVar(value=self.settings.threads)
        self.temperature_var = tk.DoubleVar(value=self.settings.temperature)
        self.allow_file_read_var = tk.BooleanVar(value=self.settings.allow_file_read)
        self.allow_file_write_var = tk.BooleanVar(value=self.settings.allow_file_write)
        self.allow_system_commands_var = tk.BooleanVar(
            value=self.settings.allow_system_commands
        )

        ttk.Label(self.settings_tab, text="Asistan türü").grid(
            row=0, column=0, sticky="w", pady=4
        )
        ttk.Combobox(
            self.settings_tab,
            textvariable=self.assistant_type_var,
            values=["Tiny Assistant", "Local LLM"],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", pady=4)

        ttk.Label(self.settings_tab, text="Model yolu").grid(
            row=1, column=0, sticky="w", pady=4
        )
        ttk.Entry(self.settings_tab, textvariable=self.model_path_var).grid(
            row=1, column=1, sticky="ew", pady=4
        )

        ttk.Label(self.settings_tab, text="Yerel sunucu URL'si").grid(
            row=2, column=0, sticky="w", pady=4
        )
        ttk.Entry(self.settings_tab, textvariable=self.server_url_var).grid(
            row=2, column=1, sticky="ew", pady=4
        )

        ttk.Label(self.settings_tab, text="Context boyutu").grid(
            row=3, column=0, sticky="w", pady=4
        )
        ttk.Spinbox(
            self.settings_tab,
            from_=128,
            to=2048,
            textvariable=self.context_size_var,
        ).grid(row=3, column=1, sticky="ew", pady=4)

        ttk.Label(self.settings_tab, text="Thread sayısı").grid(
            row=4, column=0, sticky="w", pady=4
        )
        ttk.Spinbox(
            self.settings_tab,
            from_=1,
            to=8,
            textvariable=self.threads_var,
        ).grid(row=4, column=1, sticky="ew", pady=4)

        ttk.Label(self.settings_tab, text="Temperature").grid(
            row=5, column=0, sticky="w", pady=4
        )
        ttk.Spinbox(
            self.settings_tab,
            from_=0.1,
            to=2.0,
            increment=0.1,
            textvariable=self.temperature_var,
        ).grid(row=5, column=1, sticky="ew", pady=4)

        ttk.Checkbutton(
            self.settings_tab,
            text="Dosya okuma izni",
            variable=self.allow_file_read_var,
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(
            self.settings_tab,
            text="Dosya yazma izni",
            variable=self.allow_file_write_var,
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(
            self.settings_tab,
            text="Sistem komutu izni",
            variable=self.allow_system_commands_var,
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=4)

        ttk.Button(
            self.settings_tab,
            text="Ayarları kaydet",
            command=self._save_settings,
        ).grid(row=9, column=1, sticky="e", pady=8)

    def _save_settings(self) -> None:
        try:
            settings = AppSettings(
                assistant_type=self.assistant_type_var.get(),
                model_path=self.model_path_var.get().strip(),
                server_url=self.server_url_var.get().strip(),
                context_size=self.context_size_var.get(),
                threads=self.threads_var.get(),
                temperature=self.temperature_var.get(),
                allow_file_read=self.allow_file_read_var.get(),
                allow_file_write=self.allow_file_write_var.get(),
                allow_system_commands=self.allow_system_commands_var.get(),
            )
            settings.save(self.settings_path)
        except (OSError, ValueError, TypeError, tk.TclError) as error:
            messagebox.showerror("Ayar hatası", str(error))
            return
        self.settings = settings
        self.service = AssistantService(settings)
        self._append_chat("Assistant", "Ayarlar kaydedildi.")

    def _send_message(self) -> None:
        question = self.chat_input.get().strip()
        if not question:
            return
        self.chat_input.delete(0, "end")
        self._append_chat("You", question)
        self.send_button.configure(state="disabled")

        def worker() -> None:
            try:
                result = self.service.ask(question)
                self.result_queue.put(("response", result))
            except Exception as error:
                self.result_queue.put(("error", str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def _append_chat(self, sender: str, text: str) -> None:
        self.chat_output.configure(state="normal")
        self.chat_output.insert("end", f"{sender}: {text}\n\n")
        self.chat_output.see("end")
        self.chat_output.configure(state="disabled")

    def _poll_results(self) -> None:
        try:
            while True:
                kind, text = self.result_queue.get_nowait()
                if kind == "response":
                    self._append_chat("Assistant", text)
                else:
                    self._append_chat("Assistant", f"Hata: {text}")
        except queue.Empty:
            pass
        self.send_button.configure(state="normal")
        self.root.after(100, self._poll_results)


def main() -> None:
    root = tk.Tk()
    AssistantApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
