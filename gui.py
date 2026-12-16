import os
import platform
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import Button, Entry, Label, filedialog, messagebox, scrolledtext


def open_with_default_app(file_path):
    system = platform.system()
    if system == "Windows":
        os.startfile(file_path)
    elif system == "Darwin":
        subprocess.Popen(["open", file_path])
    else:
        subprocess.Popen(["xdg-open", file_path])


class YOLOv7DetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Sight")
        self.root.geometry("800x600")
        self.root.configure(bg="lightgray")

        self.variable_types = [str, str, int, float, float]

        default_values = [
            "yolov7.pt",
            "0",
            640,
            0.25,
            0.45,
        ]
        self.variable_values = [tk.StringVar(value=str(default)) for default in default_values]
        self.font = ("Segoe UI", 12, "bold")
        self.cap = None

        self.create_widgets()

    def create_widgets(self):
        headers = ["Weight Path", "Source Path", "Size", "Confidence", "IOU Threshold"]
        for i in range(5):
            label = Label(
                self.root,
                text=f"{headers[i]}:",
                font=self.font,
                bg="lightgray",
                fg="black",
                bd=2,
            )
            label.grid(row=i, column=0, pady=5, padx=10, sticky="e")

            entry = Entry(
                self.root,
                textvariable=self.variable_values[i],
                width=30,
                font=self.font,
                bg="white",
                fg="black",
                bd=2,
                relief=tk.SOLID,
                borderwidth=2,
            )
            entry.grid(row=i, column=1, pady=5, padx=10)

            if i in [0, 1]:
                browse_button = Button(
                    self.root,
                    text=f"Browse {headers[i]}",
                    command=lambda idx=i: self.browse_file(idx),
                    font=self.font,
                    bg="dodgerblue",
                    fg="white",
                    bd=2,
                    relief=tk.SOLID,
                    borderwidth=2,
                )
                browse_button.grid(row=i, column=2, pady=10, padx=10)

        run_button = Button(
            self.root,
            text="Run Detection",
            command=self.run_detection,
            font=self.font,
            bg="forestgreen",
            fg="white",
            relief=tk.SOLID,
            borderwidth=2,
        )
        run_button.grid(row=5, column=1, pady=20)

        self.output_text = scrolledtext.ScrolledText(
            self.root,
            wrap=tk.WORD,
            width=50,
            height=10,
            font=self.font,
            bg="white",
            bd=2,
            relief=tk.SOLID,
            borderwidth=2,
        )
        self.output_text.grid(row=6, column=1, pady=10)

        view_original_button = Button(
            self.root,
            text="View Original",
            command=self.view_original,
            font=self.font,
            bg="darkorange",
            fg="black",
            relief=tk.SOLID,
            borderwidth=2,
        )
        view_original_button.grid(row=9, column=0, pady=10)

        view_inferred_button = Button(
            self.root,
            text="View Inferred",
            command=self.view_inferred,
            font=self.font,
            bg="purple",
            fg="white",
            relief=tk.SOLID,
            borderwidth=2,
        )
        view_inferred_button.grid(row=9, column=1, pady=10)

        exit_button = Button(
            self.root,
            text="Exit",
            command=self.on_exit,
            font=self.font,
            bg="orangered",
            fg="white",
            relief=tk.SOLID,
            borderwidth=2,
        )
        exit_button.grid(row=9, column=2, pady=10)

    def browse_file(self, index):
        file_path = filedialog.askopenfilename()
        if file_path:
            self.variable_values[index].set(file_path)

    def _on_detection_finished(self, output, error, succeeded):
        self.output_text.delete(1.0, tk.END)
        self.output_text.insert(tk.END, f"Output:\n{output}\nError:\n{error}")
        if succeeded:
            messagebox.showinfo("Detection Done", "Object detection is complete!")
        else:
            messagebox.showerror("Detection Failed", "Object detection failed. Check the output log for details.")

    def run_detection(self):
        values = [var.get().strip() for var in self.variable_values]

        command = [
            sys.executable,
            "detect.py",
            "--weights", values[0],
            "--source", values[1],
            "--img-size", str(values[2]),
            "--conf-thres", str(values[3]),
            "--iou-thres", str(values[4]),
        ]

        def run_subprocess():
            try:
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                output, error, succeeded = result.stdout, result.stderr, True
            except subprocess.CalledProcessError as e:
                output, error, succeeded = e.stdout or "", e.stderr or str(e), False
            except Exception as e:
                output, error, succeeded = "", str(e), False

            self.root.after(0, self._on_detection_finished, output, error, succeeded)

        detection_thread = threading.Thread(target=run_subprocess, daemon=True)
        detection_thread.start()

    def view_original(self):
        source_path = self.variable_values[1].get().strip()
        if not source_path or source_path == "0":
            messagebox.showwarning("No Source Path", "No path to source file found")
            return
        if os.path.exists(source_path):
            try:
                open_with_default_app(source_path)
            except Exception as e:
                messagebox.showerror("Error Opening File", str(e))
        else:
            messagebox.showwarning("File Not Found", f"Source file not found: {source_path}")

    def view_inferred(self):
        output_text = self.output_text.get(1.0, tk.END)
        inferred_path = self.extract_paths(output_text, "The result is saved in:")
        if inferred_path and os.path.exists(inferred_path):
            try:
                open_with_default_app(inferred_path)
            except Exception as e:
                messagebox.showerror("Error Opening File", str(e))
        else:
            messagebox.showwarning("No Inferred Path", "No path to inferred file found")

    def extract_paths(self, text, marker):
        for line in text.splitlines():
            if marker in line:
                return line.split(marker, 1)[1].strip()
        return None

    def on_exit(self):
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = YOLOv7DetectorApp(root)
    root.mainloop()
