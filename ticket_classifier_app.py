from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import joblib
import re
import numpy as np


MODEL_PATH = Path("models/final_model.joblib")

def clean_text(text: str | None) -> str:
    if not text:
        return ""
    GREETING = {"dear", "hello", "customer", "support", "support,"}
    PUNCTUATIONS = re.compile(r"[^\w\s]")
    # Remove punctuations
    cleaned_text = PUNCTUATIONS.sub(" ", text.lower().replace("\\n", " "))
    
    # Convert to lower case & literal "\n" to spaces
    words = cleaned_text.lower().replace("\\n", " ").split()
    
    # Advance past greeting words at the very start only
    i = 0
    while i < len(words):
        cleaned = words[i].lower()
        if cleaned in GREETING:
            i += 1
        else:
            break

    return " ".join(words[i:])

class TicketClassifierApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("IT Ticket Type Classifier")
        self.root.geometry("800x500")

        # Check if the saved model can be read
        if not MODEL_PATH.exists():
            messagebox.showerror("Model not found!")
            root.destroy()
            return
        
        # Load pipeline estimator
        self.pipeline = joblib.load(MODEL_PATH)
        # Unpack pipeline
        self.tfidf = self.pipeline.named_steps["tfidf"]
        self.nb = self.pipeline.named_steps["nb"]

        self.generate_ui()

    def generate_ui(self):
        # Main app title
        header = tk.Frame(root, bg="#020f27")
        header.pack(fill="x", padx=0, pady=12)
        tk.Label(
            header,
            text = "🤖",
            font = ("Segoe UI Emoji", 15, 'bold'),
            pady = 5,
            anchor="w",
            fg="#C7FFE9",
            bg="#020f27",
        ).pack(side="left", padx=(23, 2))

        tk.Label(
            header,
            text = "APU IT SUPPORT TICKET CLASSIFIER APP",
            font = ("Aptos", 15, 'bold'),
            pady = 15,
            padx = 10,
            anchor="w",
            fg="#C7D9FF",
            bg="#020f27",

        ).pack(side="left", pady=(10, 5))

        # Section label for text input
        tk.Label(
            text = "Please input text:",
            font = ("Aptos", 10, 'bold'),
            anchor="w",
        )

        # Editor text box
        editor_frame = tk.Frame(
            bg="#ffffff", 
            highlightbackground="#3dcfe2", 
            highlightthickness=1
        )
        editor_frame.pack(fill="x", padx=(20,20), pady=(10,10))

        self.text_input = tk.Text(
            editor_frame,
            height = 10,
            font = ("Consolas", 11),
            bg = '#ffffff',
            padx = 10,
            pady = 5,
            wrap = "word",
        )
        
        self.text_input.pack(fill="both", expand=True)

        # Row for button
        btn_row = tk.Frame(self.root, bg="#f5f6f8")
        btn_row.pack(fill="x", pady=(5, 10))

        submit_button = tk.Button(
            btn_row,
            text = "Submit",
            font = ("Aptos", 10, 'bold'),
            bg="#1e30ca",
            fg="#ffffff",
            activebackground="#92a2ff",
            activeforeground="#ffffff",
            padx = 2,
            pady = 3,
            command=self.classify_ticket,
        )
        
        submit_button.pack(side='left', padx=(20,20), pady=(0,0))

        # Result output
        output = tk.Frame(
            bg="#ffffff",
            highlightbackground="#e5e7eb",
            highlightthickness=1,
            padx=18,
            pady=14,
        )
        output.pack(fill="both", expand=True)

        tk.Label(
            output,
            text="Predicted Ticket Type:",
            font=("Segoe UI", 10, "bold"),
            fg="#1f2937",
            bg="#ffffff",
            anchor="w",
        ).pack(fill="x")

        self.result_lbl = tk.Label(
            output,
            text="PENDING",
            font=("Segoe UI", 14, "bold"),
            fg="#882031",
            bg="#ffffff",
            anchor="w",
        )
        self.result_lbl.pack(fill="x", pady=(6, 0))

    def classify_ticket(self) -> None:
        raw_text = self.text_input.get("1.0", "end").strip()
        if not raw_text:
            messagebox.showwarning("No text detected!","Please input text!")
            return

        self.result_lbl.config(text="...", fg="#1fb2bd")
        self.root.update_idletasks()

        cleaned = clean_text(raw_text) or ""
        pred_label = str(self.pipeline.predict([cleaned])[0])

        self.root.after(100, lambda lbl=pred_label: self.result_lbl.config(text=lbl))


if __name__ == "__main__":
    root = tk.Tk()
    app = TicketClassifierApp(root)
    root.mainloop()