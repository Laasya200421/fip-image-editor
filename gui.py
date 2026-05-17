import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

import functions as ops

class ImageEditorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FIP Image Editor Pro")
        self.geometry("1300x850")
        self.minsize(1100, 750)
        
        # Color Palette
        self.colors = {
            "bg_dark": "#2b2b2b",
            "bg_panel": "#333333",
            "bg_canvas": "#1e1e1e",
            "accent": "#007acc",
            "text": "#eeeeee",
            "text_dim": "#48a2b9",
            "button": "#3c3c3c",
            "button_hover": "#4a4a4a"
        }
        
        self.configure(bg=self.colors["bg_dark"])
        
        # Style Configuration
        self.style = ttk.Style(self)
        self.style.theme_use('clam')

        self.style.configure("TFrame", background=self.colors["bg_dark"])
        self.style.configure("TLabel", background=self.colors["bg_dark"], foreground=self.colors["text"], font=("Segoe UI", 10))
        
        self.style.configure("TLabelframe", background=self.colors["bg_dark"], borderwidth=1, relief="solid")
        self.style.configure("TLabelframe.Label", background=self.colors["bg_dark"], foreground=self.colors["accent"], font=("Segoe UI", 10, "bold"))
        
        self.style.configure("TButton", 
                             background=self.colors["button"], 
                             foreground=self.colors["text"], 
                             borderwidth=0, 
                             focuscolor="none", 
                             font=("Segoe UI", 9),
                             padding=6)
        self.style.map("TButton", 
                       background=[("active", self.colors["accent"]), ("pressed", self.colors["accent"])],
                       foreground=[("active", "white")])

        self.style.configure("TMenubutton", 
                             background=self.colors["button"], 
                             foreground=self.colors["text"], 
                             borderwidth=0,
                             font=("Segoe UI", 9, "bold"),
                             padding=10)
        self.style.map("TMenubutton", background=[("active", self.colors["accent"])])

        self.style.configure("Horizontal.TScale", background=self.colors["bg_dark"], troughcolor=self.colors["bg_panel"])

        # State management
        self.img_bgr = None
        self.base_img_bgr = None
        self.original_img_bgr = None
        self.img_path = None
        self.photo = None
        
        self.undo_stack = []
        self.redo_stack = []
        self.max_history = 25
        
        self.tool = tk.StringVar(value="None")
        self.clip_bgr = None
        self.sel_start = None
        self.sel_end = None
        self.display_scale = 1.0
        self.display_offset = (0, 0)

        self.show_welcome_screen()

    def _bind_shortcuts(self):
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Control-y>", lambda e: self.redo())
        self.bind("<Control-s>", lambda e: self.save_image())
        self.bind("<Control-o>", lambda e: self.open_image())

    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left_panel = ttk.Frame(self, padding=15)
        left_panel.grid(row=0, column=0, sticky="nsew")
        left_panel.columnconfigure(0, weight=1)

        right_panel = ttk.Frame(self, padding=0)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.rowconfigure(0, weight=1)
        right_panel.columnconfigure(0, weight=1)

        # File Operations
        file_box = ttk.LabelFrame(left_panel, text="File Operations", padding=10)
        file_box.grid(row=0, column=0, sticky="ew", pady=(0, 15))
        file_box.columnconfigure((0,1), weight=1)

        ttk.Button(file_box, text="📂 Open", command=self.open_image).grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(file_box, text="💾 Save", command=self.save_image).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        ttk.Button(file_box, text="⟲ Reset All", command=self.reset_image).grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=(6,2))

        # History & Analysis
        hist_box = ttk.LabelFrame(left_panel, text="History & Analysis", padding=10)
        hist_box.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        hist_box.columnconfigure((0,1), weight=1)

        ttk.Button(hist_box, text="↩ Undo", command=self.undo).grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(hist_box, text="↪ Redo", command=self.redo).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        
        ttk.Button(hist_box, text="📊 Histogram", command=self.show_histogram).grid(row=1, column=0, sticky="ew", padx=2, pady=2)
        
        self.btn_compare = ttk.Button(hist_box, text="👁 Hold Compare")
        self.btn_compare.grid(row=1, column=1, sticky="ew", padx=2, pady=2)
        self.btn_compare.bind("<ButtonPress-1>", self.start_compare)
        self.btn_compare.bind("<ButtonRelease-1>", self.stop_compare)

        # Toolbox
        tool_box = ttk.LabelFrame(left_panel, text="Toolbox", padding=10)
        tool_box.grid(row=2, column=0, sticky="ew", pady=(0, 15))
        tool_box.columnconfigure((0,1), weight=1)

        self.lbl_current_tool = ttk.Label(tool_box, text="ACTIVE: None", foreground=self.colors["accent"], font=("Segoe UI", 8, "bold"))
        self.lbl_current_tool.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        categories = {
            "Region": ["Blur (Region)", "Copy (Region)", "Cut (Region)", "Crop (Region)", "Paste (Click)"],
            "Adjust": ["Brightness/Contrast", "Sharpen", "Grayscale", "Rotate/Flip"],
            "Filters": ["Denoise (Advanced)","Edge Detect", "Histogram Equalization", "CLAHE", "Median Filter", "Bilateral Filter"],
            "Art": ["Pencil Sketch", "Cartoon Effect","Oil Painting"]
        }

        def create_menu_btn(parent, label, options, r, c):
            btn = ttk.Menubutton(parent, text=f"{label} ▾")
            btn.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
            menu = tk.Menu(btn, tearoff=0, bg=self.colors["bg_panel"], fg="white", activebackground=self.colors["accent"])
            btn.config(menu=menu)
            for opt in options:
                menu.add_command(label=opt, command=lambda x=opt: self.select_tool(x))
            return btn

        create_menu_btn(tool_box, "Region", categories["Region"], 1, 0)
        create_menu_btn(tool_box, "Adjust", categories["Adjust"], 1, 1)
        create_menu_btn(tool_box, "Filters", categories["Filters"], 2, 0)
        create_menu_btn(tool_box, "Artistic", categories["Art"], 2, 1)

        # Parameters
        self.param_box = ttk.LabelFrame(left_panel, text="Parameters", padding=10)
        self.param_box.grid(row=3, column=0, sticky="ew", pady=(0, 15))
        self.param_box.columnconfigure(0, weight=1)
        self.param_widgets = []
        
        self._show_params_for_tool("None")

        # Canvas Area
        canvas_container = tk.Frame(right_panel, bg=self.colors["bg_canvas"])
        canvas_container.grid(row=0, column=0, sticky="nsew")
        canvas_container.rowconfigure(0, weight=1)
        canvas_container.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_container, bg=self.colors["bg_canvas"], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        self.status = ttk.Label(right_panel, text=" Ready", background=self.colors["accent"], foreground="white", padding=5)
        self.status.grid(row=1, column=0, sticky="ew")

        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Configure>", lambda e: self.refresh_canvas())


    def select_tool(self, tool_name):
        self.tool.set(tool_name)
        self.on_tool_change()

    def set_status(self, text: str):
        self.status.config(text=f" {text}")

    def ensure_image_loaded(self) -> bool:
        if self.img_bgr is None:
            messagebox.showwarning("No image", "Please open an image first.")
            return False
        return True

    def push_history(self):
        if self.img_bgr is None:
            return
        self.undo_stack.append(self.img_bgr.copy())
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def commit_update(self):
        if self.img_bgr is None: return
        self.push_history()
        self.base_img_bgr = self.img_bgr.copy()
        self.set_status("Effect applied and saved.")

    def compute_display_transform(self):
        if self.img_bgr is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1: return
        h, w = self.img_bgr.shape[:2]
        scale = min(cw / w, ch / h)
        scale = min(scale, 2.0)
        self.display_scale = scale
        disp_w, disp_h = int(w * scale), int(h * scale)
        self.display_offset = ((cw - disp_w) // 2, (ch - disp_h) // 2)

    def img_to_canvas(self, x_img, y_img):
        s = self.display_scale
        x_off, y_off = self.display_offset
        return int(x_img * s + x_off), int(y_img * s + y_off)

    def canvas_to_img(self, x_can, y_can):
        if self.img_bgr is None: return None
        s = self.display_scale
        x_off, y_off = self.display_offset
        x = (x_can - x_off) / s
        y = (y_can - y_off) / s
        h, w = self.img_bgr.shape[:2]
        return int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))

    def refresh_canvas(self):
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        
        # Watermark/Placeholder
        if self.img_bgr is None:
            if cw > 1 and ch > 1:
                cx, cy = cw // 2, ch // 2
                
                self.canvas.create_text(cx, cy - 30, text="📸", 
                                      font=("Segoe UI Emoji", 60), fill="#007acc")
                
                self.canvas.create_text(cx, cy + 50, text="FIP Pro", 
                                      font=("Segoe UI", 24, "bold"), fill="#333333")
                
                self.canvas.create_text(cx, cy + 90, text="Open a file to begin editing", 
                                      font=("Segoe UI", 12), fill="#333333")
            return

        self.compute_display_transform()

        h, w = self.img_bgr.shape[:2]
        disp_w = int(w * self.display_scale)
        disp_h = int(h * self.display_scale)
        
        disp = cv2.resize(self.img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self.photo = ImageTk.PhotoImage(pil)

        x_off, y_off = self.display_offset
        self.canvas.create_image(x_off, y_off, image=self.photo, anchor="nw")

        if self.sel_start and self.sel_end:
            x1, y1 = self.img_to_canvas(*self.sel_start)
            x2, y2 = self.img_to_canvas(*self.sel_end)
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=self.colors["accent"], width=2)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All", "*.*")])
        if not path: return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None: return
        self.img_path = path
        self.img_bgr = img
        self.base_img_bgr = img.copy()
        self.original_img_bgr = img.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.sel_start = None
        self.sel_end = None
        self.refresh_canvas()
        self.set_status(f"Opened: {path}")

    def save_image(self):
        if not self.ensure_image_loaded(): return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPG", "*.jpg")])
        if not path: return
        ext = path.lower().split(".")[-1]
        ok, buf = cv2.imencode(f".{ext}", self.img_bgr)
        if ok: buf.tofile(path)
        self.set_status(f"Saved: {path}")
        
    def reset_image(self):
        if self.original_img_bgr is None: return
        self.img_bgr = self.original_img_bgr.copy()
        self.base_img_bgr = self.original_img_bgr.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.refresh_canvas()
        self.set_status("Reset to original.")

    def undo(self):
        if self.img_bgr is None or not self.undo_stack: return
        self.redo_stack.append(self.img_bgr.copy())
        self.img_bgr = self.undo_stack.pop()
        self.base_img_bgr = self.img_bgr.copy()
        self.refresh_canvas()
        self.set_status("Undid last action.")

    def redo(self):
        if self.img_bgr is None or not self.redo_stack: return
        self.undo_stack.append(self.img_bgr.copy())
        self.img_bgr = self.redo_stack.pop()
        self.base_img_bgr = self.img_bgr.copy()
        self.refresh_canvas()
        self.set_status("Redid last action.")

    def start_compare(self, event):
        if self.original_img_bgr is None: return
        self.temp_compare = self.img_bgr
        self.img_bgr = self.original_img_bgr
        self.refresh_canvas()
        self.set_status("Showing Original...")

    def stop_compare(self, event):
        if not hasattr(self, 'temp_compare'): return
        self.img_bgr = self.temp_compare
        self.refresh_canvas()
        self.set_status("Restored Edits.")

    def show_histogram(self):
        if not self.ensure_image_loaded(): return
        hist_img = ops.get_histogram_image(self.img_bgr)
        h, w = hist_img.shape[:2]
        rgb = cv2.cvtColor(hist_img, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        
        popup = tk.Toplevel(self)
        popup.title("RGB Histogram")
        popup.configure(bg="#222")
        popup.resizable(False, False)
        lbl = ttk.Label(popup, image=photo, background="#222")
        lbl.image = photo
        lbl.pack()

    def clear_param_box(self):
        for w in self.param_widgets: w.destroy()
        self.param_widgets.clear()

    def on_tool_change(self, *_):
        tool = self.tool.get()
        self._show_params_for_tool(tool)
        self.sel_start = None
        self.sel_end = None
        self.refresh_canvas()
        self.lbl_current_tool.config(text=f"ACTIVE: {tool}")
        self.set_status(f"Tool selected: {tool}")
        if self.img_bgr is not None:
            self.base_img_bgr = self.img_bgr.copy()

    def _show_params_for_tool(self, tool_name: str):
        self.clear_param_box()
        def add(w):
            self.param_widgets.append(w)
            return w

        if tool_name == "None":
            add(ttk.Label(self.param_box, text="Select a tool from the Toolbox.")).grid(row=0, column=0, sticky="w")
            return

        if tool_name == "Sharpen":
            self.sharp_strength = tk.DoubleVar(value=1.0)
            add(ttk.Label(self.param_box, text="Strength:")).grid(row=0, column=0, sticky="w")
            
            add(ttk.Scale(self.param_box, from_=0.0, to=5.0, variable=self.sharp_strength, 
                          command=self.preview_sharpen)).grid(row=1, column=0, sticky="ew")
            
            add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_update)).grid(row=2, column=0, sticky="ew", pady=(10, 2))
            add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=3, column=0, sticky="ew")
            add(ttk.Button(self.param_box, text="💾 Save to Computer", command=self.save_image)).grid(row=start_row+2, column=0, sticky="ew", pady=(10, 2))
        elif tool_name == "Edge Detect":
            self.canny1 = tk.IntVar(value=100)
            self.canny2 = tk.IntVar(value=200)
            add(ttk.Label(self.param_box, text="Threshold 1:")).grid(row=0, column=0, sticky="w")
            add(ttk.Scale(self.param_box, from_=0, to=500, variable=self.canny1, 
                          command=self.preview_edge_detect)).grid(row=1, column=0, sticky="ew")
            
            add(ttk.Label(self.param_box, text="Threshold 2:")).grid(row=2, column=0, sticky="w")
            add(ttk.Scale(self.param_box, from_=0, to=500, variable=self.canny2, 
                          command=self.preview_edge_detect)).grid(row=3, column=0, sticky="ew")

            add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_update)).grid(row=4, column=0, sticky="ew", pady=(10, 2))
            add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=5, column=0, sticky="ew")

        elif tool_name == "Denoise (Advanced)":
            self.denoise_k = tk.IntVar(value=3)
            self.denoise_h = tk.DoubleVar(value=10.0)
            self.denoise_hColor = tk.DoubleVar(value=10.0)

            add(ttk.Label(self.param_box, text="Median Kernel (Dot Removal):")).grid(row=0, column=0, sticky="w")
            s1 = ttk.Scale(self.param_box, from_=1, to=15, variable=self.denoise_k, command=self.preview_denoise)
            s1.grid(row=1, column=0, sticky="ew")
            add(s1)

            add(ttk.Label(self.param_box, text="Luma Strength (Grain):")).grid(row=2, column=0, sticky="w", pady=(10,0))
            s2 = ttk.Scale(self.param_box, from_=1.0, to=50.0, variable=self.denoise_h, command=self.preview_denoise)
            s2.grid(row=3, column=0, sticky="ew")
            add(s2)

            add(ttk.Label(self.param_box, text="Color Strength:")).grid(row=4, column=0, sticky="w", pady=(10,0))
            s3 = ttk.Scale(self.param_box, from_=1.0, to=50.0, variable=self.denoise_hColor, command=self.preview_denoise)
            s3.grid(row=5, column=0, sticky="ew")
            add(s3)

            add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_update)).grid(row=6, column=0, sticky="ew", pady=(15, 2))
            add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=7, column=0, sticky="ew")
            
            self.preview_denoise()

        elif tool_name == "Brightness/Contrast":
            self.alpha = tk.DoubleVar(value=1.0)
            self.beta = tk.IntVar(value=0)
            add(ttk.Label(self.param_box, text="Contrast:")).grid(row=0, column=0, sticky="w")
            add(ttk.Scale(self.param_box, from_=0.5, to=3.0, variable=self.alpha, command=self.preview_bc)).grid(row=1, column=0, sticky="ew")
            add(ttk.Label(self.param_box, text="Brightness:")).grid(row=2, column=0, sticky="w")
            add(ttk.Scale(self.param_box, from_=-100, to=100, variable=self.beta, command=self.preview_bc)).grid(row=3, column=0, sticky="ew")
            add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_preview)).grid(row=4, column=0, sticky="ew", pady=(10, 2))
            add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=5, column=0, sticky="ew")

        elif tool_name in ["Grayscale", "Histogram Equalization", "CLAHE", "Median Filter", "Bilateral Filter", "Pencil Sketch", "Cartoon Effect"]:
             add(ttk.Label(self.param_box, text=f"{tool_name}")).grid(row=0, column=0, sticky="w")
             
             add(ttk.Button(self.param_box, text="👁 Preview Effect", 
                            command=lambda: self.preview_filter(tool_name))).grid(row=1, column=0, sticky="ew", pady=(5, 5))
             
             add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_update)).grid(row=2, column=0, sticky="ew", pady=(5, 2))
             add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=3, column=0, sticky="ew")

        elif tool_name == "Oil Painting":
            self.oil_radius = tk.IntVar(value=4)
            add(ttk.Label(self.param_box, text="Brush Size:")).grid(row=0, column=0, sticky="w")
            
            # Slider connects to preview_filter logic
            add(ttk.Scale(self.param_box, from_=1, to=10, variable=self.oil_radius, 
                          command=lambda e: self.preview_filter("Oil Painting"))).grid(row=1, column=0, sticky="ew")
            
            add(ttk.Button(self.param_box, text="✔ Apply", command=self.commit_update)).grid(row=2, column=0, sticky="ew", pady=(10, 2))
            add(ttk.Button(self.param_box, text="✖ Reset", command=self.reset_preview)).grid(row=3, column=0, sticky="ew")

        elif tool_name in ("Blur (Region)", "Copy (Region)", "Cut (Region)", "Crop (Region)"):
            add(ttk.Label(self.param_box, text="1. Select Region on Image")).grid(row=0, column=0, sticky="w")
            
            if tool_name == "Blur (Region)":
                self.blur_ksize = tk.IntVar(value=21)
                add(ttk.Label(self.param_box, text="Blur Strength:")).grid(row=1, column=0, sticky="w", pady=(5,0))
                add(ttk.Scale(self.param_box, from_=3, to=101, variable=self.blur_ksize)).grid(row=2, column=0, sticky="ew")
                add(ttk.Button(self.param_box, text="Apply Blur", command=self.apply_blur_region)).grid(row=3, column=0, sticky="ew", pady=10)
            else:
                cmd = self.copy_region if "Copy" in tool_name else (self.cut_region if "Cut" in tool_name else self.crop_to_selection)
                add(ttk.Button(self.param_box, text=f"Apply {tool_name.split()[0]}", command=cmd)).grid(row=1, column=0, sticky="ew", pady=10)

        elif tool_name == "Rotate/Flip":
             add(ttk.Button(self.param_box, text="↻ Rotate 90°", command=lambda: self.apply_transform("rotate", True))).grid(row=0, column=0, sticky="ew", pady=2)
             add(ttk.Button(self.param_box, text="↔ Flip Horizontal", command=lambda: self.apply_transform("flip", 1))).grid(row=1, column=0, sticky="ew", pady=2)
             add(ttk.Button(self.param_box, text="↕ Flip Vertical", command=lambda: self.apply_transform("flip", 0))).grid(row=2, column=0, sticky="ew", pady=2)

        elif tool_name == "Paste (Click)":
            add(ttk.Label(self.param_box, text="Click on canvas to paste.")).grid(row=0, column=0, sticky="w")

    def on_mouse_down(self, event):
        if self.img_bgr is None: return
        if "Paste" in self.tool.get():
            self.paste_at(event.x, event.y)
        elif "Region" in self.tool.get():
            p = self.canvas_to_img(event.x, event.y)
            self.sel_start = p
            self.sel_end = p
            self.refresh_canvas()

    def on_mouse_drag(self, event):
        if self.sel_start and "Region" in self.tool.get():
            self.sel_end = self.canvas_to_img(event.x, event.y)
            self.refresh_canvas()

    def on_mouse_up(self, event):
        if self.sel_start and "Region" in self.tool.get():
            self.sel_end = self.canvas_to_img(event.x, event.y)
            self.refresh_canvas()

    def current_roi(self):
        if not self.sel_start or not self.sel_end: return None
        return (*self.sel_start, *self.sel_end)

    def apply_blur_region(self):
        roi = self.current_roi()
        if not roi: return
        out = ops.blur_region(self.img_bgr, roi, ksize=self.blur_ksize.get())
        if out is not None:
            self.push_history()
            self.img_bgr, self.base_img_bgr = out, out.copy()
            self.refresh_canvas()

    def copy_region(self):
        clip = ops.copy_region(self.img_bgr, self.current_roi())
        if clip is not None: 
            self.clip_bgr = clip
            self.set_status("Region copied to clipboard.")

    def cut_region(self):
        out, clip = ops.cut_region(self.img_bgr, self.current_roi())
        if out is not None:
            self.push_history()
            self.img_bgr, self.base_img_bgr = out, out.copy()
            self.clip_bgr = clip
            self.refresh_canvas()
            self.set_status("Region cut.")

    def crop_to_selection(self):
        clip = ops.copy_region(self.img_bgr, self.current_roi())
        if clip is not None:
            self.push_history()
            self.img_bgr, self.base_img_bgr = clip, clip.copy()
            self.sel_start, self.sel_end = None, None
            self.refresh_canvas()
            self.set_status("Image cropped.")

    def paste_at(self, cx, cy):
        if self.clip_bgr is None: return
        p = self.canvas_to_img(cx, cy)
        out = ops.paste_clipboard(self.img_bgr, self.clip_bgr, p)
        if out is not None:
            self.push_history()
            self.img_bgr, self.base_img_bgr = out, out.copy()
            self.refresh_canvas()

    def preview_bc(self, *_):
        if self.img_bgr is None: return
        self.img_bgr = ops.brightness_contrast(self.base_img_bgr, self.alpha.get(), self.beta.get())
        self.refresh_canvas()

    def commit_preview(self):
        self.push_history()
        self.base_img_bgr = self.img_bgr.copy()
        self.set_status("Adjustments applied.")

    def reset_preview(self):
        self.img_bgr = self.base_img_bgr.copy()
        self.refresh_canvas()

    def preview_sharpen(self, *args):
        if self.base_img_bgr is None: return
        self.img_bgr = ops.sharpen(self.base_img_bgr, self.sharp_strength.get())
        self.refresh_canvas()

    def preview_edge_detect(self, *args):
        if self.base_img_bgr is None: return
        self.img_bgr = ops.edge_detect_bgr(self.base_img_bgr, self.canny1.get(), self.canny2.get())
        self.refresh_canvas()

    def preview_denoise(self, *args):
        if self.base_img_bgr is None: return
        
        k = self.denoise_k.get()
        h_val = self.denoise_h.get()
        h_color = self.denoise_hColor.get()
        
        out = ops.denoise_image(self.base_img_bgr, median_ksize=k, h=h_val, hColor=h_color)
        
        if out is not None:
            self.img_bgr = out
            self.refresh_canvas()

    def preview_filter(self, name):
        if self.base_img_bgr is None: return
        
        if name == "Histogram Equalization": out = ops.histogram_equalization_bgr(self.base_img_bgr)
        elif name == "CLAHE": out = ops.clahe_bgr(self.base_img_bgr)
        elif name == "Median Filter": out = ops.median_filter(self.base_img_bgr)
        elif name == "Bilateral Filter": out = ops.bilateral_filter(self.base_img_bgr)
        elif name == "Pencil Sketch": out = ops.pencil_sketch(self.base_img_bgr, ksize=21, color=False)
        elif name == "Cartoon Effect": out = ops.cartoonize(self.base_img_bgr, edges_val=9, smooth_val=5)
        elif name == "Grayscale": out = ops.to_grayscale_bgr(self.base_img_bgr)
        elif name == "Oil Painting":
            # Get radius from slider, default to 4 if not found
            r = self.oil_radius.get() if hasattr(self, 'oil_radius') else 4
            out = ops.oil_painting_effect(self.base_img_bgr, radius=r)

        if out is not None:
            self.img_bgr = out
            self.refresh_canvas()
            self.set_status(f"Previewing {name}...")
        else: return

        self.img_bgr = out
        self.refresh_canvas()
        self.set_status(f"Previewing {name}...")

    def apply_transform(self, mode, val):
        self.push_history()
        if mode == "rotate": self.img_bgr = ops.rotate_image(self.img_bgr, val)
        else: self.img_bgr = ops.flip_image(self.img_bgr, val)
        self.base_img_bgr = self.img_bgr.copy()
        self.refresh_canvas()

    def apply_grayscale(self):
        self.push_history()
        self.img_bgr = ops.to_grayscale_bgr(self.img_bgr)
        self.base_img_bgr = self.img_bgr.copy()
        self.refresh_canvas()

    def show_welcome_screen(self):
        for widget in self.winfo_children():
            widget.destroy()

        self.configure(bg=self.colors["bg_dark"])

        welcome_frame = tk.Frame(self, bg=self.colors["bg_dark"])
        welcome_frame.place(relx=0.5, rely=0.5, anchor="center")

        lbl_logo = tk.Label(welcome_frame, text="📸✨", font=("Segoe UI Emoji", 100), 
                            bg=self.colors["bg_dark"], fg=self.colors["accent"])
        lbl_logo.pack(pady=(0, 20))

        lbl_title = tk.Label(welcome_frame, text="FIP Pro", 
                             font=("Segoe UI", 32, "bold"), 
                             bg=self.colors["bg_dark"], fg="white")
        lbl_title.pack(pady=(0, 10))

        lbl_sub = tk.Label(welcome_frame, text="Professional Image Restoration & Processing App", 
                           font=("Segoe UI", 14), 
                           bg=self.colors["bg_dark"], fg=self.colors["text_dim"])
        lbl_sub.pack(pady=(0, 40))

        self.style.configure("Big.TButton", font=("Segoe UI", 14, "bold"), padding=15)
        
        btn_start = ttk.Button(welcome_frame, text="Let's Get Started ➜", 
                               style="Big.TButton",
                               command=self.start_application)
        btn_start.pack()

    def start_application(self):
        for widget in self.winfo_children():
            widget.destroy()
            
        self._build_ui()
        self._bind_shortcuts()

if __name__ == "__main__":
    app = ImageEditorApp()
    app.mainloop()