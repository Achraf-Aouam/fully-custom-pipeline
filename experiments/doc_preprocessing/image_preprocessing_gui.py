"""
Image Preprocessing Test Bench - GUI Application
Interactive tool to test various image preprocessing techniques for scanned documents
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
from skimage.filters import threshold_sauvola


class ImagePreprocessingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🔬 Image Preprocessing Test Bench")
        self.root.geometry("1600x900")

        # Variables
        self.original_image = None
        self.processed_image = None
        self.display_scale = 1.0
        self.current_photo_image = None  # Store PhotoImage reference

        # Zoom and Pan variables
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.pan_start_x = 0
        self.pan_start_y = 0
        self.is_panning = False

        # Store all parameter variables
        self.params = {}

        # Debouncing variables
        self.debounce_timer = None
        self.debounce_delay = 500  # milliseconds
        self.processing_lock = threading.Lock()
        self.is_processing = False

        # Setup UI
        self.setup_ui()

    def setup_ui(self):
        """Create the main UI layout"""
        # Main container with PanedWindow for resizable panels
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left panel - Parameters (scrollable)
        left_frame = ttk.Frame(main_paned)
        main_paned.add(left_frame, weight=1)

        # Add canvas and scrollbar for parameters
        canvas = tk.Canvas(left_frame, bg="white")
        scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window(
            (0, 0), window=scrollable_frame, anchor="nw", width=canvas.winfo_reqwidth()
        )
        canvas.configure(yscrollcommand=scrollbar.set)

        # Bind canvas resize to update inner frame width
        def on_canvas_configure(event):
            canvas.itemconfig(canvas.find_withtag("all")[0], width=event.width - 4)

        canvas.bind("<Configure>", on_canvas_configure)

        # Header
        header_frame = ttk.Frame(scrollable_frame)
        header_frame.pack(fill=tk.X, padx=10, pady=10)

        title_label = ttk.Label(
            header_frame,
            text="🔬 Image Preprocessing Test Bench",
            font=("Arial", 16, "bold"),
        )
        title_label.pack()

        subtitle_label = ttk.Label(
            header_frame,
            text="Auto-processing with real-time preview • Adjust parameters to see instant results",
            font=("Arial", 9, "italic"),
        )
        subtitle_label.pack()

        # Control buttons
        button_frame = ttk.Frame(scrollable_frame)
        button_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Button(button_frame, text="📁 Load Image", command=self.load_image).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(button_frame, text="💾 Save Result", command=self.save_image).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(button_frame, text="🔄 Reset All", command=self.reset_all).pack(
            side=tk.LEFT, padx=2
        )

        # Info label
        info_label = ttk.Label(
            scrollable_frame,
            text="ℹ️ Auto-processing enabled: Changes update preview automatically",
            font=("Arial", 9, "italic"),
            foreground="blue",
        )
        info_label.pack(fill=tk.X, padx=10, pady=5)

        # Separator
        ttk.Separator(scrollable_frame, orient="horizontal").pack(
            fill=tk.X, padx=10, pady=5
        )

        # Create parameter sections
        self.create_parameters(scrollable_frame)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Right panel - Image preview
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=3)

        # Image display area
        preview_label = ttk.Label(
            right_frame, text="Preview Area", font=("Arial", 12, "bold")
        )
        preview_label.pack(pady=5)

        # Canvas for images
        self.image_canvas = tk.Canvas(right_frame, bg="#2b2b2b", highlightthickness=0)
        self.image_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Bind mouse events for zoom and pan
        self.image_canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        self.image_canvas.bind("<Button-1>", self.on_canvas_click)
        self.image_canvas.bind("<ButtonPress-1>", self.on_pan_start)
        self.image_canvas.bind("<B1-Motion>", self.on_pan_move)
        self.image_canvas.bind("<ButtonRelease-1>", self.on_pan_end)
        self.image_canvas.bind("<Double-Button-1>", self.on_double_click)

        # Zoom controls
        zoom_controls = ttk.Frame(right_frame)
        zoom_controls.pack(side=tk.BOTTOM, pady=5)

        ttk.Button(
            zoom_controls, text="🔍 Zoom In", command=self.zoom_in, width=12
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            zoom_controls, text="🔍 Zoom Out", command=self.zoom_out, width=12
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            zoom_controls, text="🔄 Reset View", command=self.reset_view, width=12
        ).pack(side=tk.LEFT, padx=2)

        self.zoom_label = ttk.Label(zoom_controls, text=f"Zoom: {self.zoom_level:.1f}x")
        self.zoom_label.pack(side=tk.LEFT, padx=10)

        # Status bar
        self.status_var = tk.StringVar(value="Ready. Load an image to begin.")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Add resize instructions
        resize_tip = ttk.Label(
            self.root,
            text="💡 Tip: Drag the separator to resize panels",
            font=("Arial", 8, "italic"),
            foreground="gray",
        )
        resize_tip.pack(side=tk.BOTTOM, fill=tk.X, padx=5)

    def create_parameters(self, parent):
        """Create all parameter controls organized by category"""

        # Color Correction
        self.create_section(
            parent,
            "🎨 Color Correction",
            [
                (
                    "check",
                    "use_grayscale",
                    "Grayscale",
                    True,
                    "Convert to grayscale (removes color)",
                ),
                (
                    "check",
                    "use_lab_color",
                    "LAB Color (Yellow removal)",
                    False,
                    "Use LAB color space to remove yellow background",
                ),
                (
                    "check",
                    "use_hsv_filtering",
                    "HSV Yellow Filter",
                    False,
                    "Filter out yellow colors using HSV",
                ),
            ],
        )

        # Denoising
        self.create_section(
            parent,
            "🔇 Denoising",
            [
                (
                    "check",
                    "use_bilateral",
                    "Bilateral Filter",
                    False,
                    "Smooths noise while preserving edges",
                ),
                (
                    "scale",
                    "bilateral_d",
                    "Bilateral D",
                    9,
                    3,
                    15,
                    "Higher: Larger neighborhood, more blurring",
                ),
                (
                    "scale",
                    "bilateral_sigma_color",
                    "Bilateral σC",
                    75,
                    10,
                    150,
                    "Higher: More colors considered similar",
                ),
                (
                    "scale",
                    "bilateral_sigma_space",
                    "Bilateral σS",
                    75,
                    10,
                    150,
                    "Higher: Larger spatial influence",
                ),
                (
                    "check",
                    "use_nlm_denoise",
                    "NLM Denoise",
                    False,
                    "Advanced denoising (slow but effective)",
                ),
                ("scale", "nlm_h", "NLM h", 10, 3, 30, "Higher: Stronger denoising"),
                (
                    "check",
                    "use_gaussian_blur",
                    "Gaussian Blur",
                    False,
                    "Smooths image with Gaussian blur",
                ),
                (
                    "scale",
                    "gaussian_kernel",
                    "Gaussian Kernel",
                    5,
                    3,
                    15,
                    "Higher: Stronger blur",
                ),
                (
                    "check",
                    "use_median_blur",
                    "Median Blur",
                    False,
                    "Removes salt-and-pepper noise",
                ),
                (
                    "scale",
                    "median_kernel",
                    "Median Kernel",
                    5,
                    3,
                    15,
                    "Higher: Stronger noise removal",
                ),
            ],
        )

        # Contrast Enhancement
        self.create_section(
            parent,
            "📊 Contrast Enhancement",
            [
                ("check", "use_clahe", "CLAHE", False, "Adaptive contrast enhancement"),
                (
                    "scale",
                    "clahe_clip",
                    "CLAHE Clip",
                    2.0,
                    1.0,
                    10.0,
                    "Higher: Stronger contrast",
                    0.5,
                ),
                (
                    "scale",
                    "clahe_grid",
                    "CLAHE Grid",
                    8,
                    4,
                    16,
                    "Lower: More local adaptation",
                ),
                (
                    "check",
                    "use_gamma",
                    "Gamma Correction",
                    False,
                    "Adjusts brightness non-linearly",
                ),
                (
                    "scale",
                    "gamma_value",
                    "Gamma",
                    1.0,
                    0.5,
                    3.0,
                    "<1: Brighter, >1: Darker",
                    0.1,
                ),
                (
                    "check",
                    "use_histogram_eq",
                    "Histogram Equalization",
                    False,
                    "Spreads intensity values",
                ),
                (
                    "check",
                    "use_contrast_stretch",
                    "Contrast Stretch",
                    False,
                    "Stretches contrast between percentiles",
                ),
                (
                    "scale",
                    "contrast_stretch_lower",
                    "Lower %",
                    2,
                    0,
                    10,
                    "Lower: Clips more dark values",
                ),
                (
                    "scale",
                    "contrast_stretch_upper",
                    "Upper %",
                    98,
                    90,
                    100,
                    "Higher: Clips fewer bright values",
                ),
                (
                    "check",
                    "use_brightness_adjust",
                    "Brightness Adjust",
                    False,
                    "Adjusts overall brightness",
                ),
                (
                    "scale",
                    "brightness_value",
                    "Brightness",
                    0,
                    -100,
                    100,
                    "Negative: Darker, Positive: Brighter",
                ),
            ],
        )

        # Morphological Operations
        self.create_section(
            parent,
            "🔲 Morphological Operations",
            [
                (
                    "check",
                    "use_morph_close",
                    "Morph Close (Fill)",
                    False,
                    "Fills small holes in text (GOOD for patchy text)",
                ),
                (
                    "scale",
                    "morph_close_kernel",
                    "Close Kernel",
                    3,
                    2,
                    10,
                    "Higher: Fills larger gaps",
                ),
                (
                    "check",
                    "use_morph_open",
                    "Morph Open (Clean)",
                    False,
                    "Removes small noise/specks",
                ),
                (
                    "scale",
                    "morph_open_kernel",
                    "Open Kernel",
                    3,
                    2,
                    10,
                    "Higher: Removes larger noise",
                ),
                (
                    "check",
                    "use_morph_gradient",
                    "Morph Gradient",
                    False,
                    "Extracts object edges",
                ),
                (
                    "scale",
                    "morph_gradient_kernel",
                    "Gradient Kernel",
                    3,
                    2,
                    10,
                    "Higher: Thicker edges",
                ),
                (
                    "check",
                    "use_dilate",
                    "Dilate (Thicken)",
                    False,
                    "Thickens text - good for broken letters",
                ),
                (
                    "scale",
                    "dilate_kernel",
                    "Dilate Kernel",
                    2,
                    2,
                    8,
                    "Higher: More thickening",
                ),
                (
                    "scale",
                    "dilate_iterations",
                    "Dilate Iterations",
                    1,
                    1,
                    5,
                    "Higher: Multiple dilations",
                ),
                ("check", "use_erode", "Erode (Thin)", False, "Thins text"),
                (
                    "scale",
                    "erode_kernel",
                    "Erode Kernel",
                    2,
                    2,
                    8,
                    "Higher: More thinning",
                ),
                (
                    "scale",
                    "erode_iterations",
                    "Erode Iterations",
                    1,
                    1,
                    5,
                    "Higher: Multiple erosions",
                ),
                (
                    "check",
                    "use_tophat",
                    "Top-hat Transform",
                    False,
                    "Enhances bright features on dark background",
                ),
                (
                    "scale",
                    "tophat_kernel",
                    "Top-hat Kernel",
                    9,
                    3,
                    21,
                    "Higher: Detects larger features",
                ),
                (
                    "check",
                    "use_blackhat",
                    "Black-hat Transform",
                    False,
                    "Enhances dark features on bright background",
                ),
                (
                    "scale",
                    "blackhat_kernel",
                    "Black-hat Kernel",
                    9,
                    3,
                    21,
                    "Higher: Detects larger features",
                ),
                (
                    "check",
                    "use_morphological_noise",
                    "Morphological Denoise",
                    False,
                    "Combined open+close to remove noise",
                ),
                (
                    "scale",
                    "morph_noise_kernel",
                    "Noise Kernel",
                    2,
                    2,
                    8,
                    "Higher: Removes larger noise",
                ),
            ],
        )

        # Special Effects
        self.create_section(
            parent,
            "🌟 Special Effects",
            [
                (
                    "check",
                    "use_shadow_removal",
                    "Shadow Removal",
                    False,
                    "Attempts to remove shadows and uneven background",
                ),
            ],
        )

        # Thresholding
        self.create_section(
            parent,
            "⚫⚪ Thresholding",
            [
                (
                    "check",
                    "use_threshold",
                    "Binary Threshold",
                    False,
                    "Simple black/white threshold",
                ),
                (
                    "scale",
                    "threshold_value",
                    "Threshold",
                    127,
                    0,
                    255,
                    "Higher: More pixels become black",
                ),
                (
                    "scale",
                    "threshold_max",
                    "Max Value",
                    255,
                    128,
                    255,
                    "Maximum value for white pixels",
                ),
                (
                    "check",
                    "use_adaptive_threshold",
                    "Adaptive Threshold",
                    False,
                    "Local threshold (GREAT for uneven lighting)",
                ),
                (
                    "scale",
                    "adaptive_block_size",
                    "Block Size",
                    11,
                    3,
                    51,
                    "Higher: Larger local regions",
                ),
                ("scale", "adaptive_c", "C", 2, -10, 10, "Positive: Higher threshold"),
                (
                    "check",
                    "use_otsu",
                    "Otsu's Threshold",
                    False,
                    "Automatic optimal threshold",
                ),
                (
                    "check",
                    "use_sauvola",
                    "Sauvola Threshold",
                    False,
                    "Local adaptive (BEST for degraded docs)",
                ),
                (
                    "scale",
                    "sauvola_window",
                    "Sauvola Window",
                    15,
                    3,
                    51,
                    "Higher: Larger local window",
                ),
                (
                    "scale",
                    "sauvola_k",
                    "Sauvola K",
                    0.2,
                    0.1,
                    0.5,
                    "Higher: More aggressive",
                    0.05,
                ),
            ],
        )

        # Sharpening & Edges
        self.create_section(
            parent,
            "✨ Sharpening & Edges",
            [
                (
                    "check",
                    "use_sharpen",
                    "Sharpen",
                    False,
                    "Enhances edges and details",
                ),
                (
                    "scale",
                    "sharpen_strength",
                    "Sharpen Strength",
                    1.0,
                    0.5,
                    3.0,
                    "Higher: Stronger sharpening",
                    0.1,
                ),
                (
                    "check",
                    "use_unsharp_mask",
                    "Unsharp Mask",
                    False,
                    "Advanced sharpening technique",
                ),
                (
                    "scale",
                    "unsharp_sigma",
                    "Unsharp σ",
                    1.0,
                    0.5,
                    5.0,
                    "Higher: Blurs more before subtracting",
                    0.5,
                ),
                (
                    "scale",
                    "unsharp_amount",
                    "Unsharp Amount",
                    1.0,
                    0.5,
                    3.0,
                    "Higher: Stronger effect",
                    0.1,
                ),
                (
                    "check",
                    "use_canny",
                    "Canny Edges",
                    False,
                    "Detects edges (outputs edge map)",
                ),
                (
                    "scale",
                    "canny_low",
                    "Canny Low",
                    50,
                    0,
                    200,
                    "Lower: Detects weaker edges",
                ),
                (
                    "scale",
                    "canny_high",
                    "Canny High",
                    150,
                    50,
                    300,
                    "Higher: Only strong edges",
                ),
            ],
        )

    def create_section(self, parent, title, controls):
        """Create a collapsible section with controls"""
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        frame.pack(fill=tk.X, padx=10, pady=5)

        for control in controls:
            if control[0] == "check":
                _, var_name, label, default, tooltip = control
                var = tk.BooleanVar(value=default)
                self.params[var_name] = var

                cb = ttk.Checkbutton(
                    frame, text=label, variable=var, command=self.on_param_change
                )
                cb.pack(anchor=tk.W, pady=2)
                self.create_tooltip(cb, tooltip)

            elif control[0] == "scale":
                resolution = control[7] if len(control) > 7 else 1
                _, var_name, label, default, from_, to, tooltip = control[:7]

                label_frame = ttk.Frame(frame)
                label_frame.pack(fill=tk.X, pady=2)

                ttk.Label(label_frame, text=label).pack(side=tk.LEFT)

                var = (
                    tk.DoubleVar(value=default)
                    if isinstance(default, float)
                    else tk.IntVar(value=default)
                )
                self.params[var_name] = var

                value_label = ttk.Label(label_frame, text=f"{default}", width=8)
                value_label.pack(side=tk.RIGHT)

                scale = ttk.Scale(
                    frame,
                    from_=from_,
                    to=to,
                    variable=var,
                    orient=tk.HORIZONTAL,
                    command=lambda v, vl=value_label, res=resolution: self.update_scale_label(
                        v, vl, res
                    ),
                )
                scale.pack(fill=tk.X, pady=2)
                self.create_tooltip(scale, tooltip)

                # Bind release event to process
                scale.bind("<ButtonRelease-1>", lambda e: self.on_param_change())

    def update_scale_label(self, value, label, resolution):
        """Update the label next to a scale"""
        if resolution < 1:
            label.config(text=f"{float(value):.2f}")
        else:
            label.config(text=f"{int(float(value))}")

    def create_tooltip(self, widget, text):
        """Create a tooltip for a widget"""

        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = ttk.Label(
                tooltip,
                text=text,
                background="#ffffe0",
                relief=tk.SOLID,
                borderwidth=1,
                padding=5,
            )
            label.pack()
            widget.tooltip = tooltip

        def on_leave(event):
            if hasattr(widget, "tooltip"):
                widget.tooltip.destroy()
                del widget.tooltip

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All files", "*.*"),
            ],
        )

        if file_path:
            try:
                self.original_image = cv2.imread(file_path)
                self.original_image = cv2.cvtColor(
                    self.original_image, cv2.COLOR_BGR2RGB
                )
                self.status_var.set(f"Loaded: {file_path}")
                self.process_image()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")

    def save_image(self):
        """Save the processed image"""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save!")
            return

        file_path = filedialog.asksaveasfilename(
            title="Save Image",
            defaultextension=".png",
            filetypes=[
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg"),
                ("All files", "*.*"),
            ],
        )

        if file_path:
            try:
                # Convert RGB to BGR for cv2
                if len(self.processed_image.shape) == 2:
                    cv2.imwrite(file_path, self.processed_image)
                else:
                    cv2.imwrite(
                        file_path, cv2.cvtColor(self.processed_image, cv2.COLOR_RGB2BGR)
                    )
                self.status_var.set(f"Saved: {file_path}")
                messagebox.showinfo("Success", f"Image saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")

    def reset_all(self):
        """Reset all parameters to defaults"""
        if messagebox.askyesno("Reset", "Reset all parameters to default values?"):
            # This is a simple approach - in practice, store defaults
            self.root.destroy()
            main()

    def on_param_change(self):
        """Called when a parameter changes - with debouncing"""
        # Cancel previous timer if exists
        if self.debounce_timer is not None:
            self.root.after_cancel(self.debounce_timer)

        # Set new timer
        self.debounce_timer = self.root.after(self.debounce_delay, self.process_image)

    def process_image(self):
        """Process the image with current parameters"""
        if self.original_image is None:
            return  # Silently skip if no image loaded

        # Check if already processing
        if self.is_processing:
            return

        self.status_var.set("⏳ Processing...")
        self.root.update()

        # Run processing in thread to keep UI responsive
        threading.Thread(target=self._process_image_thread, daemon=True).start()

    def _process_image_thread(self):
        """Process image in background thread"""
        try:
            # Set processing flag
            self.is_processing = True

            # Get all parameters
            params = {k: v.get() for k, v in self.params.items()}

            # Apply preprocessing
            self.processed_image = self.apply_preprocessing(
                self.original_image, **params
            )

            # Update display
            self.root.after(0, self.update_display)

            # Count active transforms
            active = sum(1 for k, v in params.items() if isinstance(v, bool) and v)
            self.root.after(
                0,
                lambda: self.status_var.set(
                    f"✅ Processing complete! Active transformations: {active}"
                ),
            )

        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"❌ Error: {str(e)}"))
            print(f"Processing error: {str(e)}")  # Log to console instead of popup

        finally:
            # Release processing flag
            self.is_processing = False

    def update_display(self):
        """Update the image display - shows only processed image with zoom and pan"""
        if self.processed_image is None:
            return

        # Get canvas size
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()

        if canvas_width <= 1:  # Not yet rendered
            self.root.after(100, self.update_display)
            return

        # Get processed image dimensions
        proc_h, proc_w = self.processed_image.shape[:2]

        # Calculate base scale to fit the canvas
        scale_w = (canvas_width - 40) / proc_w
        scale_h = (canvas_height - 40) / proc_h
        base_scale = min(scale_w, scale_h, 1.0)  # Don't upscale

        # Apply zoom level
        final_scale = base_scale * self.zoom_level

        new_proc_w = int(proc_w * final_scale)
        new_proc_h = int(proc_h * final_scale)

        # Resize processed image
        if len(self.processed_image.shape) == 2:
            proc_display = cv2.resize(
                self.processed_image,
                (new_proc_w, new_proc_h),
                interpolation=(
                    cv2.INTER_AREA if self.zoom_level <= 1 else cv2.INTER_LINEAR
                ),
            )
            proc_display = cv2.cvtColor(proc_display, cv2.COLOR_GRAY2RGB)
        else:
            proc_display = cv2.resize(
                self.processed_image,
                (new_proc_w, new_proc_h),
                interpolation=(
                    cv2.INTER_AREA if self.zoom_level <= 1 else cv2.INTER_LINEAR
                ),
            )

        # Add label
        label_scale = max(1.0, self.zoom_level * 0.8)
        cv2.putText(
            proc_display,
            "PROCESSED",
            (int(10 * label_scale), int(30 * label_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_scale,
            (0, 255, 0),
            max(2, int(2 * label_scale)),
        )

        # Convert to PhotoImage
        img_pil = Image.fromarray(proc_display)
        img_tk = ImageTk.PhotoImage(img_pil)

        # Calculate position with pan offset
        pos_x = canvas_width // 2 + self.pan_x
        pos_y = canvas_height // 2 + self.pan_y

        # Update canvas
        self.image_canvas.delete("all")
        self.image_canvas.create_image(pos_x, pos_y, image=img_tk, anchor=tk.CENTER)

        # Keep reference to prevent garbage collection
        self.current_photo_image = img_tk

        # Update zoom label
        self.zoom_label.config(text=f"Zoom: {self.zoom_level:.1f}x")

    def apply_preprocessing(self, image, **kwargs):
        """Apply image preprocessing based on parameters"""
        processed = image.copy()

        # Convert to grayscale if needed
        if kwargs.get("use_grayscale", True):
            if len(processed.shape) == 3:
                processed = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY)

        # LAB color space for yellow background removal
        if kwargs.get("use_lab_color", False) and len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            processed = l

        # HSV filtering for yellow removal
        if kwargs.get("use_hsv_filtering", False) and len(image.shape) == 3:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lower_yellow = np.array([20, 30, 30])
            upper_yellow = np.array([40, 255, 255])
            mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
            mask_inv = cv2.bitwise_not(mask)
            processed = cv2.bitwise_and(processed, processed, mask=mask_inv)

        # Shadow removal
        if kwargs.get("use_shadow_removal", False) and len(processed.shape) == 2:
            dilated = cv2.dilate(processed, np.ones((7, 7), np.uint8))
            bg = cv2.medianBlur(dilated, 21)
            processed = 255 - cv2.absdiff(processed, bg)

        # Brightness adjustment
        if kwargs.get("use_brightness_adjust", False):
            brightness = kwargs.get("brightness_value", 0)
            if brightness != 0:
                processed = cv2.convertScaleAbs(processed, alpha=1, beta=brightness)

        # Bilateral filter
        if kwargs.get("use_bilateral", False):
            d = int(kwargs.get("bilateral_d", 9))
            sc = int(kwargs.get("bilateral_sigma_color", 75))
            ss = int(kwargs.get("bilateral_sigma_space", 75))
            processed = cv2.bilateralFilter(processed, d, sc, ss)

        # Non-local means denoising
        if kwargs.get("use_nlm_denoise", False):
            h = int(kwargs.get("nlm_h", 10))
            if len(processed.shape) == 2:
                processed = cv2.fastNlMeansDenoising(processed, None, h, 7, 21)
            else:
                processed = cv2.fastNlMeansDenoisingColored(
                    processed, None, h, h, 7, 21
                )

        # Gaussian blur
        if kwargs.get("use_gaussian_blur", False):
            kernel = int(kwargs.get("gaussian_kernel", 5))
            kernel = kernel if kernel % 2 == 1 else kernel + 1
            processed = cv2.GaussianBlur(processed, (kernel, kernel), 0)

        # Median blur
        if kwargs.get("use_median_blur", False):
            kernel = int(kwargs.get("median_kernel", 5))
            kernel = kernel if kernel % 2 == 1 else kernel + 1
            processed = cv2.medianBlur(processed, kernel)

        # CLAHE
        if kwargs.get("use_clahe", False):
            clip = float(kwargs.get("clahe_clip", 2.0))
            grid = int(kwargs.get("clahe_grid", 8))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
            if len(processed.shape) == 2:
                processed = clahe.apply(processed)
            else:
                channels = cv2.split(processed)
                channels = [clahe.apply(ch) for ch in channels]
                processed = cv2.merge(channels)

        # Gamma correction
        if kwargs.get("use_gamma", False):
            gamma = float(kwargs.get("gamma_value", 1.0))
            if gamma != 1.0:
                inv_gamma = 1.0 / gamma
                table = np.array(
                    [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
                ).astype("uint8")
                processed = cv2.LUT(processed, table)

        # Histogram equalization
        if kwargs.get("use_histogram_eq", False):
            if len(processed.shape) == 2:
                processed = cv2.equalizeHist(processed)
            else:
                channels = cv2.split(processed)
                channels = [cv2.equalizeHist(ch) for ch in channels]
                processed = cv2.merge(channels)

        # Contrast stretching
        if kwargs.get("use_contrast_stretch", False):
            lower = int(kwargs.get("contrast_stretch_lower", 2))
            upper = int(kwargs.get("contrast_stretch_upper", 98))
            if len(processed.shape) == 2:
                p_low, p_high = np.percentile(processed, (lower, upper))
                processed = np.clip(
                    (processed - p_low) * 255.0 / (p_high - p_low), 0, 255
                ).astype(np.uint8)
            else:
                channels = []
                for ch in cv2.split(processed):
                    p_low, p_high = np.percentile(ch, (lower, upper))
                    ch = np.clip(
                        (ch - p_low) * 255.0 / (p_high - p_low), 0, 255
                    ).astype(np.uint8)
                    channels.append(ch)
                processed = cv2.merge(channels)

        # Ensure grayscale for morphological operations
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY)

        # Top-hat
        if kwargs.get("use_tophat", False):
            kernel_size = int(kwargs.get("tophat_kernel", 9))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_TOPHAT, kernel)

        # Black-hat
        if kwargs.get("use_blackhat", False):
            kernel_size = int(kwargs.get("blackhat_kernel", 9))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_BLACKHAT, kernel)

        # Morphological closing
        if kwargs.get("use_morph_close", False):
            kernel_size = int(kwargs.get("morph_close_kernel", 3))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

        # Morphological opening
        if kwargs.get("use_morph_open", False):
            kernel_size = int(kwargs.get("morph_open_kernel", 3))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)

        # Morphological gradient
        if kwargs.get("use_morph_gradient", False):
            kernel_size = int(kwargs.get("morph_gradient_kernel", 3))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_GRADIENT, kernel)

        # Dilation
        if kwargs.get("use_dilate", False):
            kernel_size = int(kwargs.get("dilate_kernel", 2))
            iterations = int(kwargs.get("dilate_iterations", 1))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.dilate(processed, kernel, iterations=iterations)

        # Erosion
        if kwargs.get("use_erode", False):
            kernel_size = int(kwargs.get("erode_kernel", 2))
            iterations = int(kwargs.get("erode_iterations", 1))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.erode(processed, kernel, iterations=iterations)

        # Morphological noise removal
        if kwargs.get("use_morphological_noise", False):
            kernel_size = int(kwargs.get("morph_noise_kernel", 2))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

        # Sharpening
        if kwargs.get("use_sharpen", False):
            strength = float(kwargs.get("sharpen_strength", 1.0))
            kernel_sharpen = (
                np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]) * strength / 8
            )
            kernel_sharpen[1, 1] = 1 + strength
            processed = cv2.filter2D(processed, -1, kernel_sharpen)

        # Unsharp mask
        if kwargs.get("use_unsharp_mask", False):
            sigma = float(kwargs.get("unsharp_sigma", 1.0))
            amount = float(kwargs.get("unsharp_amount", 1.0))
            gaussian = cv2.GaussianBlur(processed, (0, 0), sigma)
            processed = cv2.addWeighted(processed, 1.0 + amount, gaussian, -amount, 0)

        # Canny edge detection
        if kwargs.get("use_canny", False):
            low = int(kwargs.get("canny_low", 50))
            high = int(kwargs.get("canny_high", 150))
            processed = cv2.Canny(processed, low, high)

        # Binary threshold
        if kwargs.get("use_threshold", False):
            thresh_val = int(kwargs.get("threshold_value", 127))
            max_val = int(kwargs.get("threshold_max", 255))
            _, processed = cv2.threshold(
                processed, thresh_val, max_val, cv2.THRESH_BINARY
            )

        # Adaptive threshold
        if kwargs.get("use_adaptive_threshold", False):
            block_size = int(kwargs.get("adaptive_block_size", 11))
            block_size = block_size if block_size % 2 == 1 else block_size + 1
            c = int(kwargs.get("adaptive_c", 2))
            processed = cv2.adaptiveThreshold(
                processed,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                c,
            )

        # Otsu's threshold
        if kwargs.get("use_otsu", False):
            _, processed = cv2.threshold(
                processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        # Sauvola threshold
        if kwargs.get("use_sauvola", False):
            window = int(kwargs.get("sauvola_window", 15))
            window = window if window % 2 == 1 else window + 1
            k = float(kwargs.get("sauvola_k", 0.2))
            thresh = threshold_sauvola(processed, window_size=window, k=k)
            processed = (processed > thresh).astype(np.uint8) * 255

        return processed

    def on_mouse_wheel(self, event):
        """Handle mouse wheel zoom"""
        if self.processed_image is None:
            return

        # Get mouse position relative to canvas
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        mouse_x = event.x - canvas_width // 2 - self.pan_x
        mouse_y = event.y - canvas_height // 2 - self.pan_y

        # Zoom factor
        old_zoom = self.zoom_level
        if event.delta > 0:
            self.zoom_level = min(self.zoom_level * 1.2, 10.0)
        else:
            self.zoom_level = max(self.zoom_level / 1.2, 0.1)

        # Adjust pan to zoom towards mouse position
        zoom_ratio = self.zoom_level / old_zoom
        self.pan_x = event.x - canvas_width // 2 - mouse_x * zoom_ratio
        self.pan_y = event.y - canvas_height // 2 - mouse_y * zoom_ratio

        self.update_display()

    def on_canvas_click(self, event):
        """Handle single click (for future use)"""
        pass

    def on_pan_start(self, event):
        """Start panning"""
        self.is_panning = True
        self.pan_start_x = event.x - self.pan_x
        self.pan_start_y = event.y - self.pan_y
        self.image_canvas.config(cursor="fleur")

    def on_pan_move(self, event):
        """Pan the image"""
        if self.is_panning and self.processed_image is not None:
            self.pan_x = event.x - self.pan_start_x
            self.pan_y = event.y - self.pan_start_y
            self.update_display()

    def on_pan_end(self, event):
        """End panning"""
        self.is_panning = False
        self.image_canvas.config(cursor="")

    def on_double_click(self, event):
        """Reset zoom on double click"""
        self.reset_view()

    def zoom_in(self):
        """Zoom in button"""
        if self.processed_image is None:
            return
        self.zoom_level = min(self.zoom_level * 1.5, 10.0)
        self.update_display()

    def zoom_out(self):
        """Zoom out button"""
        if self.processed_image is None:
            return
        self.zoom_level = max(self.zoom_level / 1.5, 0.1)
        self.update_display()

    def reset_view(self):
        """Reset zoom and pan"""
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.update_display()


def main():
    root = tk.Tk()
    app = ImagePreprocessingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
