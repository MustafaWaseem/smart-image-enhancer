import base64
import os

import cv2
import flet as ft
import numpy as np


# ---------- Image processing ----------
def compute_sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def apply_grayscale(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def apply_kernel_sharpen(img: np.ndarray, strength: float) -> np.ndarray:
    kernel = np.array(
        [
            [0, -strength, 0],
            [-strength, 1 + 4 * strength, -strength],
            [0, -strength, 0],
        ],
        dtype=np.float32,
    )
    return cv2.filter2D(img, -1, kernel)


def apply_unsharp_mask(img: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def img_to_base64(img: np.ndarray, ext: str = ".png") -> str:
    _, buffer = cv2.imencode(ext, img)
    return base64.b64encode(buffer).decode("utf-8")


def save_image(img: np.ndarray, filename: str) -> str:
    """Save to Downloads if writable, otherwise to app storage. Returns final path."""
    candidates = [
        "/storage/emulated/0/Download",
        os.path.expanduser("~/Downloads"),
        os.getenv("FLET_APP_STORAGE_DATA", ""),
        os.getcwd(),
    ]
    for folder in candidates:
        if not folder or not os.path.isdir(folder):
            continue
        path = os.path.join(folder, filename)
        try:
            if cv2.imwrite(path, img):
                return path
        except Exception:
            continue
    raise IOError("Koi writable folder nahi mila")


# ---------- UI ----------
def main(page: ft.Page):
    page.title = "Smart Image Enhancer"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 0
    page.scroll = ft.ScrollMode.AUTO
    page.horizontal_alignment = ft.CrossAxisAlignment.STRETCH

    state = {"orig_img": None, "proc_img": None, "file_ext": ".png",
             "file_size_kb": 0.0, "orig_score": 0.0}

    banner = ft.Container(
        gradient=ft.LinearGradient(
            begin=ft.alignment.top_left,
            end=ft.alignment.bottom_right,
            colors=["#800000", "#4A0000"],
        ),
        padding=ft.padding.only(top=40, bottom=18, left=20, right=20),
        content=ft.Column(
            [
                ft.Text("Smart Image Enhancer", size=22, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                ft.Text("Sharpen, Grayscale & Compare", size=13, color=ft.Colors.WHITE70),
            ],
            spacing=2,
        ),
    )

    status_text = ft.Text(
        "How to use: Upload a JPG/PNG image, adjust sliders, compare and save!",
        size=13, color=ft.Colors.GREY_700,
    )

    card_res = ft.Text("-", weight=ft.FontWeight.BOLD, size=14)
    card_size = ft.Text("-", weight=ft.FontWeight.BOLD, size=14)
    card_score = ft.Text("-", weight=ft.FontWeight.BOLD, size=14)

    def make_info_card(title: str, value_control: ft.Text):
        return ft.Container(
            expand=True, padding=10,
            border=ft.border.all(1, ft.Colors.GREY_300),
            border_radius=10, bgcolor=ft.Colors.GREY_50,
            content=ft.Column(
                [ft.Text(title, size=11, color=ft.Colors.GREY_600), value_control],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=4,
            ),
        )

    info_row = ft.Row(
        [make_info_card("Resolution", card_res),
         make_info_card("Size", card_size),
         make_info_card("Sharpness", card_score)],
        spacing=8,
    )

    img_orig_view = ft.Image(fit=ft.ImageFit.CONTAIN, height=260, visible=False)
    img_proc_view = ft.Image(fit=ft.ImageFit.CONTAIN, height=260, visible=False)
    img_side_orig = ft.Image(fit=ft.ImageFit.CONTAIN, height=220, expand=True)
    img_side_proc = ft.Image(fit=ft.ImageFit.CONTAIN, height=220, expand=True)

    side_by_side_view = ft.Row(
        [
            ft.Column([ft.Text("Original", size=12, weight=ft.FontWeight.BOLD), img_side_orig],
                      expand=True, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Column([ft.Text("Processed", size=12, weight=ft.FontWeight.BOLD), img_side_proc],
                      expand=True, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
        ],
        visible=False,
    )

    tabs = ft.Tabs(
        selected_index=0, animation_duration=200, visible=False, height=340,
        tabs=[
            ft.Tab(text="Side by Side", content=ft.Container(content=side_by_side_view, padding=10)),
            ft.Tab(text="Original", content=ft.Container(content=img_orig_view, padding=10, alignment=ft.alignment.center)),
            ft.Tab(text="Processed", content=ft.Container(content=img_proc_view, padding=10, alignment=ft.alignment.center)),
        ],
    )

    op_radio = ft.RadioGroup(
        value="Sharpen",
        content=ft.Row([ft.Radio(value="Sharpen", label="Sharpen"),
                        ft.Radio(value="Grayscale", label="Grayscale")]),
    )
    method_dropdown = ft.Dropdown(
        label="Sharpening Method", value="Kernel",
        options=[ft.dropdown.Option("Kernel", "Kernel Filter"),
                 ft.dropdown.Option("Unsharp", "Unsharp Mask")],
    )
    strength_slider = ft.Slider(min=0.1, max=3.0, value=1.0, divisions=29, label="Strength: {value}")
    amount_slider = ft.Slider(min=0.1, max=3.0, value=1.2, divisions=29, label="Amount: {value}")
    sigma_slider = ft.Slider(min=0.5, max=5.0, value=1.5, divisions=45, label="Sigma: {value}")

    kernel_box = ft.Column([ft.Text("Strength", size=12), strength_slider])
    unsharp_box = ft.Column(
        [ft.Text("Amount", size=12), amount_slider, ft.Text("Sigma", size=12), sigma_slider],
        visible=False,
    )
    sharpen_settings = ft.Column([method_dropdown, kernel_box, unsharp_box])

    def process_and_refresh(e=None):
        orig = state["orig_img"]
        if orig is None:
            return
        op = op_radio.value
        sharpen_settings.visible = op == "Sharpen"
        kernel_box.visible = method_dropdown.value == "Kernel"
        unsharp_box.visible = method_dropdown.value == "Unsharp"

        if op == "Grayscale":
            proc = apply_grayscale(orig)
        elif method_dropdown.value == "Kernel":
            proc = apply_kernel_sharpen(orig, float(strength_slider.value))
        else:
            proc = apply_unsharp_mask(orig, float(amount_slider.value), float(sigma_slider.value))
        card_size.value = f"{state['file_size_kb']:.1f} KB"

        state["proc_img"] = proc
        new_score = compute_sharpness(proc)
        diff = new_score - state["orig_score"]
        sign = "+" if diff >= 0 else ""
        card_score.value = f"{new_score:.0f} ({sign}{diff:.0f})"

        b64 = img_to_base64(proc, state["file_ext"])
        img_proc_view.src_base64 = b64
        img_side_proc.src_base64 = b64
        img_proc_view.visible = True
        side_by_side_view.visible = True
        page.update()

    for ctl in (op_radio, method_dropdown, strength_slider, amount_slider, sigma_slider):
        ctl.on_change = process_and_refresh

    def show_error(msg):
        status_text.value = msg
        status_text.color = ft.Colors.RED
        page.update()

    def on_file_picked(e: ft.FilePickerResultEvent):
        try:
            if not e.files:
                return
            f = e.files[0]
            if not f.path:
                show_error("Error: File ka path nahi mila.")
                return

            data = np.fromfile(f.path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                show_error("Error: Image read nahi hui. JPG ya PNG try karein.")
                return

            h, w = img.shape[:2]
            if w > 1080:
                scale = 1080 / w
                img = cv2.resize(img, (1080, int(h * scale)))
                h, w = img.shape[:2]

            ext = os.path.splitext(f.name)[1].lower()
            state["orig_img"] = img
            state["file_ext"] = ".jpg" if ext in (".jpg", ".jpeg") else ".png"
            state["file_size_kb"] = os.path.getsize(f.path) / 1024.0
            state["orig_score"] = compute_sharpness(img)

            card_res.value = f"{w}x{h}"
            b64 = img_to_base64(img, state["file_ext"])
            img_orig_view.src_base64 = b64
            img_side_orig.src_base64 = b64
            img_orig_view.visible = True
            tabs.visible = True
            btn_save.disabled = False
            status_text.value = f"Loaded: {f.name}"
            status_text.color = ft.Colors.GREEN_700
            process_and_refresh()
        except Exception as ex:
            show_error(f"Error: {ex}")

    def on_save_click(e):
        if state["proc_img"] is None:
            return
        try:
            path = save_image(state["proc_img"], f"enhanced_result{state['file_ext']}")
            msg = f"Saved: {path}"
        except Exception as ex:
            msg = f"Save fail: {ex}"
        page.open(ft.SnackBar(ft.Text(msg)))

    upload_picker = ft.FilePicker(on_result=on_file_picked)
    page.overlay.append(upload_picker)

    btn_upload = ft.ElevatedButton(
        "Upload Image", icon=ft.Icons.UPLOAD_FILE,
        bgcolor="#800000", color=ft.Colors.WHITE,
        on_click=lambda _: upload_picker.pick_files(
            allow_multiple=False, file_type=ft.FilePickerFileType.IMAGE
        ),
    )
    btn_save = ft.ElevatedButton(
        "Download Result", icon=ft.Icons.DOWNLOAD,
        disabled=True, on_click=on_save_click,
    )

    body = ft.Container(
        padding=16,
        content=ft.Column(
            [
                status_text,
                ft.Row([btn_upload, btn_save], alignment=ft.MainAxisAlignment.SPACE_EVENLY),
                info_row,
                tabs,
                ft.Divider(),
                ft.Text("Settings", size=16, weight=ft.FontWeight.BOLD),
                op_radio,
                sharpen_settings,
            ],
            spacing=12,
        ),
    )
    page.add(banner, body)


ft.app(target=main)
