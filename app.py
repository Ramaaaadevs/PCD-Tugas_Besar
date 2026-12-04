import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Penggantian Latar Pasfoto Formal - Kelompok Cihuy",
    layout="wide",
)

TARGET_WIDTH = 720
TARGET_HEIGHT = 960

BG_PRESETS_HEX = {
    "Merah Formal (#DB1514)": "#DB1514",
    "Biru Formal (#0090FF)": "#0090FF",
}

TUNED_CONFIGS = {
    "baseline": {"lab_bg_dist_thresh": 20.0, "hsv_sat_tol": 35.0},
    "ablasi1": {"lab_bg_dist_thresh": 20.0, "hsv_sat_tol": 45.0},
    "ablasi2": {"lab_bg_dist_thresh": 20.0, "hsv_sat_tol": 35.0},
    "proposed": {"lab_bg_dist_thresh": 20.0, "hsv_sat_tol": 60.0},
}


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def gray_to_rgb(img_gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)


def find_project_dir() -> Path | None:
    base = Path(__file__).resolve().parent
    candidates = [
        base / "TUBES PCD" / "Projectlengkap",
        base / "Projectlengkap",
        base,
    ]
    for p in candidates:
        if (p / "Dataset" / "raw").exists():
            return p
    return None


# ==============================================================================
# IMPLEMENTASI TEKNIS PIPELINE PENGOLAHAN CITRA DIGITAL
# ==============================================================================

def standardize_image(
    image: np.ndarray,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    is_mask: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    target_ratio = width / float(height)
    current_ratio = w / float(h)

    if abs(current_ratio - target_ratio) > 1e-4:
        if current_ratio > target_ratio:
            new_w = int(round(h * target_ratio))
            x0 = (w - new_w) // 2
            cropped = image[:, x0 : x0 + new_w]
        else:
            new_h = int(round(w / target_ratio))
            y0 = (h - new_h) // 2
            cropped = image[y0 : y0 + new_h, :]
    else:
        cropped = image

    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(cropped, (width, height), interpolation=interp)


def preprocess_image(image_bgr: np.ndarray, params: dict) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=params["clahe_clip_limit"],
        tileGridSize=params["clahe_tile_grid"],
    )
    l_eq = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
    return cv2.GaussianBlur(enhanced_bgr, params["pre_blur_ksize"], 0)


def color_thresholding_lab_hsv(image_bgr: np.ndarray, params: dict) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    _, w, _ = lab.shape

    p_top_left = (slice(0, 25), slice(0, 60))
    p_top_mid = (slice(0, 15), slice(w // 2 - 35, w // 2 + 35))
    p_top_right = (slice(0, 25), slice(w - 60, w))

    lab_samples = np.concatenate(
        [
            lab[p_top_left].reshape(-1, 3),
            lab[p_top_mid].reshape(-1, 3),
            lab[p_top_right].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_ref_lab = np.median(lab_samples, axis=0)

    hsv_samples = np.concatenate(
        [
            hsv[p_top_left].reshape(-1, 3),
            hsv[p_top_mid].reshape(-1, 3),
            hsv[p_top_right].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_ref_hsv = np.median(hsv_samples, axis=0)

    lab_dist = np.linalg.norm(lab - bg_ref_lab, axis=-1)
    bg_mask_lab = (lab_dist <= params["lab_bg_dist_thresh"]).astype(np.uint8) * 255

    sat_diff = np.abs(hsv[..., 1] - bg_ref_hsv[1])
    val_diff = np.abs(hsv[..., 2] - bg_ref_hsv[2])
    bg_mask_hsv = (
        (sat_diff <= params["hsv_sat_tol"]) & (val_diff <= params["hsv_val_tol"])
    ).astype(np.uint8) * 255

    return cv2.bitwise_or(bg_mask_lab, bg_mask_hsv)


def sobel_edge_barrier(image_bgr: np.ndarray, params: dict) -> np.ndarray:
    b = image_bgr[..., 0].astype(np.float32)
    g = image_bgr[..., 1].astype(np.float32)
    r = image_bgr[..., 2].astype(np.float32)
    gray_y = (0.299 * r + 0.587 * g + 0.144 * b).clip(0, 255).astype(np.uint8)

    ksize = params["sobel_ksize"]
    grad_x = cv2.Sobel(gray_y, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray_y, cv2.CV_64F, 0, 1, ksize=ksize)

    grad_mag = cv2.magnitude(grad_x, grad_y)
    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, edge_bin = cv2.threshold(
        grad_norm, params["sobel_grad_thresh"], 255, cv2.THRESH_BINARY
    )
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, params["edge_dilate_ksize"]
    )
    return cv2.dilate(edge_bin, dilate_kernel, iterations=1)


def boolean_border_connected_fg(
    initial_bg_mask: np.ndarray, edge_barrier: np.ndarray | None = None
) -> np.ndarray:
    if edge_barrier is not None:
        constrained_bg = cv2.bitwise_and(initial_bg_mask, cv2.bitwise_not(edge_barrier))
    else:
        constrained_bg = initial_bg_mask.copy()

    _, labels = cv2.connectedComponents(constrained_bg, connectivity=8)
    _, w = constrained_bg.shape

    border_labels = set()
    border_labels.update(np.unique(labels[0, :]))
    border_labels.update(np.unique(labels[:, 0]))
    border_labels.update(np.unique(labels[:, w - 1]))
    border_labels.discard(0)

    border_bg_mask = np.isin(labels, list(border_labels)).astype(np.uint8) * 255
    return cv2.bitwise_not(border_bg_mask)


def morphology_cleanup(fg_mask: np.ndarray, params: dict) -> np.ndarray:
    kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, params["morph_ksize"])
    closed = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_7x7)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_7x7)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        subject_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    else:
        subject_mask = opened

    inv_mask = cv2.bitwise_not(subject_mask)
    h, w = inv_mask.shape
    flood_filled = inv_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood_filled, ff_mask, (0, 0), 128)
    internal_holes = np.where(flood_filled == 255, 255, 0).astype(np.uint8)
    return cv2.bitwise_or(subject_mask, internal_holes)


def replace_background_hard(
    image_bgr: np.ndarray, fg_mask: np.ndarray, bg_bgr: tuple[int, int, int]
) -> np.ndarray:
    result = np.full_like(image_bgr, bg_bgr, dtype=np.uint8)
    fg_bool = fg_mask > 127
    result[fg_bool] = image_bgr[fg_bool]
    return result


def gaussian_edge_blending(
    image_bgr: np.ndarray,
    clean_binary_mask: np.ndarray,
    bg_bgr: tuple[int, int, int],
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded_mask = cv2.erode(clean_binary_mask, erode_kernel, iterations=1)

    soft_mask = cv2.GaussianBlur(
        eroded_mask,
        params["feather_blur_ksize"],
        params["feather_sigma"],
    )
    alpha = (soft_mask.astype(np.float32) / 255.0)[..., np.newaxis]

    bg_vec = np.array(bg_bgr, dtype=np.float32)
    fg_float = image_bgr.astype(np.float32)
    blended = (
        (alpha * fg_float + (1.0 - alpha) * bg_vec).clip(0, 255).astype(np.uint8)
    )
    return soft_mask, blended


def run_modular_pipeline(
    image_bgr: np.ndarray,
    bg_bgr: tuple[int, int, int],
    params: dict,
    use_preprocess: bool = True,
    use_sobel: bool = True,
    use_morph: bool = True,
    use_feather: bool = True,
    use_border_connected: bool = True,
) -> dict:
    t0 = time.perf_counter()
    std_img = standardize_image(image_bgr, is_mask=False)

    work_img = preprocess_image(std_img, params) if use_preprocess else std_img
    initial_bg = color_thresholding_lab_hsv(work_img, params)
    edge_barrier = sobel_edge_barrier(work_img, params) if use_sobel else np.zeros_like(initial_bg)

    if use_border_connected:
        fg_border = boolean_border_connected_fg(
            initial_bg, edge_barrier=edge_barrier if use_sobel else None
        )
    else:
        constrained_bg = (
            cv2.bitwise_and(initial_bg, cv2.bitwise_not(edge_barrier))
            if use_sobel
            else initial_bg
        )
        fg_border = cv2.bitwise_not(constrained_bg)

    clean_mask = morphology_cleanup(fg_border, params) if use_morph else fg_border

    if use_feather:
        soft_mask, output_bgr = gaussian_edge_blending(
            std_img, clean_mask, bg_bgr, params
        )
    else:
        soft_mask = clean_mask
        output_bgr = replace_background_hard(std_img, clean_mask, bg_bgr)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "std_img": std_img,
        "enhanced_img": work_img,
        "initial_bg": initial_bg,
        "edge_barrier": edge_barrier,
        "fg_border": fg_border,
        "fg_mask": clean_mask,
        "soft_mask": soft_mask,
        "output_bgr": output_bgr,
        "time_ms": elapsed_ms,
    }


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    pred = pred_mask > 127
    gt = gt_mask > 127
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return {
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
    }


def encode_image(img_bgr: np.ndarray, ext: str = ".jpg") -> bytes:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img_bgr, params)
    return buf.tobytes() if ok else b""


# ==============================================================================
# ANTARMUKA STREAMLIT (SIMPEL & LANGSUNG)
# ==============================================================================

st.title("Otomatisasi Penggantian Latar Belakang Pasfoto Formal")
st.caption(
    "Kelompok Cihuy (RA-08) · Pengolahan Citra Digital (IF25-40410) · "
    "Segmentasi Warna CIELAB/HSV & Deteksi Tepi Sobel"
)

project_dir = find_project_dir()
raw_dir = project_dir / "Dataset" / "raw" if project_dir else None
mask_dir = project_dir / "Dataset" / "masks" if project_dir else None
summary_csv = (
    project_dir / "output_komparasi" / "rekapitulasi_perbandingan_4_skenario.csv"
    if project_dir
    else None
)

with st.sidebar:
    st.header("Pengaturan")

    bg_choice = st.radio(
        "Warna Latar Belakang",
        options=["Merah Formal (#DB1514)", "Biru Formal (#0090FF)", "Warna Kustom"],
    )
    if bg_choice == "Warna Kustom":
        chosen_hex = st.color_picker("Pilih Warna Latar", value="#DB1514")
    else:
        chosen_hex = BG_PRESETS_HEX[bg_choice]
    bg_bgr = hex_to_bgr(chosen_hex)

    st.divider()
    st.subheader("Tahapan Pipeline Aktif")
    use_preprocess = st.checkbox(
        "1. Pra-pemrosesan (CLAHE Kanal L + Gaussian 5×5)", value=True
    )
    use_sobel = st.checkbox(
        "2. Pembatas Tepi Konvolusi Sobel 3×3", value=True
    )
    use_morph = st.checkbox(
        "3. Morfologi 7×7, Komponen Terbesar & Hole Fill", value=True
    )
    use_feather = st.checkbox(
        "4. Penghalusan Tepi Gaussian Feathering 9×9", value=True
    )

    with st.expander("Parameter Teknis", expanded=False):
        lab_thresh = st.slider(
            "Ambang Jarak Warna LAB (T_LAB)", 10.0, 45.0, 20.0, 1.0
        )
        hsv_sat_tol = st.slider(
            "Toleransi Saturasi HSV (T_S)", 15.0, 90.0, 60.0, 5.0
        )
        sobel_thresh = st.slider("Ambang Gradien Sobel", 15, 80, 38, 1)
        clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 4.0, 2.0, 0.5)
        feather_k = st.select_slider(
            "Ukuran Kernel Feathering", options=[3, 5, 7, 9, 11, 13], value=9
        )

params = {
    "clahe_clip_limit": clahe_clip,
    "clahe_tile_grid": (8, 8),
    "pre_blur_ksize": (5, 5),
    "lab_bg_dist_thresh": lab_thresh,
    "hsv_sat_tol": hsv_sat_tol,
    "hsv_val_tol": 55.0,
    "sobel_ksize": 3,
    "sobel_grad_thresh": sobel_thresh,
    "edge_dilate_ksize": (3, 3),
    "morph_ksize": (7, 7),
    "feather_blur_ksize": (feather_k, feather_k),
    "feather_sigma": 2.5,
}

# Bagian Input Citra
col_up, col_sample = st.columns([3, 2])
with col_up:
    uploaded_file = st.file_uploader(
        "Unggah pasfoto (JPG / PNG) — atau gunakan sampel dataset di samping",
        type=["jpg", "jpeg", "png", "webp"],
    )

sample_labels = {
    "47.jpg": "47.jpg — Kemeja Hijau Sage (Testing Set)",
    "6.jpg": "6.jpg — Kaos Hitam Latar Polos (Testing Set)",
    "5.jpg": "5.jpg — Kaos Hitam + Tali Dinding (Testing Set)",
    "46.jpg": "46.jpg — Kemeja Hijau Sage + Tas (Testing Set)",
    "50.jpg": "50.jpg — Kemeja Hijau Sage Kontras (Testing Set)",
    "7.jpg": "7.jpg — Kasus Batas: Kemeja Putih di Tembok Putih",
    "9.jpg": "9.jpg — Kasus Batas: Latar Pintu Kayu & Gorden",
}

selected_sample_path: Path | None = None
if raw_dir and raw_dir.exists():
    available_files = sorted(
        [p.name for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=lambda x: (0 if x in sample_labels else 1, int(Path(x).stem) if Path(x).stem.isdigit() else 999),
    )
    with col_sample:
        chosen_sample_name = st.selectbox(
            "Sampel Dataset Uji (aktif bila belum unggah foto)",
            options=available_files,
            format_func=lambda x: sample_labels.get(x, x),
            disabled=uploaded_file is not None,
        )
    if uploaded_file is None and available_files:
        selected_sample_path = raw_dir / chosen_sample_name

input_bgr: np.ndarray | None = None
source_name = "pasfoto"
gt_mask: np.ndarray | None = None

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    input_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    source_name = Path(uploaded_file.name).stem
elif selected_sample_path is not None and selected_sample_path.exists():
    input_bgr = cv2.imread(str(selected_sample_path))
    source_name = selected_sample_path.stem
    if mask_dir and mask_dir.exists():
        gt_candidates = list(mask_dir.glob(f"{source_name}.*"))
        if gt_candidates:
            gt_raw = cv2.imread(str(gt_candidates[0]), cv2.IMREAD_GRAYSCALE)
            if gt_raw is not None:
                gt_mask = standardize_image(gt_raw, is_mask=True)

if input_bgr is None:
    st.info("Silakan unggah foto pasfoto terlebih dahulu untuk memulai pemrosesan.")
    st.stop()

res = run_modular_pipeline(
    input_bgr,
    bg_bgr=bg_bgr,
    params=params,
    use_preprocess=use_preprocess,
    use_sobel=use_sobel,
    use_morph=use_morph,
    use_feather=use_feather,
    use_border_connected=(use_sobel or use_morph),
)

tab_utama, tab_tahap, tab_komparasi = st.tabs(
    [
        "Hasil Pasfoto (3:4)",
        "Tahapan Pengolahan Citra",
        "Perbandingan 4 Skenario",
    ]
)

with tab_utama:
    c_in, c_out, c_info = st.columns([2, 2, 1.5])
    with c_in:
        st.markdown("**Citra Standar 3:4 (720×960)**")
        st.image(bgr_to_rgb(res["std_img"]), use_container_width=True)
    with c_out:
        st.markdown(f"**Hasil Ganti Latar ({chosen_hex.upper()})**")
        st.image(bgr_to_rgb(res["output_bgr"]), use_container_width=True)
    with c_info:
        st.markdown("**Ringkasan Eksekusi**")
        st.metric("Waktu Komputasi", f"{res['time_ms']:.1f} ms")
        if gt_mask is not None:
            m = compute_metrics(res["fg_mask"], gt_mask)
            st.metric("IoU (vs Ground Truth)", f"{m['IoU']:.4f}")
            st.metric("F1-Score", f"{m['F1-Score']:.4f}")
            st.caption(
                f"Precision: `{m['Precision']:.4f}` · Recall: `{m['Recall']:.4f}`"
            )

        st.divider()
        st.download_button(
            label="Unduh Pasfoto (.JPG)",
            data=encode_image(res["output_bgr"], ".jpg"),
            file_name=f"{source_name}_pasfoto.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )
        st.download_button(
            label="Unduh Pasfoto (.PNG)",
            data=encode_image(res["output_bgr"], ".png"),
            file_name=f"{source_name}_pasfoto.png",
            mime="image/png",
            use_container_width=True,
        )

with tab_tahap:
    st.caption(
        "Keluaran matriks citra pada setiap tahap pemrosesan sesuai alur metodologi:"
    )
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.markdown("**1. Pra-pemrosesan (CLAHE L + Gaussian 5×5)**")
        st.image(bgr_to_rgb(res["enhanced_img"]), use_container_width=True)
    with r1c2:
        st.markdown("**2. Initial BG Mask (3-Patch LAB/HSV)**")
        st.image(gray_to_rgb(res["initial_bg"]), use_container_width=True)
    with r1c3:
        st.markdown("**3. Pembatas Tepi Sobel 3×3 (Gx, Gy + Dilasi)**")
        st.image(gray_to_rgb(res["edge_barrier"]), use_container_width=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.markdown("**4. Logika Boolean & Border-Connected FG**")
        st.image(gray_to_rgb(res["fg_border"]), use_container_width=True)
    with r2c2:
        st.markdown("**5. Morfologi 7×7, Komponen Terbesar & Hole Fill**")
        st.image(gray_to_rgb(res["fg_mask"]), use_container_width=True)
    with r2c3:
        st.markdown("**6. Alpha Matte (Gaussian Feathering)**")
        st.image(gray_to_rgb(res["soft_mask"]), use_container_width=True)

with tab_komparasi:
    st.caption(
        "Perbandingan langsung keempat skenario studi ablasi pada citra yang sedang dipilih:"
    )
    p_base = dict(params, **TUNED_CONFIGS["baseline"])
    p_ab1 = dict(params, **TUNED_CONFIGS["ablasi1"])
    p_ab2 = dict(params, **TUNED_CONFIGS["ablasi2"])
    p_prop = dict(params, **TUNED_CONFIGS["proposed"])

    r_base = run_modular_pipeline(
        input_bgr, bg_bgr, p_base,
        use_preprocess=False, use_sobel=False, use_morph=False, use_feather=False, use_border_connected=False
    )
    r_ab1 = run_modular_pipeline(
        input_bgr, bg_bgr, p_ab1,
        use_preprocess=True, use_sobel=False, use_morph=True, use_feather=False, use_border_connected=True
    )
    r_ab2 = run_modular_pipeline(
        input_bgr, bg_bgr, p_ab2,
        use_preprocess=True, use_sobel=True, use_morph=False, use_feather=False, use_border_connected=False
    )
    r_prop = run_modular_pipeline(
        input_bgr, bg_bgr, p_prop,
        use_preprocess=True, use_sobel=True, use_morph=True, use_feather=True, use_border_connected=True
    )

    scenarios = [
        ("1. Baseline (Warna Saja)", r_base),
        ("2. Ablasi 1 (Tanpa Sobel)", r_ab1),
        ("3. Ablasi 2 (Tanpa Morfologi)", r_ab2),
        ("4. Metode Usulan (Lengkap)", r_prop),
    ]
    cols = st.columns(4)
    for col, (title, r_sc) in zip(cols, scenarios):
        with col:
            st.markdown(f"**{title}**")
            st.image(bgr_to_rgb(r_sc["output_bgr"]), use_container_width=True)
            if gt_mask is not None:
                m_sc = compute_metrics(r_sc["fg_mask"], gt_mask)
                st.caption(
                    f"IoU: `{m_sc['IoU']:.4f}` · F1: `{m_sc['F1-Score']:.4f}` · `{r_sc['time_ms']:.1f} ms`"
                )
            else:
                st.caption(f"Waktu: `{r_sc['time_ms']:.1f} ms`")

    if summary_csv and summary_csv.exists():
        st.divider()
        st.markdown("**Rekapitulasi Hasil Pengujian pada 10 Citra Testing Set**")
        df_sum = pd.read_csv(summary_csv)
        df_sum = df_sum.rename(columns={"Mean Dice": "Mean F1-Score"})
        st.dataframe(df_sum, use_container_width=True, hide_index=True)
