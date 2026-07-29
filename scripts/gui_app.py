"""Gradio GUI for the Synthetic Cell Image Generator."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import gradio as gr
except ImportError:
    raise SystemExit("gradio is required. Install with: uv pip install gradio") from None

from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import WBCType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CELL_LABELS: dict[WBCType, str] = {
    WBCType.NEUTROPHIL: "Neutrophil (segmented)",
    WBCType.EOSINOPHIL: "Eosinophil",
    WBCType.BASOPHIL: "Basophil",
    WBCType.MONOCYTE: "Monocyte",
    WBCType.LYMPHOCYTE_SMALL: "Lymphocyte (small)",
    WBCType.LYMPHOCYTE_LARGE: "Lymphocyte (large)",
    WBCType.BAND_NEUTROPHIL: "Band Neutrophil",
}

CELL_OPTIONS = [v.value for v in WBCType]

# Default smear counts per type
_DEFAULT_WBC_COUNTS: dict[WBCType, int] = {
    WBCType.NEUTROPHIL: 5,
    WBCType.EOSINOPHIL: 1,
    WBCType.BASOPHIL: 0,
    WBCType.MONOCYTE: 1,
    WBCType.LYMPHOCYTE_SMALL: 3,
    WBCType.LYMPHOCYTE_LARGE: 0,
    WBCType.BAND_NEUTROPHIL: 0,
}
_DEFAULT_RBC_COUNT: int = 300


def _array_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert RGBA numpy array to PIL Image."""
    return Image.fromarray(arr, mode="RGBA")


def generate_single(
    wbc_type: str,
    seed: int,
    image_size: int,
    apply_microscopy: bool,
) -> tuple[Image.Image, str]:
    """Generate a single cell image."""
    wbc = WBCType(wbc_type)
    rng = np.random.default_rng(seed)

    t0 = time.time()
    img = generate_single_cell(
        wbc_type=wbc,
        image_size=(image_size, image_size),
        rng=rng,
        apply_microscopy=apply_microscopy,
    )
    elapsed = time.time() - t0

    pil_img = _array_to_pil(img)

    filename = f"single_{wbc.value}_{seed}.png"
    filepath = OUTPUT_DIR / filename
    pil_img.save(filepath)

    return pil_img, f"Saved to {filepath} ({elapsed:.1f}s)"


def generate_batch(
    wbc_type: str,
    seed: int,
    count: int,
    image_size: int,
    apply_microscopy: bool,
) -> tuple[list[Image.Image], str]:
    """Generate multiple cells of a single type."""
    wbc = WBCType(wbc_type)
    images: list[Image.Image] = []

    t0 = time.time()
    for i in range(count):
        rng = np.random.default_rng(seed + i)
        img = generate_single_cell(
            wbc_type=wbc,
            image_size=(image_size, image_size),
            rng=rng,
            apply_microscopy=apply_microscopy,
        )
        images.append(_array_to_pil(img))

        filename = f"batch_{wbc.value}_{seed}_{i}.png"
        pil_img = _array_to_pil(img)
        pil_img.save(OUTPUT_DIR / filename)

    elapsed = time.time() - t0
    msg = f"Generated {count} image(s) in {elapsed:.1f}s"
    return images, msg


def generate_smear(
    seed: int,
    canvas_size: int,
    wbc_neutrophil: int,
    wbc_eosinophil: int,
    wbc_basophil: int,
    wbc_monocyte: int,
    wbc_lymphocyte_small: int,
    wbc_lymphocyte_large: int,
    wbc_band_neutrophil: int,
    rbc_count: int,
    auto_rbc: bool,
) -> tuple[Image.Image, str]:
    """Generate a full blood smear with explicit cell counts."""
    cell_counts: dict[WBCType, int] = {
        WBCType.NEUTROPHIL: wbc_neutrophil,
        WBCType.EOSINOPHIL: wbc_eosinophil,
        WBCType.BASOPHIL: wbc_basophil,
        WBCType.MONOCYTE: wbc_monocyte,
        WBCType.LYMPHOCYTE_SMALL: wbc_lymphocyte_small,
        WBCType.LYMPHOCYTE_LARGE: wbc_lymphocyte_large,
        WBCType.BAND_NEUTROPHIL: wbc_band_neutrophil,
    }

    # Filter out zero counts
    cell_counts = {k: v for k, v in cell_counts.items() if v > 0}

    effective_rbc_count: int | None = None if auto_rbc else int(rbc_count)

    rng = np.random.default_rng(seed)

    t0 = time.time()
    img = generate_blood_smear(
        image_size=(canvas_size, canvas_size),
        cell_counts=cell_counts if cell_counts else None,
        rbc_count=effective_rbc_count,
        rng=rng,
    )
    elapsed = time.time() - t0

    pil_img = _array_to_pil(img)
    filename = f"smear_{seed}.png"
    filepath = OUTPUT_DIR / filename
    pil_img.save(filepath)

    total_cells = sum(cell_counts.values())
    rbc_label = "auto" if auto_rbc else str(rbc_count)
    return pil_img, (
        f"Saved to {filepath} ({elapsed:.1f}s) | {total_cells} WBCs ({rbc_label} RBCs)"
    )


# ============================================================
# UI
# ============================================================

with gr.Blocks(title="Synthetic WBC Generator") as demo:
    gr.Markdown(
        """
# Synthetic WBC Image Generator

Generate synthetic White Blood Cell microscopy images using deterministic,
math-based techniques.
"""
    )

    with gr.Tabs():
        # --- Tab 1: Single Cell ---
        with gr.Tab("Single Cell"):
            with gr.Row():
                with gr.Column(scale=1):
                    cell_type = gr.Dropdown(
                        choices=CELL_OPTIONS,
                        value="neutrophil",
                        label="Cell Type",
                    )
                    seed = gr.Number(value=42, label="Seed", precision=0)
                    img_size = gr.Slider(
                        minimum=256,
                        maximum=1024,
                        value=512,
                        step=64,
                        label="Image Size (px)",
                    )
                    microscopy = gr.Checkbox(value=True, label="Apply Microscopy Effects")
                    gen_btn = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    single_output = gr.Image(label="Preview", format="png")
                    single_info = gr.Textbox(label="Info", interactive=False)

            gen_btn.click(
                fn=generate_single,
                inputs=[cell_type, seed, img_size, microscopy],
                outputs=[single_output, single_info],
            )

        # --- Tab 2: Batch ---
        with gr.Tab("Batch"):
            with gr.Row():
                with gr.Column(scale=1):
                    batch_type = gr.Dropdown(
                        choices=CELL_OPTIONS,
                        value="neutrophil",
                        label="Cell Type",
                    )
                    batch_seed = gr.Number(value=42, label="Seed", precision=0)
                    batch_count = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=4,
                        step=1,
                        label="Number of Cells",
                    )
                    batch_size = gr.Slider(
                        minimum=256,
                        maximum=1024,
                        value=512,
                        step=64,
                        label="Image Size (px)",
                    )
                    batch_microscopy = gr.Checkbox(value=True, label="Apply Microscopy Effects")
                    batch_btn = gr.Button("Generate Batch", variant="primary")
                with gr.Column(scale=2):
                    batch_gallery = gr.Gallery(
                        columns=4,
                        height="auto",
                        label="Results",
                        format="png",
                    )
                    batch_info = gr.Textbox(label="Info", interactive=False)

            batch_btn.click(
                fn=generate_batch,
                inputs=[
                    batch_type,
                    batch_seed,
                    batch_count,
                    batch_size,
                    batch_microscopy,
                ],
                outputs=[batch_gallery, batch_info],
            )

        # --- Tab 3: Blood Smear ---
        with gr.Tab("Blood Smear"):
            gr.Markdown("Set WBC type counts and RBC count below. Leave a type at 0 to exclude it.")
            with gr.Row():
                with gr.Column(scale=1):
                    smear_seed = gr.Number(value=42, label="Seed", precision=0)
                    smear_size = gr.Slider(
                        minimum=512,
                        maximum=2048,
                        value=1024,
                        step=128,
                        label="Canvas Size (px)",
                    )

                    gr.Markdown("### WBC Counts")
                    wbc_sliders: dict[WBCType, gr.Slider] = {}
                    for wbc in WBCType:
                        wbc_sliders[wbc] = gr.Slider(
                            minimum=0,
                            maximum=50,
                            value=_DEFAULT_WBC_COUNTS[wbc],
                            step=1,
                            label=CELL_LABELS[wbc],
                        )

                    gr.Markdown("### RBC Count")
                    auto_rbc = gr.Checkbox(
                        value=True,
                        label="Auto RBC Count (random 200-500)",
                    )
                    rbc_slider = gr.Slider(
                        minimum=0,
                        maximum=2000,
                        value=_DEFAULT_RBC_COUNT,
                        step=10,
                        interactive=False,
                        label="Red Blood Cells (used when Auto is disabled)",
                    )

                    def _toggle_rbc_slider(auto: bool) -> gr.Slider:
                        return gr.Slider(interactive=not auto)

                    auto_rbc.change(
                        fn=_toggle_rbc_slider,
                        inputs=auto_rbc,
                        outputs=rbc_slider,
                    )

                    smear_btn = gr.Button("Generate Smear", variant="primary")
                with gr.Column(scale=2):
                    smear_output = gr.Image(label="Preview", format="png")
                    smear_info = gr.Textbox(label="Info", interactive=False)

            smear_btn.click(
                fn=generate_smear,
                inputs=[
                    smear_seed,
                    smear_size,
                    wbc_sliders[WBCType.NEUTROPHIL],
                    wbc_sliders[WBCType.EOSINOPHIL],
                    wbc_sliders[WBCType.BASOPHIL],
                    wbc_sliders[WBCType.MONOCYTE],
                    wbc_sliders[WBCType.LYMPHOCYTE_SMALL],
                    wbc_sliders[WBCType.LYMPHOCYTE_LARGE],
                    wbc_sliders[WBCType.BAND_NEUTROPHIL],
                    rbc_slider,
                    auto_rbc,
                ],
                outputs=[smear_output, smear_info],
            )

        # --- Tab 4: Quick Compare ---
        with gr.Tab("Quick Compare"):
            gr.Markdown("Generate one sample of each selected cell type side by side.")
            with gr.Row():
                with gr.Column(scale=1):
                    compare_seed = gr.Number(value=42, label="Seed", precision=0)
                    compare_size = gr.Slider(
                        minimum=256,
                        maximum=1024,
                        value=512,
                        step=64,
                        label="Image Size (px)",
                    )
                    compare_types = gr.CheckboxGroup(
                        choices=[CELL_LABELS[w] for w in WBCType],
                        value=[CELL_LABELS[WBCType.NEUTROPHIL]],
                        label="Cell Types",
                    )
                    compare_btn = gr.Button("Generate Comparison", variant="primary")
                with gr.Column(scale=2):
                    compare_gallery = gr.Gallery(
                        columns=3,
                        height="auto",
                        label="Results",
                        format="png",
                    )
                    compare_info = gr.Textbox(label="Info", interactive=False)

            def generate_compare(
                seed_val: int, size: int, types: list[str]
            ) -> tuple[list[Image.Image], str]:
                images: list[Image.Image] = []
                t0 = time.time()
                for label in types:
                    # Reverse map label -> WBCType
                    wbc = next(w for w, lab in CELL_LABELS.items() if lab == label)
                    rng = np.random.default_rng(seed_val)
                    img = generate_single_cell(
                        wbc_type=wbc,
                        image_size=(size, size),
                        rng=rng,
                        apply_microscopy=True,
                    )
                    images.append(_array_to_pil(img))
                    pil_img = _array_to_pil(img)
                    filename = f"compare_{wbc.value}_{seed_val}.png"
                    pil_img.save(OUTPUT_DIR / filename)
                elapsed = time.time() - t0
                return images, f"Generated {len(images)} in {elapsed:.1f}s"

            compare_btn.click(
                fn=generate_compare,
                inputs=[compare_seed, compare_size, compare_types],
                outputs=[compare_gallery, compare_info],
            )


if __name__ == "__main__":
    demo.launch(server_port=7860, theme=gr.themes.Soft())
