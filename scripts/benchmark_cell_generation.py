from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path so we can import cell_gen
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import DEFAULT_RENDER_SCALE, WBCType

RUNS: int = 10
IMAGE_SIZE: tuple[int, int] = (512, 512)


def benchmark_cell_type(wbc_type: WBCType, runs: int = RUNS) -> dict[str, float]:
    """Run generate_single_cell N times and return timing stats."""
    times: list[float] = []
    for _ in range(runs):
        rng = np.random.default_rng()
        start = time.perf_counter()
        generate_single_cell(wbc_type=wbc_type, image_size=IMAGE_SIZE, rng=rng)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    return {
        "mean": float(np.mean(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "std": float(np.std(times)),
    }


def benchmark_stage(wbc_type: WBCType, runs: int = 3) -> None:
    """Time key bottleneck stages individually."""
    from skimage import draw

    import cell_gen.granules.render as gr
    import cell_gen.nucleus.membrane as nm
    from cell_gen.color.stain import apply_uneven_staining
    from cell_gen.granules.placement import place_granules

    h, w = IMAGE_SIZE
    canvas_min = min(w, h)
    cell_radius_px = canvas_min * 0.40 / 2.0

    print(f"\nPer-stage breakdown ({runs} runs, {wbc_type.value}):")
    print("=" * 60)

    # --- membrane ---
    membrane_times: list[float] = []
    for _ in range(runs):
        rng = np.random.default_rng()
        from cell_gen.nucleus.shapes import generate_nucleus_shape

        nucleus = generate_nucleus_shape(wbc_type=wbc_type, cell_radius_px=cell_radius_px, rng=rng)
        # Convert nucleus shape to mask (same as single_cell.py does)
        nucleus_mask = np.zeros((h, w), dtype=bool)
        if isinstance(nucleus, list):
            for lobe in nucleus:
                rr, cc = draw.polygon(lobe[:, 1], lobe[:, 0], shape=(h, w))
                nucleus_mask[rr, cc] = True
        else:
            rr, cc = draw.polygon(nucleus[:, 1], nucleus[:, 0], shape=(h, w))
            nucleus_mask[rr, cc] = True

        start = time.perf_counter()
        nm.render_nuclear_membrane(nucleus_mask, color=(60, 20, 80))
        membrane_times.append(time.perf_counter() - start)

    # --- granules ---
    granule_times: list[float] = []
    for _ in range(runs):
        rng = np.random.default_rng()
        cell_mask = np.zeros((h, w), dtype=bool)
        nuc_mask = np.zeros((h, w), dtype=bool)
        positions = place_granules(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nuc_mask,
            wbc_type=wbc_type,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        start = time.perf_counter()
        gr.render_granules(
            image=np.zeros((h, w, 4), dtype=np.uint8),
            positions=positions,
            wbc_type=wbc_type,
            rng=rng,
        )
        granule_times.append(time.perf_counter() - start)

    # --- uneven stain ---
    stain_times: list[float] = []
    for _ in range(runs):
        rng = np.random.default_rng()
        start = time.perf_counter()
        apply_uneven_staining(np.zeros((h, w, 4), dtype=np.uint8), rng=rng)
        stain_times.append(time.perf_counter() - start)

    for name, times in [
        ("membrane", membrane_times),
        ("granules", granule_times),
        ("uneven_stain", stain_times),
    ]:
        avg = float(np.mean(times))
        std = float(np.std(times))
        bar = "#" * int(avg * 500)
        print(f"  {name:<20s} | mean: {avg:7.4f}s | std: {std:7.4f}s  {bar}")
    print("=" * 60)


def main() -> None:
    cell_types = [
        WBCType.NEUTROPHIL,
        WBCType.EOSINOPHIL,
        WBCType.BASOPHIL,
        WBCType.MONOCYTE,
        WBCType.LYMPHOCYTE_SMALL,
        WBCType.LYMPHOCYTE_LARGE,
        WBCType.BAND_NEUTROPHIL,
    ]

    # Parse args
    mode: str = "full"
    for arg in sys.argv[1:]:
        if arg == "--stages":
            mode = "stages"
        elif arg == "--single":
            mode = "single"

    if mode == "stages":
        benchmark_stage(WBCType.NEUTROPHIL)
        return

    if mode == "single":
        stats = benchmark_cell_type(WBCType.NEUTROPHIL)
        print(
            f"Neutrophil ({RUNS} runs): mean={stats['mean']:.4f}s  "
            f"min={stats['min']:.4f}s  max={stats['max']:.4f}s  "
            f"std={stats['std']:.4f}s"
        )
        return

    print(f"Cell Generation Benchmark ({RUNS} runs each, 512x512)")
    print("=" * 70)
    print(f"{'Cell Type':<20s} | {'Mean':>8s} | {'Min':>8s} | {'Max':>8s} | {'Std':>8s}")
    print("-" * 70)

    for wbc_type in cell_types:
        stats = benchmark_cell_type(wbc_type)
        print(
            f"  {wbc_type.value:<18s} | {stats['mean']:7.4f}s | "
            f"{stats['min']:7.4f}s | {stats['max']:7.4f}s | "
            f"{stats['std']:7.4f}s"
        )

    print("-" * 70)


if __name__ == "__main__":
    main()
