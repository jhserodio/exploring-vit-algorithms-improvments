#!/usr/bin/env python3
"""Phase 2 ORCA catalog, strict source validation and binary spatial checks.

The only image sources are checked-in ORCA files. Never generates images,
masks, diagnoses or labels. Built with Python stdlib and the existing PNG
auditor; spatial metrics use original bytes in memory, never save derivatives.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from audit_orca_dataset import decode_png

CASE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
WIDTH = 512
HEIGHT = 512
RESIZE = 592
CROP = 518
PATCH = 14
GRID = 37
LEFT = TOP = (RESIZE - CROP) // 2
ALLOWED_LABELS = (0, 255)


class HarnessContractError(ValueError):
    """Expected failure for an invalid test contract or dataset provenance."""


def require(condition: bool, msg: str) -> None:
    if not condition:
        raise HarnessContractError(msg)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_file(root: Path, name: str) -> Path:
    require(isinstance(name, str) and "\\" not in name and name != "",
            "invalid relative path")
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts, "path outside dataset")
    resolved_root = root.resolve()
    resolved = (resolved_root / p).resolve()
    require(resolved.is_relative_to(resolved_root), "path outside dataset root")
    require(resolved.is_file(), "dataset file missing")
    return resolved


def _ids_from_stem(stem: str) -> tuple[str, int]:
    match = CASE_RE.search(stem)
    require(match is not None, "missing TCGA case prefix")
    id_and_core = stem.rsplit("_", 1)
    require(len(id_and_core) == 2 and id_and_core[-1].isdigit(),
            "missing numeric core suffix")
    core = int(id_and_core[-1])
    require(core in (0, 1), "invalid ORCA core index")
    return match.group(), core


def _pair(split: str, image: Path, mask: Path, root: Path) -> dict[str, Any]:
    require(mask.stem == image.stem + "_mask", "mask does not match image")
    case, core = _ids_from_stem(image.stem)
    head_image = decode_png(image, pixel_counts=False)
    head_mask = decode_png(mask, pixel_counts=True)
    require((head_image["width"], head_image["height"], head_image["color_type"], head_image["depth"]) == (512, 512, 2, 8),
            "unexpected RGB8 image format")
    require((head_mask["width"], head_mask["height"], head_mask["color_type"], head_mask["depth"]) == (512, 512, 0, 8),
            "unexpected L8 mask format")
    require(set(head_mask["pixel_counts"]) == set(ALLOWED_LABELS),
            "non-binary ORCA annotation (expected exactly 0,255)")
    return {
        "case_id": case,
        "core_id": core,
        "split": split,
        "image_path": image.relative_to(root).as_posix(),
        "mask_path": mask.relative_to(root).as_posix(),
        "image_sha256": head_image["sha256"],
        "mask_sha256": head_mask["sha256"],
        "source_width": WIDTH,
        "source_height": HEIGHT,
        "mask_values": list(ALLOWED_LABELS),
        "label_schema_version": "orca-binary-pixel-0-255-v1",
        "preprocessing_revision": "dinov2-v0-592-518-catmullrom-mask-nearest-v1",
        "annotation_source": "original_corresponding_file",
        "clinical_label_semantics": "not_proven_for_binary_variant",
        "wsi_x": None, "wsi_y": None, "micrometers_per_pixel": None,
    }


def build_manifest(root: Path) -> dict[str, Any]:
    """Build deterministic, reproducible source manifest from existing 400 PNGs."""
    root = root.resolve()
    pairs: list[dict[str, Any]] = []
    for split in ("training", "testing"):
        images = root / split / "tumor" / "tma"
        masks = root / split / "lesion_annotations"
        require(images.is_dir() and masks.is_dir(), "missing ORCA split directory")
        names = {x.stem for x in images.glob("*.png")}
        mask_names = {x.stem.removesuffix("_mask") for x in masks.glob("*_mask.png")}
        require(names == mask_names, "missing or orphan annotations")
        require(len(names) == 100, "unexpected ORCA split image count")
        for stem in sorted(names):
            pairs.append(_pair(split, images / (stem + ".png"),
                               masks / (stem + "_mask.png"), root))
    manifest = {
        "schema_version": 1,
        "dataset_id": "ORCA_512x512",
        "source": "ORCA existing checked-in PNGs, no generated images",
        "label_scheme": "binary_0_255_clinical_interpretation_pending",
        "redistribution_rights": "not_independently_confirmed",
        "width": WIDTH, "height": HEIGHT,
        "seed": 20261123,
        "model_id": "facebook/dinov2-base",
        "dtype": "f32",
        "layout": "CHW",
        "requested_device": "cpu",
        "tolerances": {"max_abs": 0.001, "relative_l2": 0.001},
        "pairs": pairs,
    }
    validate_manifest(manifest, root, content_check=False)
    return manifest


def validate_manifest(manifest: dict, root: Path,
                      *, content_check: bool = True) -> None:
    require(type(manifest) is dict and manifest.get("schema_version") == 1,
            "unknown manifest schema")
    require(manifest.get("dataset_id") == "ORCA_512x512", "unexpected dataset")
    require(manifest.get("width") == WIDTH and manifest.get("height") == HEIGHT,
            "unexpected source geometry")
    require(type(manifest.get("seed")) is int, "seed missing or invalid")
    require(manifest.get("dtype") == "f32" and manifest.get("layout") == "CHW",
            "incorrect manifest tensor contract")
    require(manifest.get("requested_device") == "cpu", "unsupported dataset device")
    require(manifest.get("redistribution_rights") == "not_independently_confirmed",
            "source redistribution not independently authorized")
    for key in ("max_abs", "relative_l2"):
        tol = manifest.get("tolerances", {}).get(key)
        require(type(tol) in (int, float) and math.isfinite(tol) and 0 <= tol < 1,
                f"invalid tolerance {key}")
    pairs = manifest.get("pairs")
    require(type(pairs) is list and len(pairs) == 200, "expected 200 registered ORCA pairs")
    unique_paths: set[str] = set()
    cases: dict[str, set[str]] = {"training": set(), "testing": set()}
    split_counts = Counter()
    for p in pairs:
        require(type(p) is dict, "pair must be an object")
        split = p.get("split")
        require(split in cases, "invalid ORCA split")
        source = p.get("image_path")
        target = p.get("mask_path")
        image = _safe_file(root, source)
        mask = _safe_file(root, target)
        require(source.startswith(split + "/tumor/tma/"), "image path in wrong split")
        require(target.startswith(split + "/lesion_annotations/"), "mask path in wrong split")
        require(mask.stem == image.stem + "_mask", "cross-pair mask injection detected")
        case, core = _ids_from_stem(image.stem)
        require(case == p.get("case_id") and core == p.get("core_id"),
                "case/core identity mismatch")
        require(source not in unique_paths and target not in unique_paths,
                "duplicate ORCA file usage")
        unique_paths.update((source, target))
        cases[split].add(case)
        split_counts[split] += 1
        require((p.get("source_width"), p.get("source_height")) == (512, 512),
                "wrong source dimensions")
        require(p.get("mask_values") == [0, 255], "mask class set invalid")
        require(p.get("label_schema_version") == "orca-binary-pixel-0-255-v1",
                "unrecognized binary annotation schema")
        require(p.get("preprocessing_revision") == "dinov2-v0-592-518-catmullrom-mask-nearest-v1",
                "unexpected geometry/resize contract")
        require(p.get("clinical_label_semantics") == "not_proven_for_binary_variant",
                "clinical label provenance is not verified")
        require(all(isinstance(p.get(k), str) and SHA256_RE.fullmatch(p[k])
                    for k in ("image_sha256", "mask_sha256")), "missing hash")
        require(p.get("wsi_x") is None and p.get("wsi_y") is None
                and p.get("micrometers_per_pixel") is None,
                "unverified WSI physical coordinates")
        if content_check:
            require(sha256_file(image) == p["image_sha256"], "image hash changed")
            require(sha256_file(mask) == p["mask_sha256"], "mask hash changed")
            im = decode_png(image, pixel_counts=False)
            ma = decode_png(mask, pixel_counts=True)
            require((im["width"], im["height"], im["color_type"]) == (512, 512, 2),
                    "source RGB8 format changed")
            require((ma["width"], ma["height"], ma["color_type"]) == (512, 512, 0),
                    "source L8 mask format changed")
            require(set(ma["pixel_counts"]) == {0, 255}, "invalid mask intensity")
    require(split_counts == {"training": 100, "testing": 100}, "split sample count mismatch")
    require(len(cases["training"]) == 51 and len(cases["testing"]) == 50,
            "split case count mismatch")
    require(not (cases["training"] & cases["testing"]), "TCGA case leakage between splits")
    require(len(cases["training"] | cases["testing"]) == 101, "case count mismatch")


def spatial_coverage(pair: dict[str, Any], root: Path, *,
                     label_bytes: bytes | None = None,
                     crop_shift_x: int = 0, crop_shift_y: int = 0) -> dict[str, Any]:
    """Reproduce V0 geometric coordinates on the existing ORCA mask.

    The image's CatmullRom photometric preprocessing belongs to the Rust V0
    reference; this reader enforces the same resize/crop geometry and nearest
    mask sampling. It never writes an image or annotation.
    """
    image = _safe_file(root, pair["image_path"])
    mask = _safe_file(root, pair["mask_path"])
    require(image.stem + "_mask" == mask.stem, "wrong annotation file")
    img_info = decode_png(image, pixel_counts=False)
    mask_info = decode_png(mask, pixel_counts=True, return_pixels=True)
    require((img_info["width"], img_info["height"], img_info["color_type"]) == (512, 512, 2),
            "wrong RGB source")
    require((mask_info["width"], mask_info["height"], mask_info["color_type"]) == (512, 512, 0),
            "wrong binary source")
    original = mask_info["pixels"] if label_bytes is None else label_bytes
    require(len(original) == 512 * 512 and set(original) <= {0, 255},
            "invalid discrete mask labels")
    require(LEFT + crop_shift_x >= 0 and TOP + crop_shift_y >= 0
            and LEFT + crop_shift_x + CROP <= RESIZE
            and TOP + crop_shift_y + CROP <= RESIZE,
            "crop geometry out of resized bounds")

    # Rust imageops::FilterType::Nearest samples from source pixel centers:
    # output coordinate u corresponds to source floor((u+.5)*512/592).
    lut = [min(511, int((i + 0.5) * WIDTH / RESIZE)) for i in range(RESIZE)]
    resized_white = sum(original[sy * WIDTH + sx] == 255
                        for sy in lut for sx in lut)
    patch_pixels: list[int] = [0] * (GRID * GRID)
    cropped_white = 0
    for row in range(CROP):
        sy = lut[TOP + crop_shift_y + row]
        off = sy * WIDTH
        for col in range(CROP):
            sx = lut[LEFT + crop_shift_x + col]
            white = original[off + sx] == 255
            if white:
                patch_pixels[(row // PATCH) * GRID + (col // PATCH)] += 1
                cropped_white += 1
    require(sum(patch_pixels) == cropped_white, "patch grid is not conservative")
    fractions = [n / (PATCH * PATCH) for n in patch_pixels]
    require(len(fractions) == 1369 and all(0 <= x <= 1 for x in fractions),
            "patch grid geometry invalid")
    scale = RESIZE / WIDTH
    matrix = [[scale, 0.0, (scale - 1.0) / 2 - LEFT - crop_shift_x],
              [0.0, scale, (scale - 1.0) / 2 - TOP - crop_shift_y]]
    return {
        "source_white_pixels": original.count(255),
        "resized_white_pixels": resized_white,
        "cropped_white_pixels": cropped_white,
        "retained_white_fraction": cropped_white / resized_white if resized_white else 1.0,
        "lost_white_fraction": 1 - cropped_white / resized_white if resized_white else 0.0,
        "patch_white_fractions": fractions,
        "patch_grid": [GRID, GRID],
        "patch_size": PATCH,
        "crop": {"x": LEFT + crop_shift_x, "y": TOP + crop_shift_y,
                 "size": CROP, "interpolation": "nearest",
                 "rgb_interpolation": "CatmullRom"},
        "source_to_processed_matrix": matrix,
        "wsi_coordinates": None,
        "micrometers_per_pixel": None,
    }


def compare_spatial(expected: dict, actual: dict, *, atol: float = 0.0) -> None:
    require(expected["patch_grid"] == actual["patch_grid"], "patch grid mismatch")
    require(expected["crop"] == actual["crop"], "misaligned crop geometry")
    require(expected["source_to_processed_matrix"] == actual["source_to_processed_matrix"],
            "image-mask affine transform mismatch")
    a, b = expected["patch_white_fractions"], actual["patch_white_fractions"]
    require(len(a) == len(b) == 1369, "CLS included in spatial grid or missing patches")
    require(all(math.isfinite(x) and math.isfinite(y) and abs(x-y) <= atol
                for x, y in zip(a,b)), "swapped/shifted patch or wrong mask")
    require(abs(expected["retained_white_fraction"] - actual["retained_white_fraction"]) <= atol,
            "annotation coverage changed")
