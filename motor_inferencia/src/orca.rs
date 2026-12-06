//! Phase 2 ORCA geometry contract. This is NOT a segmentation algorithm.
//! The image uses the existing V0 CatmullRom preprocessing; annotation masks
//! use nearest-neighbor only and are never interpreted as clinical predictions.
use crate::preprocess::{self, INPUT_SIZE, RESIZE_SHORTEST};
use anyhow::{Result, ensure};
use image::{DynamicImage, GrayImage, imageops};

pub const ORCA_SOURCE_SIZE: u32 = 512;
pub const ORCA_PATCH: usize = 14;
pub const ORCA_GRID: usize = 37;

#[derive(Debug, Clone)]
pub struct MaskSpatialCoverage {
    pub source_foreground_pixels: usize,
    pub resized_foreground_pixels: usize,
    pub cropped_foreground_pixels: usize,
    pub retained_fraction: f64,
    /// Row-major patch fractions of the provided annotation; CLS excluded.
    pub per_patch_foreground: Vec<f64>,
    /// Original image coordinates, not WSI/world coordinates.
    pub source_to_processed: [f64; 6],
    pub crop_left: u32,
    pub crop_top: u32,
}

pub fn analyze_orca_pair(image: &DynamicImage, mask: &GrayImage) -> Result<MaskSpatialCoverage> {
    ensure!(
        image.width() == ORCA_SOURCE_SIZE && image.height() == ORCA_SOURCE_SIZE,
        "ORCA RGB image must be 512x512"
    );
    ensure!(
        mask.width() == image.width() && mask.height() == image.height(),
        "image and mask dimensions differ"
    );
    ensure!(
        mask.pixels().all(|p| p[0] == 0 || p[0] == 255),
        "ORCA mask must contain only class intensities 0 and 255"
    );
    let image_tensor = preprocess::preprocess(image)?;
    let geo = &image_tensor.geometry;
    ensure!(
        geo.resized_width == RESIZE_SHORTEST && geo.resized_height == RESIZE_SHORTEST,
        "unexpected V0 resize dimensions"
    );
    ensure!(
        geo.output_size == INPUT_SIZE && INPUT_SIZE as usize == ORCA_PATCH * ORCA_GRID,
        "unexpected V0 patch grid"
    );
    // For ORCA input this maps 512->592 with left/top=37. RGB uses the
    // actual V0 preprocessing above (CatmullRom), not an approximation.
    let resized_mask = imageops::resize(
        mask,
        geo.resized_width,
        geo.resized_height,
        imageops::FilterType::Nearest,
    );
    let cropped_mask = imageops::crop_imm(
        &resized_mask,
        geo.crop_left,
        geo.crop_top,
        INPUT_SIZE,
        INPUT_SIZE,
    )
    .to_image();
    ensure!(
        cropped_mask.pixels().all(|p| p[0] == 0 || p[0] == 255),
        "nearest-neighbor mask interpolation changed label values"
    );
    let src_white = mask.pixels().filter(|p| p[0] == 255).count();
    let resized_white = resized_mask.pixels().filter(|p| p[0] == 255).count();
    let crop_white = cropped_mask.pixels().filter(|p| p[0] == 255).count();
    let mut fractions = Vec::with_capacity(ORCA_GRID * ORCA_GRID);
    for row in 0..ORCA_GRID {
        for col in 0..ORCA_GRID {
            let mut white = 0usize;
            for y in (row * ORCA_PATCH)..((row + 1) * ORCA_PATCH) {
                for x in (col * ORCA_PATCH)..((col + 1) * ORCA_PATCH) {
                    white += usize::from(cropped_mask.get_pixel(x as u32, y as u32)[0] == 255);
                }
            }
            fractions.push(white as f64 / (ORCA_PATCH * ORCA_PATCH) as f64);
        }
    }
    ensure!(
        (fractions.iter().sum::<f64>() * (ORCA_PATCH * ORCA_PATCH) as f64 - crop_white as f64)
            .abs()
            < 1e-6,
        "patch coverage does not preserve white-pixel count"
    );
    let sx = geo.resized_width as f64 / geo.original_width as f64;
    let sy = geo.resized_height as f64 / geo.original_height as f64;
    Ok(MaskSpatialCoverage {
        source_foreground_pixels: src_white,
        resized_foreground_pixels: resized_white,
        cropped_foreground_pixels: crop_white,
        retained_fraction: if resized_white > 0 {
            crop_white as f64 / resized_white as f64
        } else {
            1.0
        },
        per_patch_foreground: fractions,
        source_to_processed: [
            sx,
            0.0,
            -(geo.crop_left as f64) + (sx - 1.0) * 0.5,
            0.0,
            sy,
            -(geo.crop_top as f64) + (sy - 1.0) * 0.5,
        ],
        crop_left: geo.crop_left,
        crop_top: geo.crop_top,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn pair_paths(index: &str) -> (PathBuf, PathBuf) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ORCA_512x512/testing");
        let name = format!("TCGA-CN-4723-01Z-00-DX1.13483e7b-9322-4d39-8cd6-91e898bf2ee9_{index}");
        (
            root.join(format!("tumor/tma/{name}.png")),
            root.join(format!("lesion_annotations/{name}_mask.png")),
        )
    }
    #[test]
    fn actual_orca_pair_is_binary_and_patch_coverage_is_conservative() -> Result<()> {
        let (img, msk) = pair_paths("0");
        let result = analyze_orca_pair(&image::open(img)?, &image::open(msk)?.to_luma8())?;
        assert_eq!(result.per_patch_foreground.len(), 37 * 37);
        assert_eq!((result.crop_left, result.crop_top), (37, 37));
        assert!(result.source_foreground_pixels > 0);
        assert!(result.retained_fraction > 0.0 && result.retained_fraction <= 1.0);
        assert!(
            result
                .per_patch_foreground
                .iter()
                .all(|&x| (0.0..=1.0).contains(&x))
        );
        Ok(())
    }
    #[test]
    fn invalid_mask_label_and_dimensions_are_rejected() -> Result<()> {
        let (img, msk) = pair_paths("0");
        let rgb = image::open(img)?;
        let mut mask = image::open(msk)?.to_luma8();
        mask.get_pixel_mut(0, 0)[0] = 127;
        assert!(analyze_orca_pair(&rgb, &mask).is_err());
        let small = imageops::crop_imm(&mask, 0, 0, 10, 10).to_image();
        assert!(analyze_orca_pair(&rgb, &small).is_err());
        Ok(())
    }
    #[test]
    fn derived_masks_with_distinct_original_cores_change_spatial_coverage() -> Result<()> {
        let (img, mask0) = pair_paths("0");
        let (_, mask1) = pair_paths("1");
        let rgb = image::open(img)?;
        let a = analyze_orca_pair(&rgb, &image::open(mask0)?.to_luma8())?;
        let b = analyze_orca_pair(&rgb, &image::open(mask1)?.to_luma8())?;
        assert_ne!(a.per_patch_foreground, b.per_patch_foreground);
        Ok(())
    }
}
