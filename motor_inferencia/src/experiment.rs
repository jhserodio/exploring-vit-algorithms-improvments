//! Phase 3: model-independent adapter capabilities and operation injection.
//!
//! Research sandbox only. Mock adapters never load a backbone or make
//! clinical predictions. An injected candidate can be compared with the
//! independent CPU reference without silently substituting CPU for CUDA.
use crate::{
    ModelAdapter,
    operation_contract::{DType, Device, Kernel, KernelSpec, Layout, TensorSpec},
    preprocess::ImageTensor,
    spatial::DenseFeatures,
};
use anyhow::{Result, ensure};
use ndarray::{Array2, s};
use std::collections::HashSet;

/// V0 original preprocessing and checkpoint must not be changed by mock runs.
pub const V0_PREPROCESS_REVISION: &str = "dinov2-v0-592-518-catmullrom-mask-nearest-v1";
pub const V0_CHECKPOINT_ID: &str = "facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenOrder {
    ClsRegistersPatches,
    ClsPatchesRegisters,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocessProfile {
    pub revision: &'static str,
    pub resize_shortest: usize,
    pub crop_size: usize,
    pub rgb_filter: &'static str,
    pub mask_filter: &'static str,
    pub normalize_rgb: bool,
}

impl PreprocessProfile {
    pub fn dinov2_v0() -> Self {
        Self {
            revision: V0_PREPROCESS_REVISION,
            resize_shortest: 592,
            crop_size: 518,
            rgb_filter: "CatmullRom",
            mask_filter: "Nearest",
            normalize_rgb: true,
        }
    }
    pub fn mock14() -> Self {
        Self {
            revision: "mock-preprocess-p14-v1",
            resize_shortest: 28,
            crop_size: 28,
            rgb_filter: "CatmullRom",
            mask_filter: "Nearest",
            normalize_rgb: false,
        }
    }
    pub fn mock16() -> Self {
        Self {
            revision: "mock-preprocess-p16-v1",
            resize_shortest: 32,
            crop_size: 32,
            rgb_filter: "CatmullRom",
            mask_filter: "Nearest",
            normalize_rgb: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub model_id: &'static str,
    pub checkpoint_id: &'static str,
    pub preprocessing: PreprocessProfile,
    pub patch_size: usize,
    pub grid_height: usize,
    pub grid_width: usize,
    pub hidden_dim: usize,
    pub has_cls: bool,
    pub register_tokens: usize,
    pub token_order: TokenOrder,
    pub dtype: DType,
    pub layout: Layout,
    /// These are capabilities, not assertions of actual GPU execution.
    pub supported_devices: Vec<Device>,
}

impl ModelCapabilities {
    pub fn dinov2_v0() -> Self {
        Self {
            model_id: "facebook/dinov2-base",
            checkpoint_id: V0_CHECKPOINT_ID,
            preprocessing: PreprocessProfile::dinov2_v0(),
            patch_size: 14,
            grid_height: 37,
            grid_width: 37,
            hidden_dim: 768,
            has_cls: true,
            register_tokens: 0,
            token_order: TokenOrder::ClsRegistersPatches,
            dtype: DType::F32,
            layout: Layout::RowMajor,
            supported_devices: vec![Device::Cpu],
        }
    }

    pub fn patch_count(&self) -> Result<usize> {
        self.grid_height
            .checked_mul(self.grid_width)
            .ok_or_else(|| anyhow::anyhow!("grid overflows usize"))
    }
    pub fn hidden_token_count(&self) -> Result<usize> {
        self.patch_count()?
            .checked_add(self.register_tokens)
            .and_then(|n| n.checked_add(usize::from(self.has_cls)))
            .ok_or_else(|| anyhow::anyhow!("token count overflows usize"))
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.model_id.is_empty() && !self.checkpoint_id.is_empty(),
            "missing model/checkpoint identity"
        );
        ensure!(
            !self.preprocessing.revision.is_empty(),
            "missing preprocess revision"
        );
        ensure!(
            self.preprocessing.crop_size > 0 && self.preprocessing.resize_shortest > 0,
            "invalid preprocessing dimensions"
        );
        ensure!(
            self.patch_size > 0 && self.hidden_dim > 0,
            "invalid patch/hidden dimensions"
        );
        let rows = self.grid_height.checked_mul(self.patch_size);
        let cols = self.grid_width.checked_mul(self.patch_size);
        ensure!(
            rows == Some(self.preprocessing.crop_size)
                && cols == Some(self.preprocessing.crop_size),
            "patch grid does not match preprocessing crop"
        );
        ensure!(self.has_cls, "DenseFeatures requires explicit CLS");
        ensure!(
            self.dtype == DType::F32 && self.layout == Layout::RowMajor,
            "current spatial interface supports FP32 row-major only"
        );
        ensure!(
            self.supported_devices == [Device::Cpu],
            "mock and V0 reference must not claim CUDA support"
        );
        self.hidden_token_count()?;
        Ok(())
    }

    /// Kernel eligibility: compare operator shapes and dtype, NOT model outputs.
    pub fn same_kernel_fixture(&self, other: &Self, kernel: Kernel) -> Result<KernelSpec> {
        self.validate()?;
        other.validate()?;
        ensure!(
            self.patch_count()? == other.patch_count()?
                && self.hidden_dim == other.hidden_dim
                && self.dtype == other.dtype,
            "incompatible kernel fixture dimensions/dtype"
        );
        self.kernel_fixture(kernel)
    }

    /// Spatial outputs have stricter semantics than an identical GEMM input.
    pub fn spatially_compatible(&self, other: &Self) -> Result<()> {
        self.validate()?;
        other.validate()?;
        ensure!(
            self.patch_size == other.patch_size
                && self.preprocessing == other.preprocessing
                && self.grid_height == other.grid_height
                && self.grid_width == other.grid_width
                && self.token_order == other.token_order
                && self.register_tokens == other.register_tokens,
            "incompatible spatial geometry/token ordering"
        );
        Ok(())
    }

    pub fn kernel_fixture(&self, kernel: Kernel) -> Result<KernelSpec> {
        self.validate()?;
        let tokens = self.patch_count()?;
        let hidden = self.hidden_dim;
        let rows = [tokens, hidden];
        let channel = [hidden];
        let second = [hidden, hidden];
        let matrix = |dims: &[usize]| TensorSpec::f32(dims, Device::Cpu);
        let (inputs, output) = match kernel {
            Kernel::ResidualAdd => (vec![matrix(&rows), matrix(&rows)], matrix(&rows)),
            Kernel::Gemm => (vec![matrix(&rows), matrix(&second)], matrix(&rows)),
            Kernel::SoftmaxLast | Kernel::Gelu => (vec![matrix(&rows)], matrix(&rows)),
            Kernel::LayerNorm => (
                vec![matrix(&rows), matrix(&channel), matrix(&channel)],
                matrix(&rows),
            ),
        };
        let spec = KernelSpec {
            kernel,
            inputs,
            output,
        };
        spec.require_device(Device::Cpu)
            .map_err(anyhow::Error::msg)?;
        Ok(spec)
    }
}

/// Strictly strip register tokens and restore canonical [CLS,patches].
pub fn dense_from_raw_tokens(
    hidden: &Array2<f32>,
    caps: &ModelCapabilities,
) -> Result<DenseFeatures> {
    caps.validate()?;
    ensure!(
        hidden.nrows() == caps.hidden_token_count()? && hidden.ncols() == caps.hidden_dim,
        "raw token count or hidden dimension mismatch"
    );
    ensure!(hidden.iter().all(|x| x.is_finite()), "nonfinite raw token");
    let patches = caps.patch_count()?;
    let patch_start = match caps.token_order {
        TokenOrder::ClsRegistersPatches => 1 + caps.register_tokens,
        TokenOrder::ClsPatchesRegisters => 1,
    };
    let mut canonical = Array2::<f32>::zeros((1 + patches, caps.hidden_dim));
    canonical.row_mut(0).assign(&hidden.row(0));
    canonical
        .slice_mut(s![1.., ..])
        .assign(&hidden.slice(s![patch_start..patch_start + patches, ..]));
    DenseFeatures::from_hidden(&canonical, caps.grid_height, caps.grid_width)
}

#[derive(Debug, Clone)]
pub struct MockViT {
    capabilities: ModelCapabilities,
}

impl MockViT {
    pub fn new(capabilities: ModelCapabilities) -> Result<Self> {
        capabilities.validate()?;
        Ok(Self { capabilities })
    }

    pub fn fixture_input(&self) -> ImageTensor {
        let side = self.capabilities.preprocessing.crop_size;
        use crate::preprocess::CropGeometry;
        ImageTensor {
            shape: [1, 3, side, side],
            // Pure numeric fixture; does not synthesize a clinical image.
            values: vec![0.0; 3 * side * side],
            geometry: CropGeometry {
                original_width: side as u32,
                original_height: side as u32,
                resized_width: side as u32,
                resized_height: side as u32,
                crop_left: 0,
                crop_top: 0,
                output_size: side as u32,
            },
        }
    }

    /// The mock is a deterministic feature fixture, not a learned forward.
    pub fn raw_tokens_fixture(&self) -> Result<Array2<f32>> {
        let c = &self.capabilities;
        let count = c.hidden_token_count()?;
        let mut tokens = Array2::<f32>::zeros((count, c.hidden_dim));
        for channel in 0..c.hidden_dim {
            tokens[(0, channel)] = 1000.0 + channel as f32;
        }
        for register in 0..c.register_tokens {
            let row = match c.token_order {
                TokenOrder::ClsRegistersPatches => 1 + register,
                TokenOrder::ClsPatchesRegisters => 1 + c.patch_count()? + register,
            };
            for channel in 0..c.hidden_dim {
                tokens[(row, channel)] = -1000.0 - register as f32 * 10.0 - channel as f32;
            }
        }
        let patch_start = match c.token_order {
            TokenOrder::ClsRegistersPatches => 1 + c.register_tokens,
            TokenOrder::ClsPatchesRegisters => 1,
        };
        for patch in 0..c.patch_count()? {
            for channel in 0..c.hidden_dim {
                tokens[(patch_start + patch, channel)] =
                    10.0 + patch as f32 * 10.0 + channel as f32;
            }
        }
        Ok(tokens)
    }
}

impl ModelAdapter for MockViT {
    fn model_id(&self) -> &'static str {
        self.capabilities.model_id
    }
    fn capabilities(&self) -> ModelCapabilities {
        self.capabilities.clone()
    }
    fn forward_features(&self, input: &ImageTensor) -> Result<DenseFeatures> {
        let side = self.capabilities.preprocessing.crop_size;
        ensure!(
            input.shape == [1, 3, side, side] && input.values.len() == 3 * side * side,
            "mock input tensor shape does not match its preprocessing profile"
        );
        ensure!(
            input.values.iter().all(|x| x.is_finite()),
            "nonfinite fixture input"
        );
        dense_from_raw_tokens(&self.raw_tokens_fixture()?, &self.capabilities)
    }
}

pub fn mock_adapters() -> Vec<MockViT> {
    let common = ModelCapabilities {
        model_id: "mock-vit-p14-cls-v1",
        checkpoint_id: "mock-checkpoint-none:p14-v1",
        preprocessing: PreprocessProfile::mock14(),
        patch_size: 14,
        grid_height: 2,
        grid_width: 2,
        hidden_dim: 3,
        has_cls: true,
        register_tokens: 0,
        token_order: TokenOrder::ClsRegistersPatches,
        dtype: DType::F32,
        layout: Layout::RowMajor,
        supported_devices: vec![Device::Cpu],
    };
    let with_registers = ModelCapabilities {
        model_id: "mock-vit-p16-registers-v1",
        checkpoint_id: "mock-checkpoint-none:p16-v1",
        preprocessing: PreprocessProfile::mock16(),
        patch_size: 16,
        grid_height: 2,
        grid_width: 2,
        hidden_dim: 3,
        has_cls: true,
        register_tokens: 2,
        token_order: TokenOrder::ClsRegistersPatches,
        dtype: DType::F32,
        layout: Layout::RowMajor,
        supported_devices: vec![Device::Cpu],
    };
    vec![
        MockViT::new(common).expect("valid mock p14"),
        MockViT::new(with_registers).expect("valid mock p16"),
    ]
}

pub fn mock_by_id(model_id: &str) -> Result<MockViT> {
    mock_adapters()
        .into_iter()
        .find(|mock| mock.model_id() == model_id)
        .ok_or_else(|| anyhow::anyhow!("unsupported adapter: {model_id}"))
}

/// Mock injection is an experiment facility, not a research algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Implementation {
    CpuReference,
    CandidateIdentity,
    CandidateCorruptFirst,
    Unsupported,
}

impl Implementation {
    pub fn revision(self) -> &'static str {
        match self {
            Self::CpuReference => "operation-cpu-baseline-v1",
            Self::CandidateIdentity => "mock-candidate-identity-v1",
            Self::CandidateCorruptFirst => "mock-candidate-corrupt-first-v1",
            Self::Unsupported => "unsupported",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OperationSlot {
    pub kernel: Kernel,
    pub implementation: Implementation,
}

#[derive(Debug, Clone)]
pub struct AblationRouter {
    pub ablation_id: String,
    pub slots: Vec<OperationSlot>,
}

#[derive(Debug, Clone)]
pub struct OperationResult {
    pub kernel: Kernel,
    pub ablation_id: String,
    pub baseline_revision: &'static str,
    pub selected_revision: &'static str,
    pub actual_device: Device,
    pub output: Vec<f32>,
    pub max_abs: f64,
    pub relative_l2: f64,
    pub passed: bool,
}

impl AblationRouter {
    pub fn new(ablation_id: &str, slots: Vec<OperationSlot>) -> Result<Self> {
        ensure!(!ablation_id.is_empty(), "ablation id required");
        let mut seen = HashSet::new();
        for slot in &slots {
            ensure!(
                seen.insert(slot.kernel as u8),
                "duplicate operator injection slot"
            );
        }
        Ok(Self {
            ablation_id: ablation_id.to_owned(),
            slots,
        })
    }

    pub fn execute(
        &self,
        spec: &KernelSpec,
        inputs: &[Vec<f32>],
        tolerance: (f64, f64),
    ) -> Result<OperationResult> {
        // An unsupported device/op must fail, never silently become CPU.
        spec.require_device(Device::Cpu)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            spec.output.dtype == DType::F32 && spec.output.layout == Layout::RowMajor,
            "CPU numerical oracle supports FP32 row-major only"
        );
        ensure!(
            tolerance.0.is_finite()
                && tolerance.1.is_finite()
                && tolerance.0 >= 0.0
                && tolerance.1 >= 0.0,
            "invalid ablation tolerance"
        );
        let slot = self
            .slots
            .iter()
            .find(|s| s.kernel == spec.kernel)
            .ok_or_else(|| anyhow::anyhow!("unsupported operation: no explicit injection slot"))?;
        ensure!(
            slot.implementation != Implementation::Unsupported,
            "unsupported operation implementation"
        );
        ensure!(
            spec.inputs.len() == inputs.len(),
            "wrong number of operation inputs"
        );
        for (input, metadata) in inputs.iter().zip(&spec.inputs) {
            ensure!(
                input.len() == metadata.elements().map_err(anyhow::Error::msg)?,
                "operator input length differs from tensor contract"
            );
            ensure!(
                input.iter().all(|x| x.is_finite()),
                "nonfinite operation input"
            );
        }
        let baseline = cpu_reference(spec, inputs)?;
        let mut output = baseline.clone();
        if slot.implementation == Implementation::CandidateCorruptFirst {
            ensure!(!output.is_empty(), "cannot corrupt empty output");
            output[0] += 0.25;
        }
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "nonfinite operation result"
        );
        let max_abs = baseline
            .iter()
            .zip(&output)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0, f64::max);
        let relative_l2 = baseline
            .iter()
            .zip(&output)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            / baseline
                .iter()
                .map(|x| (*x as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
        ensure!(
            max_abs.is_finite() && relative_l2.is_finite(),
            "nonfinite comparison metrics"
        );
        Ok(OperationResult {
            kernel: spec.kernel,
            ablation_id: self.ablation_id.clone(),
            baseline_revision: Implementation::CpuReference.revision(),
            selected_revision: slot.implementation.revision(),
            actual_device: Device::Cpu,
            output,
            max_abs,
            relative_l2,
            passed: max_abs <= tolerance.0 && relative_l2 <= tolerance.1,
        })
    }
}

fn cpu_reference(spec: &KernelSpec, inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
    let output_size = spec.output.elements().map_err(anyhow::Error::msg)?;
    let mut result = vec![0.0; output_size];
    match spec.kernel {
        Kernel::ResidualAdd => {
            for (i, out) in result.iter_mut().enumerate() {
                *out = inputs[0][i] + inputs[1][i];
            }
        }
        Kernel::Gemm => {
            let m = spec.inputs[0].dims[0];
            let k = spec.inputs[0].dims[1];
            let n = spec.inputs[1].dims[1];
            for row in 0..m {
                for col in 0..n {
                    let mut sum = 0.0_f64;
                    for inner in 0..k {
                        sum +=
                            inputs[0][row * k + inner] as f64 * inputs[1][inner * n + col] as f64;
                    }
                    result[row * n + col] = sum as f32;
                }
            }
        }
        Kernel::SoftmaxLast => {
            let n = spec.output.dims[1];
            for (row, dst) in result.chunks_exact_mut(n).enumerate() {
                let source = &inputs[0][row * n..(row + 1) * n];
                let peak = source.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f64;
                for (out, x) in dst.iter_mut().zip(source) {
                    *out = (*x - peak).exp();
                    sum += *out as f64;
                }
                ensure!(sum > 0.0, "invalid softmax denominator");
                for out in dst {
                    *out = (*out as f64 / sum) as f32;
                }
            }
        }
        Kernel::LayerNorm => {
            let n = spec.output.dims[1];
            for (row, dst) in result.chunks_exact_mut(n).enumerate() {
                let source = &inputs[0][row * n..(row + 1) * n];
                let mean = source.iter().map(|x| *x as f64).sum::<f64>() / n as f64;
                let var = source
                    .iter()
                    .map(|x| (*x as f64 - mean).powi(2))
                    .sum::<f64>()
                    / n as f64;
                for (channel, out) in dst.iter_mut().enumerate() {
                    *out = (((source[channel] as f64 - mean) / (var + 1e-6).sqrt())
                        * inputs[1][channel] as f64
                        + inputs[2][channel] as f64) as f32;
                }
            }
        }
        Kernel::Gelu => {
            for (out, x) in result.iter_mut().zip(&inputs[0]) {
                *out = 0.5 * *x * (1.0 + libm::erff(*x / std::f32::consts::SQRT_2));
            }
        }
    }
    ensure!(
        result.iter().all(|x| x.is_finite()),
        "nonfinite CPU reference output"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn residual_data() -> [Vec<f32>; 2] {
        [
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            vec![
                -1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -3.0, 0.0, 3.0, -4.0, 0.0, 4.0,
            ],
        ]
    }

    #[test]
    fn v0_capabilities_are_pinned_and_cpu_only() -> Result<()> {
        let c = ModelCapabilities::dinov2_v0();
        c.validate()?;
        assert_eq!(c.patch_count()?, 1369);
        assert_eq!(c.hidden_token_count()?, 1370);
        assert_eq!(c.preprocessing.revision, V0_PREPROCESS_REVISION);
        assert_eq!(c.checkpoint_id, V0_CHECKPOINT_ID);
        assert_eq!(c.preprocessing.crop_size, 518);
        assert_eq!(c.supported_devices, vec![Device::Cpu]);
        Ok(())
    }

    #[test]
    fn two_registered_mock_adapters_keep_registers_out_of_spatial_map() -> Result<()> {
        let mocks = mock_adapters();
        assert_eq!(mocks.len(), 2);
        for mock in &mocks {
            let caps = mock.capabilities();
            caps.validate()?;
            assert_eq!(caps.hidden_token_count()?, 1 + 4 + caps.register_tokens);
            let output = mock.forward_features(&mock.fixture_input())?;
            assert_eq!(output.hidden_dim, 3);
            assert_eq!(output.grid_height * output.grid_width, 4);
            assert_eq!(output.cls, vec![1000.0, 1001.0, 1002.0]);
            assert_eq!(output.patch_tokens.len(), 12);
            assert_eq!(output.patch_tokens[0], 10.0);
            assert_eq!(output.patch_tokens[9], 40.0);
            assert_eq!(output.cell(1, 1, 0)?, 40.0);
            assert!(output.spatial_map.iter().all(|v| *v > 0.0));
        }
        assert_ne!(
            mocks[0].capabilities().preprocessing,
            mocks[1].capabilities().preprocessing
        );
        Ok(())
    }

    #[test]
    fn both_token_orderings_strip_registers_exactly() -> Result<()> {
        let mock = &mock_adapters()[1];
        let mut caps = mock.capabilities();
        caps.token_order = TokenOrder::ClsPatchesRegisters;
        let other = MockViT::new(caps)?;
        let expected = mock.forward_features(&mock.fixture_input())?;
        let actual = other.forward_features(&other.fixture_input())?;
        assert_eq!(expected.patch_tokens, actual.patch_tokens);
        assert_eq!(expected.cls, actual.cls);
        assert_eq!(expected.spatial_map, actual.spatial_map);
        Ok(())
    }

    #[test]
    fn same_operator_same_fixture_passes_two_distinct_models() -> Result<()> {
        let mocks = mock_adapters();
        let a = mocks[0].capabilities();
        let b = mocks[1].capabilities();
        let spec = a.same_kernel_fixture(&b, Kernel::ResidualAdd)?;
        assert!(a.spatially_compatible(&b).is_err());
        let runner = AblationRouter::new(
            "mock-identity-a-b",
            vec![OperationSlot {
                kernel: Kernel::ResidualAdd,
                implementation: Implementation::CandidateIdentity,
            }],
        )?;
        let x = residual_data();
        let one = runner.execute(&spec, &x, (0.0, 0.0))?;
        let other = runner.execute(&b.kernel_fixture(Kernel::ResidualAdd)?, &x, (0.0, 0.0))?;
        assert!(one.passed && other.passed);
        assert_eq!(one.output, other.output);
        assert_eq!(one.selected_revision, "mock-candidate-identity-v1");
        Ok(())
    }

    #[test]
    fn shape_and_capabilities_incompatibilities_fail_explicitly() -> Result<()> {
        let a = mock_adapters()[0].capabilities();
        let mut wrong = a.clone();
        wrong.hidden_dim = 4;
        assert!(a.same_kernel_fixture(&wrong, Kernel::ResidualAdd).is_err());
        let mut bad_profile = a.clone();
        bad_profile.preprocessing.crop_size = 30;
        assert!(bad_profile.validate().is_err());
        let mut device = a.clone();
        device.supported_devices.push(Device::Cuda);
        assert!(device.validate().is_err());
        let bad_image = ImageTensor {
            shape: [1, 3, 20, 20],
            values: vec![0.0; 1200],
            geometry: mock_adapters()[0].fixture_input().geometry,
        };
        assert!(mock_adapters()[0].forward_features(&bad_image).is_err());
        assert!(mock_by_id("unregistered-backbone").is_err());
        Ok(())
    }

    #[test]
    fn unsupported_slots_duplicate_registry_and_cuda_fallback_rejected() -> Result<()> {
        let spec = mock_adapters()[0]
            .capabilities()
            .kernel_fixture(Kernel::ResidualAdd)?;
        let no_slots = AblationRouter::new("missing", vec![])?;
        assert!(
            no_slots
                .execute(&spec, &residual_data(), (0.0, 0.0))
                .is_err()
        );
        assert!(
            AblationRouter::new(
                "dup",
                vec![
                    OperationSlot {
                        kernel: Kernel::ResidualAdd,
                        implementation: Implementation::CpuReference
                    },
                    OperationSlot {
                        kernel: Kernel::ResidualAdd,
                        implementation: Implementation::CandidateIdentity
                    },
                ]
            )
            .is_err()
        );
        let unsupported = AblationRouter::new(
            "deny",
            vec![OperationSlot {
                kernel: Kernel::ResidualAdd,
                implementation: Implementation::Unsupported,
            }],
        )?;
        assert!(
            unsupported
                .execute(&spec, &residual_data(), (0.0, 0.0))
                .is_err()
        );
        let mut cuda = spec.clone();
        cuda.output.device = Device::Cuda;
        for input in &mut cuda.inputs {
            input.device = Device::Cuda;
        }
        assert!(
            unsupported
                .execute(&cuda, &residual_data(), (0.0, 0.0))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn ablation_detects_intentionally_bad_candidate_and_records_ids() -> Result<()> {
        let spec = mock_adapters()[0]
            .capabilities()
            .kernel_fixture(Kernel::ResidualAdd)?;
        let input = residual_data();
        let runner = AblationRouter::new(
            "bad-vs-good",
            vec![OperationSlot {
                kernel: Kernel::ResidualAdd,
                implementation: Implementation::CandidateCorruptFirst,
            }],
        )?;
        let trial = runner.execute(&spec, &input, (1e-6, 1e-6))?;
        assert!(!trial.passed);
        assert!(trial.max_abs >= 0.24);
        assert_eq!(trial.ablation_id, "bad-vs-good");
        assert_eq!(trial.actual_device, Device::Cpu);
        assert_eq!(trial.selected_revision, "mock-candidate-corrupt-first-v1");
        Ok(())
    }

    #[test]
    fn mathematical_cpu_reference_has_five_kernel_fixtures() -> Result<()> {
        let caps = mock_adapters()[0].capabilities();
        let route = AblationRouter::new(
            "baseline-all",
            [
                Kernel::ResidualAdd,
                Kernel::Gemm,
                Kernel::SoftmaxLast,
                Kernel::LayerNorm,
                Kernel::Gelu,
            ]
            .into_iter()
            .map(|kernel| OperationSlot {
                kernel,
                implementation: Implementation::CpuReference,
            })
            .collect(),
        )?;
        for kernel in [
            Kernel::Gemm,
            Kernel::SoftmaxLast,
            Kernel::LayerNorm,
            Kernel::Gelu,
        ] {
            let spec = caps.kernel_fixture(kernel)?;
            let inputs: Vec<Vec<f32>> = spec
                .inputs
                .iter()
                .map(|spec| vec![1.0; spec.elements().expect("valid dims")])
                .collect();
            let result = route.execute(&spec, &inputs, (0.0, 0.0))?;
            assert!(result.passed);
            assert!(result.output.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }
}
