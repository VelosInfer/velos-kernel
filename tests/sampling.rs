//! Sampling integration tests through Executor, using real backend allocations.
//! CPU always runs. `--features flashinfer` additionally runs identical semantic
//! checks on CUDA when available; stochastic outputs are checked by distribution,
//! not CPU/GPU token identity.
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::sampling::*;
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::{DType, DeviceContext, Executor, KernelBackend, KernelError, Result, Workspace};
use std::{cell::RefCell, marker::PhantomData, sync::Arc};

struct Harness {
    ctx: Arc<dyn DeviceContext>,
    exec: Executor,
    allocations: RefCell<Vec<Allocation>>,
}
impl Harness {
    fn new(ctx: Arc<dyn DeviceContext>) -> Self {
        Self {
            exec: Executor::new(ctx.clone(), ctx.default_stream().clone()),
            ctx,
            allocations: RefCell::new(vec![]),
        }
    }
    fn alloc(&self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self
            .ctx
            .allocator()
            .allocate(bytes.max(1), 256, kind)
            .unwrap();
        let p = a.ptr;
        self.allocations.borrow_mut().push(a);
        p
    }
    fn upload<T: Copy>(&self, x: &[T]) -> DevicePtr {
        let bytes = std::mem::size_of_val(x);
        let host = self.alloc(bytes, MemoryKind::HostPinned);
        // SAFETY: pinned allocation has exactly the required size/alignment.
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), host.base as *mut T, x.len());
        }
        let dev = self.alloc(bytes, MemoryKind::Device);
        self.ctx
            .default_stream()
            .copy_h2d(dev, host, bytes)
            .unwrap();
        dev
    }
    fn read<T: Copy>(&self, p: DevicePtr, n: usize) -> Vec<T> {
        let bytes = n * size_of::<T>();
        let host = self.alloc(bytes, MemoryKind::HostPinned);
        self.ctx.default_stream().copy_d2h(host, p, bytes).unwrap();
        self.ctx.default_stream().synchronize().unwrap();
        // SAFETY: synchronized copy into live, sized pinned allocation.
        unsafe { std::slice::from_raw_parts(host.base as *const T, n) }.to_vec()
    }
    fn desc(&self, dtype: DType, dims: &[usize]) -> TensorDesc {
        let mut shape = Shape {
            rank: dims.len() as u8,
            dims: [0; MAX_RANK],
        };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc {
            dtype,
            shape,
            layout: Layout::Contiguous,
        }
    }
    fn tensor<T: Copy>(&self, x: &[T], dtype: DType, dims: &[usize]) -> TensorRef<'_> {
        TensorRef {
            ptr: self.upload(x),
            desc: self.desc(dtype, dims),
            device: self.ctx.device(),
            lifetime: PhantomData,
        }
    }
    fn output(&self, dtype: DType, dims: &[usize]) -> TensorMut<'_> {
        TensorMut {
            ptr: self.alloc(
                dims.iter().product::<usize>() * dtype.size_bytes(),
                MemoryKind::Device,
            ),
            desc: self.desc(dtype, dims),
            device: self.ctx.device(),
            lifetime: PhantomData,
        }
    }
    fn workspace(&self, op: SamplingOp, rows: usize, vocab: usize) -> Workspace<'_> {
        let size = self.exec.sampling_workspace_size(op, rows, vocab).unwrap();
        Workspace {
            ptr: self.alloc(size, MemoryKind::Device),
            size,
            lifetime: PhantomData,
        }
    }
    /// The first `n` intermediate matrices of a combined kernel.
    fn temps(&self, n: usize, rows: usize, vocab: usize) -> SamplingTemps<'_> {
        let matrix = || self.output(DType::F32, &[rows, vocab]);
        SamplingTemps {
            first: (n > 0).then(matrix),
            second: (n > 1).then(matrix),
        }
    }
    fn transform(&self, t: SamplingTransform<'_>, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let vocab = x.len() / rows;
        let input = self.tensor(x, DType::F32, &[rows, vocab]);
        let out = self.output(DType::F32, &[rows, vocab]);
        let ptr = out.ptr;
        let a = SamplingTransformArgs {
            input,
            out,
            transform: t,
            deterministic: true,
        };
        let ws = self.workspace(a.op(), rows, vocab);
        self.exec.sampling_transform(a, ws)?;
        Ok(self.read(ptr, x.len()))
    }
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        source: SamplingInput,
        filter: SamplingFilter<'_>,
        x: &[f32],
        rows: usize,
        n: usize,
        indices: Option<&[i32]>,
        rng: SamplingRng<'_>,
    ) -> Result<Vec<i32>> {
        let vocab = x.len() / rows;
        let input = self.tensor(x, DType::F32, &[rows, vocab]);
        let out = self.output(DType::I32, &[n]);
        let ptr = out.ptr;
        let valid = self.output(DType::Bool, &[n]);
        let vp = valid.ptr;
        let indices = indices.map(|v| self.tensor(v, DType::I32, &[v.len()]));
        let mut a = SamplingArgs {
            input,
            out,
            valid,
            source,
            filter,
            indices,
            temps: SamplingTemps::default(),
            rng,
            deterministic: true,
        };
        a.temps = self.temps(a.temp_matrices()?, rows, vocab);
        let ws = self.workspace(a.op()?, rows, vocab);
        self.exec.sample(a, ws)?;
        assert!(self.read::<u8>(vp, n).iter().all(|v| *v == 1));
        Ok(self.read(ptr, n))
    }
}
impl Drop for Harness {
    fn drop(&mut self) {
        self.ctx.default_stream().synchronize().unwrap();
        for a in self.allocations.get_mut().drain(..) {
            // SAFETY: allocations owned here; no pending work.
            unsafe {
                self.ctx.allocator().deallocate(a).unwrap();
            }
        }
    }
}
fn backends(mut test: impl FnMut(&Harness)) {
    let b = hal_api_cpu::CpuBackend;
    test(&Harness::new(b.open(b.devices().unwrap()[0]).unwrap()));
    #[cfg(feature = "flashinfer")]
    {
        let b = hal_api_cuda::CudaBackend;
        if let Ok(devices) = b.devices() {
            for d in devices {
                test(&Harness::new(b.open(d).unwrap()));
            }
        }
    }
}
fn near(actual: &[f32], expected: &[f32]) {
    for (a, b) in actual.iter().zip(expected) {
        assert!(a == b || (a - b).abs() < 2e-5, "{actual:?} != {expected:?}");
    }
}
/// Every FlashInfer-native (source, filter) combination.
fn combinations<'a>(
    k: SamplingParam<'a, i32>,
    p: SamplingParam<'a, f32>,
    m: SamplingParam<'a, f32>,
    order: FilterApplyOrder,
) -> [(SamplingInput, SamplingFilter<'a>); 7] {
    use SamplingFilter as F;
    use SamplingInput::{Logits, Probs};
    let both = F::TopKTopP {
        top_k: k,
        top_p: p,
        order,
    };
    [
        (Probs, F::None),
        (Logits, F::None),
        (Probs, F::TopK(k)),
        (Probs, F::TopP(p)),
        (Probs, F::MinP(m)),
        (Probs, both),
        (Logits, both),
    ]
}
#[test]
fn transforms_temperature_ties_and_boundaries() {
    backends(|h| {
        let temperature = SamplingParam::Tensor(h.tensor(&[1f32, 2.0], DType::F32, &[2]));
        let log2 = 2f32.ln();
        near(
            &h.transform(
                SamplingTransform::Softmax { temperature },
                &[0., log2, 0., 2. * log2],
                2,
            )
            .unwrap(),
            &[1. / 3., 2. / 3., 1. / 3., 2. / 3.],
        );
        let top_k = SamplingParam::Scalar(2);
        near(
            &h.transform(
                SamplingTransform::TopKRenormProbs { top_k },
                &[0.4, 0.25, 0.25, 0.1],
                1,
            )
            .unwrap(),
            &[4. / 9., 2.5 / 9., 2.5 / 9., 0.],
        );
        near(
            &h.transform(
                SamplingTransform::TopKMaskLogits { top_k },
                &[3., 2., 2., -1.],
                1,
            )
            .unwrap(),
            &[3., 2., 2., f32::NEG_INFINITY],
        );
        let renorm = |p| SamplingTransform::TopPRenormProbs {
            top_p: SamplingParam::Scalar(p),
        };
        near(
            &h.transform(renorm(0.6), &[0.4, 0.25, 0.25, 0.1], 1)
                .unwrap(),
            &[4. / 9., 2.5 / 9., 2.5 / 9., 0.],
        );
        near(
            &h.transform(renorm(1.0), &[0.4, 0.25, 0.25, 0.1], 1)
                .unwrap(),
            &[0.4, 0.25, 0.25, 0.1],
        );
    });
}
#[test]
fn every_sampling_combination_selects_unique_supported_token() {
    backends(|h| {
        let (k, p, m) = (
            SamplingParam::Scalar(1),
            SamplingParam::Scalar(0.1),
            SamplingParam::Scalar(1.0),
        );
        for order in [FilterApplyOrder::Joint, FilterApplyOrder::TopKFirst] {
            for (source, filter) in combinations(k, p, m, order) {
                let x = match source {
                    SamplingInput::Logits => vec![f32::NEG_INFINITY, 0., f32::NEG_INFINITY],
                    SamplingInput::Probs => vec![0., 1., 0.],
                };
                assert_eq!(
                    h.sample(
                        source,
                        filter,
                        &x,
                        1,
                        4,
                        Some(&[0, 0, 0, 0]),
                        SamplingRng::default()
                    )
                    .unwrap(),
                    vec![1; 4]
                );
            }
        }
    });
}
#[test]
fn indexed_sampling_and_per_output_thresholds() {
    backends(|h| {
        let top_k = SamplingParam::Tensor(h.tensor(&[1i32, 1, 1], DType::I32, &[3]));
        assert_eq!(
            h.sample(
                SamplingInput::Probs,
                SamplingFilter::TopK(top_k),
                &[0.9, 0.1, 0.2, 0.8],
                2,
                3,
                Some(&[1, 0, 1]),
                SamplingRng::default()
            )
            .unwrap(),
            vec![1, 0, 1]
        );
        let filter = SamplingFilter::TopKTopP {
            top_k: SamplingParam::Tensor(h.tensor(&[1i32, 1], DType::I32, &[2])),
            top_p: SamplingParam::Tensor(h.tensor(&[0.5f32, 0.8, 1.0], DType::F32, &[3])),
            order: FilterApplyOrder::TopKFirst,
        };
        assert_eq!(
            h.sample(
                SamplingInput::Probs,
                filter,
                &[0.9, 0.1, 0.2, 0.8],
                2,
                3,
                Some(&[1, 0, 1]),
                SamplingRng::default()
            )
            .unwrap(),
            vec![1, 0, 1]
        );
    });
}
#[test]
fn distributions_reproducibility_and_filter_order() {
    backends(|h| {
        let n = 12000;
        let indices = vec![0; n];
        let rng = SamplingRng {
            seed: SamplingParam::Scalar(42),
            offset: SamplingParam::Scalar(17),
        };
        let sample = |filter, rng| {
            h.sample(
                SamplingInput::Probs,
                filter,
                &[0.45, 0.3, 0.15, 0.1],
                1,
                n,
                Some(&indices),
                rng,
            )
            .unwrap()
        };
        let a = sample(SamplingFilter::None, rng);
        assert_eq!(a, sample(SamplingFilter::None, rng));
        for (id, p) in [0.45, 0.3, 0.15, 0.1].iter().enumerate() {
            let rate = a.iter().filter(|x| **x == id as i32).count() as f64 / n as f64;
            assert!((rate - p).abs() < 0.025);
        }
        let tensor_rng = SamplingRng {
            seed: SamplingParam::Tensor(h.tensor(&[42u64], DType::U64, &[1])),
            offset: SamplingParam::Tensor(h.tensor(&[17u64], DType::U64, &[1])),
        };
        assert_eq!(a, sample(SamplingFilter::None, tensor_rng));
        assert_ne!(
            a,
            sample(
                SamplingFilter::None,
                SamplingRng {
                    offset: SamplingParam::Scalar(18),
                    ..rng
                }
            )
        );
        let both = |order| SamplingFilter::TopKTopP {
            top_k: SamplingParam::Scalar(2),
            top_p: SamplingParam::Scalar(0.5),
            order,
        };
        let a = sample(both(FilterApplyOrder::TopKFirst), rng);
        assert!(a.iter().all(|x| *x == 0));
        let a = sample(both(FilterApplyOrder::Joint), rng);
        assert!(a.contains(&1));
        assert!(a.iter().all(|x| *x <= 1));
        let a = sample(SamplingFilter::MinP(SamplingParam::Scalar(0.5)), rng);
        assert!(a.contains(&1));
        assert!(a.iter().all(|x| *x <= 1));
    });
}
#[test]
fn metadata_and_scalar_errors_are_reported() {
    backends(|h| {
        assert!(matches!(
            h.transform(
                SamplingTransform::Softmax {
                    temperature: SamplingParam::Scalar(0.0)
                },
                &[1., 2.],
                1
            ),
            Err(KernelError::InvalidArgument { .. })
        ));
        let mask = |top_k| SamplingTransform::TopKMaskLogits { top_k };
        assert!(h
            .transform(mask(SamplingParam::Scalar(3)), &[1., 2.], 1)
            .is_err());
        let wrong_dtype = SamplingParam::Tensor(h.tensor(&[1f32], DType::F32, &[1]));
        assert!(matches!(
            h.transform(mask(wrong_dtype), &[1., 2.], 1),
            Err(KernelError::DTypeMismatch { .. })
        ));
        assert!(h
            .exec
            .sampling_workspace_size(SamplingOp::Softmax, 0, 4)
            .is_err());
        assert!(h
            .exec
            .sampling_workspace_size(SamplingOp::Softmax, usize::MAX, 4)
            .is_err());
        assert!(h
            .sample(
                SamplingInput::Probs,
                SamplingFilter::None,
                &[0.5, 0.5],
                1,
                2,
                None,
                SamplingRng::default()
            )
            .is_err());
    });
}
#[test]
fn large_vocab_workspace_and_tail_paths() {
    backends(|h| {
        let v = 32771;
        let mut x = vec![-20.; v];
        x[3] = 0.;
        x[v - 1] = 2.;
        let softmax = SamplingTransform::Softmax {
            temperature: SamplingParam::Scalar(1.0),
        };
        let p = h.transform(softmax, &x, 1).unwrap();
        assert!((p.iter().sum::<f32>() - 1.).abs() < 2e-5);
        assert!(p[v - 1] > 0.88);
        let (top_k, top_p) = (SamplingParam::Scalar(1), SamplingParam::Scalar(0.5));
        let q = h
            .transform(SamplingTransform::TopPRenormProbs { top_p }, &p, 1)
            .unwrap();
        assert!(q[v - 1] > 0.999);
        assert!(q[3] == 0.);
        let q = h
            .transform(SamplingTransform::TopKRenormProbs { top_k }, &p, 1)
            .unwrap();
        assert!(q[v - 1] > 0.999);
        assert_eq!(
            h.sample(
                SamplingInput::Logits,
                SamplingFilter::TopKTopP {
                    top_k,
                    top_p,
                    order: FilterApplyOrder::TopKFirst
                },
                &x,
                1,
                1,
                None,
                SamplingRng::default()
            )
            .unwrap(),
            vec![(v - 1) as i32]
        );
    });
}

#[test]
fn metadata_layout_device_and_validity_contract() {
    backends(|h| {
        let input = h.tensor(&[0.5f32, 0.5], DType::F32, &[1, 2]);
        let ws = h.workspace(SamplingOp::SamplingFromProbs, 1, 2);
        let args = |source, filter, valid_dtype| SamplingArgs {
            input,
            out: h.output(DType::I32, &[1]),
            valid: h.output(valid_dtype, &[1]),
            source,
            filter,
            indices: None,
            temps: SamplingTemps::default(),
            rng: SamplingRng::default(),
            deterministic: true,
        };
        let probs = SamplingInput::Probs;
        assert!(matches!(
            h.exec
                .sample(args(probs, SamplingFilter::None, DType::I32), ws),
            Err(KernelError::DTypeMismatch { .. })
        ));
        // Logits support only None and TopKTopP; the rest have no FlashInfer kernel.
        let k = SamplingParam::Scalar(1);
        let p = SamplingParam::Scalar(0.5);
        for filter in [
            SamplingFilter::TopK(k),
            SamplingFilter::TopP(p),
            SamplingFilter::MinP(p),
        ] {
            assert!(matches!(
                h.exec
                    .sample(args(SamplingInput::Logits, filter, DType::Bool), ws),
                Err(KernelError::UnsupportedConfig { .. })
            ));
        }
        let softmax = SamplingTransform::Softmax {
            temperature: SamplingParam::Scalar(1.0),
        };
        let mut out = h.output(DType::F32, &[1, 2]);
        out.device.index += 1;
        let args = SamplingTransformArgs {
            input,
            out,
            transform: softmax,
            deterministic: true,
        };
        assert!(matches!(
            h.exec.sampling_transform(args, ws),
            Err(KernelError::DeviceMismatch { .. })
        ));
        let mut bad = input;
        bad.desc = bad.desc.as_strided(&[1, 2], &[2, 0]);
        let args = SamplingTransformArgs {
            input: bad,
            out: h.output(DType::F32, &[1, 2]),
            transform: softmax,
            deterministic: true,
        };
        assert!(matches!(
            h.exec.sampling_transform(args, ws),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    });
}

/// The combined kernels take the matrices between their stages as operands: how
/// many each needs is checked, in order, and so is each one's shape.
#[test]
fn combined_kernels_take_their_temporaries_as_operands() {
    use FilterApplyOrder::{Joint, TopKFirst};
    use SamplingInput::{Logits, Probs};
    backends(|h| {
        let (rows, vocab) = (2, 4);
        // Valid both as logits and as probabilities.
        let x = [0.1f32, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1];
        let input = h.tensor(&x, DType::F32, &[rows, vocab]);
        let both = |order| SamplingFilter::TopKTopP {
            top_k: SamplingParam::Scalar(2),
            top_p: SamplingParam::Scalar(0.9),
            order,
        };
        // One launch with the given intermediate matrices (`None`: absent).
        let launch = |source, filter, temps: [Option<&[usize]>; 2]| {
            let matrix = |dims: &[usize]| h.output(DType::F32, dims);
            let args = SamplingArgs {
                input,
                out: h.output(DType::I32, &[rows]),
                valid: h.output(DType::Bool, &[rows]),
                source,
                filter,
                indices: None,
                temps: SamplingTemps {
                    first: temps[0].map(matrix),
                    second: temps[1].map(matrix),
                },
                rng: SamplingRng::default(),
                deterministic: true,
            };
            let ws = h.workspace(args.op().unwrap(), rows, vocab);
            h.exec.sample(args, ws)
        };
        let full: &[usize] = &[rows, vocab];
        let narrow: &[usize] = &[1, vocab];
        for (source, order, need) in [
            (Logits, TopKFirst, 2),
            (Logits, Joint, 1),
            (Probs, TopKFirst, 1),
            (Probs, Joint, 0),
        ] {
            for have in 0..=2 {
                let temps = [(have > 0).then_some(full), (have > 1).then_some(full)];
                let result = launch(source, both(order), temps);
                if have == need {
                    assert!(result.is_ok(), "{source:?} {order:?} with {have} matrices");
                } else {
                    assert!(
                        matches!(result, Err(KernelError::InvalidArgument { .. })),
                        "{source:?} {order:?} needs {need}, given {have}"
                    );
                }
            }
            // The second matrix without the first is not a prefix.
            let result = launch(source, both(order), [None, Some(full)]);
            assert!(matches!(result, Err(KernelError::InvalidArgument { .. })));
            if need > 0 {
                // Right count, wrong shape.
                let temps = [Some(narrow), (need > 1).then_some(full)];
                let result = launch(source, both(order), temps);
                assert!(matches!(result, Err(KernelError::ShapeMismatch { .. })));
            }
        }
        // The kernels without intermediates take none.
        assert!(launch(Probs, SamplingFilter::None, [None, None]).is_ok());
        let result = launch(Probs, SamplingFilter::None, [Some(full), None]);
        assert!(matches!(result, Err(KernelError::InvalidArgument { .. })));
    });
}

#[cfg(feature = "flashinfer")]
#[test]
fn cuda_matches_cpu_transforms_and_sampling_distributions() {
    let gpu = hal_api_cuda::CudaBackend;
    let devices = gpu.devices().expect("CUDA device discovery failed");
    if devices.is_empty() {
        eprintln!("skipping CPU/CUDA comparison: no CUDA device");
        return;
    }
    let cpu = hal_api_cpu::CpuBackend;
    let reference = Harness::new(cpu.open(cpu.devices().unwrap()[0]).unwrap());
    for d in devices {
        eprintln!("comparing sampling CPU/CUDA on {d:?}");
        let actual = Harness::new(gpu.open(d).unwrap());
        let (k, p, m) = (
            SamplingParam::Scalar(3),
            SamplingParam::Scalar(0.8),
            SamplingParam::Scalar(0.4),
        );
        let softmax = SamplingTransform::Softmax {
            temperature: SamplingParam::Scalar(1.0),
        };
        for vocab in [257, 32771] {
            let logits: Vec<f32> = (0..2 * vocab)
                .map(|i| ((i * 17 % 101) as f32 - 50.) / 10.)
                .collect();
            let probs = reference.transform(softmax, &logits, 2).unwrap();
            for (t, input) in [
                (softmax, &logits),
                (SamplingTransform::TopKMaskLogits { top_k: k }, &logits),
                (SamplingTransform::TopKRenormProbs { top_k: k }, &probs),
                (SamplingTransform::TopPRenormProbs { top_p: p }, &probs),
            ] {
                near(
                    &actual.transform(t, input, 2).unwrap(),
                    &reference.transform(t, input, 2).unwrap(),
                );
            }
        }
        // CPU and CUDA use different RNG algorithms: compare frequencies,
        // not individual tokens, including both combined-filter orders.
        let n = 12000;
        let indices = vec![0; n];
        let probabilities = [0.45f32, 0.3, 0.15, 0.1];
        let logits = probabilities.map(f32::ln);
        for order in [FilterApplyOrder::Joint, FilterApplyOrder::TopKFirst] {
            for (source, filter) in combinations(k, p, m, order) {
                let input = match source {
                    SamplingInput::Logits => &logits,
                    SamplingInput::Probs => &probabilities,
                };
                let sample = |h: &Harness| {
                    h.sample(
                        source,
                        filter,
                        input,
                        1,
                        n,
                        Some(&indices),
                        SamplingRng::default(),
                    )
                    .unwrap()
                };
                let expected = sample(&reference);
                let observed = sample(&actual);
                assert!(observed.iter().all(|&token| (0..4).contains(&token)));
                for token in 0..4 {
                    let count = |xs: &[i32]| xs.iter().filter(|&&x| x == token).count();
                    let difference = count(&expected).abs_diff(count(&observed)) as f64 / n as f64;
                    assert!(
                        difference < 0.03,
                        "{source:?}, {filter:?}, token {token}: frequency difference {difference}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "flashinfer")]
#[test]
fn cuda_workspace_rejection_and_graph_replay_rng() {
    let b = hal_api_cuda::CudaBackend;
    let Ok(devices) = b.devices() else { return };
    for d in devices {
        let h = Harness::new(b.open(d).unwrap());
        let n = 256;
        let vocab = 65539;
        let mut probabilities = vec![0.0f32; vocab];
        probabilities[..4].copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
        let input = h.tensor(&probabilities, DType::F32, &[1, vocab]);
        let out = h.output(DType::I32, &[n]);
        let output_ptr = out.ptr;
        let output_desc = out.desc;
        let valid = h.output(DType::Bool, &[n]);
        let valid_ptr = valid.ptr;
        let valid_desc = valid.desc;
        let indices = h.tensor(&vec![0i32; n], DType::I32, &[n]);
        let offset = h.tensor(&[17u64], DType::U64, &[1]);
        let filter = SamplingFilter::TopKTopP {
            top_k: SamplingParam::Scalar(3),
            top_p: SamplingParam::Scalar(0.95),
            order: FilterApplyOrder::TopKFirst,
        };
        let rng = SamplingRng {
            seed: SamplingParam::Scalar(42),
            offset: SamplingParam::Tensor(offset),
        };
        // Top-k-first on probabilities takes one `[rows, vocab]` matrix.
        let temp = h.output(DType::F32, &[1, vocab]);
        let (temp_ptr, temp_desc) = (temp.ptr, temp.desc);
        let args = || SamplingArgs {
            input,
            out: TensorMut {
                ptr: output_ptr,
                desc: output_desc,
                device: d,
                lifetime: PhantomData,
            },
            valid: TensorMut {
                ptr: valid_ptr,
                desc: valid_desc,
                device: d,
                lifetime: PhantomData,
            },
            source: SamplingInput::Probs,
            filter,
            indices: Some(indices),
            temps: SamplingTemps {
                first: Some(TensorMut {
                    ptr: temp_ptr,
                    desc: temp_desc,
                    device: d,
                    lifetime: PhantomData,
                }),
                second: None,
            },
            rng,
            deterministic: true,
        };
        let ws = h.workspace(SamplingOp::TopKTopPSamplingFromProbs, 1, vocab);
        let empty = Workspace { size: 0, ..ws };
        assert!(matches!(
            h.exec.sample(args(), empty),
            Err(KernelError::WorkspaceTooSmall { .. })
        ));
        // Warm up lazy CUDA setup before capture. Replays reuse exactly the
        // same workspace, so this also tests clearing radix synchronization state.
        h.exec.sample(args(), ws).unwrap();
        let eager = h.read::<i32>(output_ptr, n);
        // TODO: enable graph replay/RNG checks once the CUDA backend implements
        // GraphCapture. Keep workspace rejection and eager sampling covered now.
        let Some(capture) = h.ctx.graph_capture() else {
            eprintln!("skipping graph replay/RNG checks: CUDA GraphCapture is not implemented");
            continue;
        };
        let stream = &**h.ctx.default_stream();
        capture.begin_capture(stream).unwrap();
        if let Err(e) = h.exec.sample(args(), ws) {
            capture.abort_capture(stream).unwrap();
            panic!("sampling capture failed: {e}");
        }
        let graph = capture.end_capture(stream).unwrap();
        graph.launch(stream).unwrap();
        assert_eq!(eager, h.read::<i32>(output_ptr, n));
        graph.launch(stream).unwrap();
        assert_eq!(eager, h.read::<i32>(output_ptr, n));
        let stage = h.alloc(8, MemoryKind::HostPinned);
        // SAFETY: live 8-byte pinned allocation, aligned to 256 bytes.
        unsafe {
            *(stage.base as *mut u64) = 18;
        }
        stream.copy_h2d(offset.ptr, stage, 8).unwrap();
        graph.launch(stream).unwrap();
        assert_ne!(eager, h.read::<i32>(output_ptr, n));
    }
}

/// Greedy via `sample(Logits, TopKTopP{k=1, p=1})` against a host argmax. Top-k
/// retains every tie at the kth value, so a row with tied maxima draws among
/// them; only a unique maximum is a deterministic argmax.
#[test]
fn top_k_one_matches_host_argmax_except_among_ties() {
    const VOCAB: usize = 5000;
    let mut x: Vec<f32> = (0..3 * VOCAB).map(|i| ((i * 7919) % 1013) as f32 * 0.01).collect();
    x[VOCAB / 2] = 50.0; // row 0: unique maximum
    for &j in &[17, 900, 4000] {
        x[VOCAB + j] = 60.0; // row 1: three-way tie
    }
    for &j in &[0, VOCAB - 1] {
        x[2 * VOCAB + j] = 70.0; // row 2: tie at both ends
    }
    let ties: [&[i32]; 3] = [&[2500], &[17, 900, 4000], &[0, VOCAB as i32 - 1]];
    backends(|h| {
        let mut seen = vec![std::collections::BTreeSet::new(); 3];
        for seed in 0..64u64 {
            let got = h
                .sample(
                    SamplingInput::Logits,
                    SamplingFilter::TopKTopP {
                        top_k: SamplingParam::Scalar(1),
                        top_p: SamplingParam::Scalar(1.0),
                        order: FilterApplyOrder::TopKFirst,
                    },
                    &x,
                    3,
                    3,
                    None,
                    SamplingRng { seed: SamplingParam::Scalar(seed), offset: SamplingParam::Scalar(0) },
                )
                .unwrap();
            for (r, &id) in got.iter().enumerate() {
                assert!(ties[r].contains(&id), "row {r}: {id} is not a maximum");
                seen[r].insert(id);
            }
        }
        eprintln!("ids drawn per row over 64 seeds: {seen:?}");
        assert_eq!(seen[0].len(), 1, "a unique maximum is deterministic");
    });
}
