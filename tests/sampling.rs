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
    fn transform(
        &self,
        op: SamplingOp,
        x: &[f32],
        rows: usize,
        o: SamplingOptions<'_>,
    ) -> Result<Vec<f32>> {
        let vocab = x.len() / rows;
        let input = self.tensor(x, DType::F32, &[rows, vocab]);
        let out = self.output(DType::F32, &[rows, vocab]);
        let ptr = out.ptr;
        let a = SamplingTransformArgs {
            input,
            out,
            opts: o,
        };
        let ws = self.workspace(op, rows, vocab);
        match op {
            SamplingOp::Softmax => self.exec.softmax(a, ws),
            SamplingOp::TopKRenormProbs => self.exec.top_k_renorm_probs(a, ws),
            SamplingOp::TopPRenormProbs => self.exec.top_p_renorm_probs(a, ws),
            SamplingOp::TopKMaskLogits => self.exec.top_k_mask_logits(a, ws),
            _ => panic!("not transform"),
        }?;
        Ok(self.read(ptr, x.len()))
    }
    fn sample(
        &self,
        op: SamplingOp,
        x: &[f32],
        rows: usize,
        n: usize,
        indices: Option<&[i32]>,
        o: SamplingOptions<'_>,
        rng: SamplingRng<'_>,
    ) -> Result<Vec<i32>> {
        let vocab = x.len() / rows;
        let input = self.tensor(x, DType::F32, &[rows, vocab]);
        let out = self.output(DType::I32, &[n]);
        let ptr = out.ptr;
        let valid = (op != SamplingOp::SamplingFromLogits).then(|| self.output(DType::Bool, &[n]));
        let vp = valid.as_ref().map(|t| t.ptr);
        let indices = indices.map(|v| self.tensor(v, DType::I32, &[v.len()]));
        let a = SamplingArgs {
            input,
            out,
            valid,
            indices,
            opts: o,
            rng,
        };
        let ws = self.workspace(op, rows, vocab);
        match op {
            SamplingOp::SamplingFromProbs => self.exec.sampling_from_probs(a, ws),
            SamplingOp::SamplingFromLogits => self.exec.sampling_from_logits(a, ws),
            SamplingOp::TopKSamplingFromProbs => self.exec.top_k_sampling_from_probs(a, ws),
            SamplingOp::TopPSamplingFromProbs => self.exec.top_p_sampling_from_probs(a, ws),
            SamplingOp::MinPSamplingFromProbs => self.exec.min_p_sampling_from_probs(a, ws),
            SamplingOp::TopKTopPSamplingFromProbs => {
                self.exec.top_k_top_p_sampling_from_probs(a, ws)
            }
            SamplingOp::TopKTopPSamplingFromLogits => {
                self.exec.top_k_top_p_sampling_from_logits(a, ws)
            }
            _ => panic!("not sample"),
        }?;
        if let Some(p) = vp {
            assert!(self.read::<u8>(p, n).iter().all(|v| *v == 1));
        }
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
#[test]
fn transforms_temperature_ties_and_boundaries() {
    backends(|h| {
        let mut o = SamplingOptions::default();
        o.temperature = SamplingParam::Tensor(h.tensor(&[1f32, 2.0], DType::F32, &[2]));
        let log2 = 2f32.ln();
        near(
            &h.transform(SamplingOp::Softmax, &[0., log2, 0., 2. * log2], 2, o)
                .unwrap(),
            &[1. / 3., 2. / 3., 1. / 3., 2. / 3.],
        );
        o.top_k = SamplingParam::Scalar(2);
        near(
            &h.transform(SamplingOp::TopKRenormProbs, &[0.4, 0.25, 0.25, 0.1], 1, o)
                .unwrap(),
            &[4. / 9., 2.5 / 9., 2.5 / 9., 0.],
        );
        near(
            &h.transform(SamplingOp::TopKMaskLogits, &[3., 2., 2., -1.], 1, o)
                .unwrap(),
            &[3., 2., 2., f32::NEG_INFINITY],
        );
        o.top_p = SamplingParam::Scalar(0.6);
        near(
            &h.transform(SamplingOp::TopPRenormProbs, &[0.4, 0.25, 0.25, 0.1], 1, o)
                .unwrap(),
            &[4. / 9., 2.5 / 9., 2.5 / 9., 0.],
        );
        o.top_p = SamplingParam::Scalar(1.0);
        near(
            &h.transform(SamplingOp::TopPRenormProbs, &[0.4, 0.25, 0.25, 0.1], 1, o)
                .unwrap(),
            &[0.4, 0.25, 0.25, 0.1],
        );
    });
}
#[test]
fn every_sampling_entry_selects_unique_supported_token() {
    backends(|h| {
        let mut o = SamplingOptions::default();
        o.top_k = SamplingParam::Scalar(1);
        o.top_p = SamplingParam::Scalar(0.1);
        o.min_p = SamplingParam::Scalar(1.0);
        for op in [
            SamplingOp::SamplingFromProbs,
            SamplingOp::SamplingFromLogits,
            SamplingOp::TopKSamplingFromProbs,
            SamplingOp::TopPSamplingFromProbs,
            SamplingOp::MinPSamplingFromProbs,
            SamplingOp::TopKTopPSamplingFromProbs,
            SamplingOp::TopKTopPSamplingFromLogits,
        ] {
            let logits = matches!(
                op,
                SamplingOp::SamplingFromLogits | SamplingOp::TopKTopPSamplingFromLogits
            );
            let x = if logits {
                vec![f32::NEG_INFINITY, 0., f32::NEG_INFINITY]
            } else {
                vec![0., 1., 0.]
            };
            for order in [FilterApplyOrder::Joint, FilterApplyOrder::TopKFirst] {
                o.filter_apply_order = order;
                assert_eq!(
                    h.sample(op, &x, 1, 4, Some(&[0, 0, 0, 0]), o, SamplingRng::default())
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
        let mut o = SamplingOptions::default();
        o.top_k = SamplingParam::Tensor(h.tensor(&[1i32, 1, 1], DType::I32, &[3]));
        assert_eq!(
            h.sample(
                SamplingOp::TopKSamplingFromProbs,
                &[0.9, 0.1, 0.2, 0.8],
                2,
                3,
                Some(&[1, 0, 1]),
                o,
                SamplingRng::default()
            )
            .unwrap(),
            vec![1, 0, 1]
        );
        o.top_k = SamplingParam::Tensor(h.tensor(&[1i32, 1], DType::I32, &[2]));
        o.top_p = SamplingParam::Tensor(h.tensor(&[0.5f32, 0.8, 1.0], DType::F32, &[3]));
        assert_eq!(
            h.sample(
                SamplingOp::TopKTopPSamplingFromProbs,
                &[0.9, 0.1, 0.2, 0.8],
                2,
                3,
                Some(&[1, 0, 1]),
                o,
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
        let mut o = SamplingOptions::default();
        let rng = SamplingRng {
            seed: SamplingParam::Scalar(42),
            offset: SamplingParam::Scalar(17),
        };
        let sample = |op, o, rng| {
            h.sample(op, &[0.45, 0.3, 0.15, 0.1], 1, n, Some(&indices), o, rng)
                .unwrap()
        };
        let a = sample(SamplingOp::SamplingFromProbs, o, rng);
        assert_eq!(a, sample(SamplingOp::SamplingFromProbs, o, rng));
        for (id, p) in [0.45, 0.3, 0.15, 0.1].iter().enumerate() {
            let rate = a.iter().filter(|x| **x == id as i32).count() as f64 / n as f64;
            assert!((rate - p).abs() < 0.025);
        }
        let tensor_rng = SamplingRng {
            seed: SamplingParam::Tensor(h.tensor(&[42u64], DType::U64, &[1])),
            offset: SamplingParam::Tensor(h.tensor(&[17u64], DType::U64, &[1])),
        };
        assert_eq!(a, sample(SamplingOp::SamplingFromProbs, o, tensor_rng));
        assert_ne!(
            a,
            sample(
                SamplingOp::SamplingFromProbs,
                o,
                SamplingRng {
                    offset: SamplingParam::Scalar(18),
                    ..rng
                }
            )
        );
        o.top_k = SamplingParam::Scalar(2);
        o.top_p = SamplingParam::Scalar(0.5);
        let a = sample(SamplingOp::TopKTopPSamplingFromProbs, o, rng);
        assert!(a.iter().all(|x| *x == 0));
        o.filter_apply_order = FilterApplyOrder::Joint;
        let a = sample(SamplingOp::TopKTopPSamplingFromProbs, o, rng);
        assert!(a.contains(&1));
        assert!(a.iter().all(|x| *x <= 1));
        o.min_p = SamplingParam::Scalar(0.5);
        let a = sample(SamplingOp::MinPSamplingFromProbs, o, rng);
        assert!(a.contains(&1));
        assert!(a.iter().all(|x| *x <= 1));
    });
}
#[test]
fn metadata_and_scalar_errors_are_reported() {
    backends(|h| {
        let mut o = SamplingOptions::default();
        o.temperature = SamplingParam::Scalar(0.0);
        assert!(matches!(
            h.transform(SamplingOp::Softmax, &[1., 2.], 1, o),
            Err(KernelError::InvalidArgument { .. })
        ));
        o.top_k = SamplingParam::Scalar(3);
        assert!(h
            .transform(SamplingOp::TopKMaskLogits, &[1., 2.], 1, o)
            .is_err());
        o.top_k = SamplingParam::Tensor(h.tensor(&[1f32], DType::F32, &[1]));
        assert!(matches!(
            h.transform(SamplingOp::TopKMaskLogits, &[1., 2.], 1, o),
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
                SamplingOp::SamplingFromProbs,
                &[0.5, 0.5],
                1,
                2,
                None,
                SamplingOptions::default(),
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
        let o = SamplingOptions::default();
        let p = h.transform(SamplingOp::Softmax, &x, 1, o).unwrap();
        assert!((p.iter().sum::<f32>() - 1.).abs() < 2e-5);
        assert!(p[v - 1] > 0.88);
        let mut o = SamplingOptions::default();
        o.top_k = SamplingParam::Scalar(1);
        o.top_p = SamplingParam::Scalar(0.5);
        let q = h.transform(SamplingOp::TopPRenormProbs, &p, 1, o).unwrap();
        assert!(q[v - 1] > 0.999);
        assert!(q[3] == 0.);
        let q = h.transform(SamplingOp::TopKRenormProbs, &p, 1, o).unwrap();
        assert!(q[v - 1] > 0.999);
        assert_eq!(
            h.sample(
                SamplingOp::TopKTopPSamplingFromLogits,
                &x,
                1,
                1,
                None,
                o,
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
        let args = SamplingArgs {
            input,
            out: h.output(DType::I32, &[1]),
            valid: None,
            indices: None,
            opts: SamplingOptions::default(),
            rng: SamplingRng::default(),
        };
        assert!(matches!(
            h.exec.sampling_from_probs(args, ws),
            Err(KernelError::InvalidArgument { .. })
        ));
        let mut out = h.output(DType::F32, &[1, 2]);
        out.device.index += 1;
        let args = SamplingTransformArgs {
            input,
            out,
            opts: SamplingOptions::default(),
        };
        assert!(matches!(
            h.exec.softmax(args, ws),
            Err(KernelError::DeviceMismatch { .. })
        ));
        let mut bad = input;
        bad.desc = bad.desc.as_strided(&[1, 2], &[2, 0]);
        let args = SamplingTransformArgs {
            input: bad,
            out: h.output(DType::F32, &[1, 2]),
            opts: SamplingOptions::default(),
        };
        assert!(matches!(
            h.exec.softmax(args, ws),
            Err(KernelError::UnsupportedConfig { .. })
        ));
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
        let mut opts = SamplingOptions::default();
        opts.top_k = SamplingParam::Scalar(3);
        opts.top_p = SamplingParam::Scalar(0.8);
        opts.min_p = SamplingParam::Scalar(0.4);
        for vocab in [257, 32771] {
            let logits: Vec<f32> = (0..2 * vocab)
                .map(|i| ((i * 17 % 101) as f32 - 50.) / 10.)
                .collect();
            let probs = reference
                .transform(SamplingOp::Softmax, &logits, 2, opts)
                .unwrap();
            for op in [
                SamplingOp::Softmax,
                SamplingOp::TopKMaskLogits,
                SamplingOp::TopKRenormProbs,
                SamplingOp::TopPRenormProbs,
            ] {
                let input = if matches!(op, SamplingOp::Softmax | SamplingOp::TopKMaskLogits) {
                    &logits
                } else {
                    &probs
                };
                near(
                    &actual.transform(op, input, 2, opts).unwrap(),
                    &reference.transform(op, input, 2, opts).unwrap(),
                );
            }
        }
        // CPU and CUDA use different RNG algorithms: compare frequencies,
        // not individual tokens, including both combined-filter orders.
        let n = 12000;
        let indices = vec![0; n];
        let probabilities = [0.45f32, 0.3, 0.15, 0.1];
        let logits = probabilities.map(f32::ln);
        for op in [
            SamplingOp::SamplingFromProbs,
            SamplingOp::SamplingFromLogits,
            SamplingOp::TopKSamplingFromProbs,
            SamplingOp::TopPSamplingFromProbs,
            SamplingOp::MinPSamplingFromProbs,
            SamplingOp::TopKTopPSamplingFromProbs,
            SamplingOp::TopKTopPSamplingFromLogits,
        ] {
            let input = if matches!(
                op,
                SamplingOp::SamplingFromLogits | SamplingOp::TopKTopPSamplingFromLogits
            ) {
                &logits
            } else {
                &probabilities
            };
            for order in [FilterApplyOrder::Joint, FilterApplyOrder::TopKFirst] {
                opts.filter_apply_order = order;
                let sample = |h: &Harness| {
                    h.sample(
                        op,
                        input,
                        1,
                        n,
                        Some(&indices),
                        opts,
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
                        "{op:?}, {order:?}, token {token}: frequency difference {difference}"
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
        let mut opts = SamplingOptions::default();
        opts.top_k = SamplingParam::Scalar(3);
        opts.top_p = SamplingParam::Scalar(0.95);
        let rng = SamplingRng {
            seed: SamplingParam::Scalar(42),
            offset: SamplingParam::Tensor(offset),
        };
        let args = || SamplingArgs {
            input,
            out: TensorMut {
                ptr: output_ptr,
                desc: output_desc,
                device: d,
                lifetime: PhantomData,
            },
            valid: Some(TensorMut {
                ptr: valid_ptr,
                desc: valid_desc,
                device: d,
                lifetime: PhantomData,
            }),
            indices: Some(indices),
            opts,
            rng,
        };
        let ws = h.workspace(SamplingOp::TopKTopPSamplingFromProbs, 1, vocab);
        let empty = Workspace { size: 0, ..ws };
        assert!(matches!(
            h.exec.top_k_top_p_sampling_from_probs(args(), empty),
            Err(KernelError::WorkspaceTooSmall { .. })
        ));
        // Warm up lazy CUDA setup before capture. Replays reuse exactly the
        // same workspace, so this also tests clearing radix synchronization state.
        h.exec.top_k_top_p_sampling_from_probs(args(), ws).unwrap();
        let eager = h.read::<i32>(output_ptr, n);
        // TODO: enable graph replay/RNG checks once the CUDA backend implements
        // GraphCapture. Keep workspace rejection and eager sampling covered now.
        let Some(capture) = h.ctx.graph_capture() else {
            eprintln!("skipping graph replay/RNG checks: CUDA GraphCapture is not implemented");
            continue;
        };
        let stream = &**h.ctx.default_stream();
        capture.begin_capture(stream).unwrap();
        if let Err(e) = h.exec.top_k_top_p_sampling_from_probs(args(), ws) {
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
