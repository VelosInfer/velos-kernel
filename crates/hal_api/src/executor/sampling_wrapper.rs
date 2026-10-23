//! Sampling forwarding with complete operand tracing.
use super::Executor;
use crate::ops::sampling::*;
use crate::{
    memory::Workspace,
    stream::{LaunchCtx, LaunchInfo},
    trace::Operand,
    Result,
};

// Stack-only descriptor collection: tracing must not allocate on the hot path.
struct Operands {
    items: [Operand; 10],
    len: usize,
}
impl Operands {
    fn new(input: crate::tensor::TensorDesc, out: crate::tensor::TensorDesc) -> Self {
        let mut this = Self {
            items: [Operand {
                name: "input",
                desc: input,
            }; 10],
            len: 1,
        };
        this.push(Operand {
            name: "out",
            desc: out,
        });
        this
    }
    fn push(&mut self, operand: Operand) {
        self.items[self.len] = operand;
        self.len += 1;
    }
    fn as_slice(&self) -> &[Operand] {
        &self.items[..self.len]
    }
}
fn parameter<'a, T>(operands: &mut Operands, name: &'static str, p: SamplingParam<'a, T>) {
    if let SamplingParam::Tensor(t) = p {
        operands.push(Operand { name, desc: t.desc });
    }
}
fn options(operands: &mut Operands, op: SamplingOp, o: &SamplingOptions<'_>) {
    if op == SamplingOp::Softmax {
        parameter(operands, "temperature", o.temperature);
    }
    if op.uses_k() {
        parameter(operands, "top_k", o.top_k);
    }
    if op.uses_p() {
        parameter(operands, "top_p", o.top_p);
    }
    if op == SamplingOp::MinPSamplingFromProbs {
        parameter(operands, "min_p", o.min_p);
    }
}
impl Executor {
    /// Queries scratch requirements; no launch or allocation.
    pub fn sampling_workspace_size(
        &self,
        op: SamplingOp,
        rows: usize,
        vocab: usize,
    ) -> Result<usize> {
        self.kernels().sampling_workspace_size(op, rows, vocab)
    }
    /// Forwards to [`SamplingOps::softmax`].
    pub fn softmax(
        &self,
        args: SamplingTransformArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::Softmax;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().softmax(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::sampling_from_probs`].
    pub fn sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::SamplingFromProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().sampling_from_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::sampling_from_logits`].
    pub fn sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::SamplingFromLogits;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().sampling_from_logits(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_k_sampling_from_probs`].
    pub fn top_k_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopKSamplingFromProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_k_sampling_from_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_p_sampling_from_probs`].
    pub fn top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopPSamplingFromProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_p_sampling_from_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::min_p_sampling_from_probs`].
    pub fn min_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::MinPSamplingFromProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().min_p_sampling_from_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_k_top_p_sampling_from_probs`].
    pub fn top_k_top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopKTopPSamplingFromProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_k_top_p_sampling_from_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_k_top_p_sampling_from_logits`].
    pub fn top_k_top_p_sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopKTopPSamplingFromLogits;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        if let Some(t) = &args.valid {
            operands.push(Operand {
                name: "valid",
                desc: t.desc,
            });
        }
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_k_top_p_sampling_from_logits(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_k_renorm_probs`].
    pub fn top_k_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopKRenormProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_k_renorm_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_p_renorm_probs`].
    pub fn top_p_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopPRenormProbs;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_p_renorm_probs(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::top_k_mask_logits`].
    pub fn top_k_mask_logits(
        &self,
        args: SamplingTransformArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = SamplingOp::TopKMaskLogits;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        options(&mut operands, op, &args.opts);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().top_k_mask_logits(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
}
