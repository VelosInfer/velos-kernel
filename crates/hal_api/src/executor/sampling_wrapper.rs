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
    items: [Operand; 12],
    len: usize,
}
impl Operands {
    fn new(input: crate::tensor::TensorDesc, out: crate::tensor::TensorDesc) -> Self {
        let mut this = Self {
            items: [Operand {
                name: "input",
                desc: input,
            }; 12],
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
fn filter(operands: &mut Operands, f: &SamplingFilter<'_>) {
    match *f {
        SamplingFilter::None => {}
        SamplingFilter::TopK(k) => parameter(operands, "top_k", k),
        SamplingFilter::TopP(p) => parameter(operands, "top_p", p),
        SamplingFilter::MinP(m) => parameter(operands, "min_p", m),
        SamplingFilter::TopKTopP { top_k, top_p, .. } => {
            parameter(operands, "top_k", top_k);
            parameter(operands, "top_p", top_p);
        }
    }
}
fn transform(operands: &mut Operands, t: &SamplingTransform<'_>) {
    match *t {
        SamplingTransform::Softmax { temperature } => {
            parameter(operands, "temperature", temperature)
        }
        SamplingTransform::TopKRenormProbs { top_k }
        | SamplingTransform::TopKMaskLogits { top_k } => parameter(operands, "top_k", top_k),
        SamplingTransform::TopPRenormProbs { top_p } => parameter(operands, "top_p", top_p),
    }
}
impl Executor {
    /// Queries workspace requirements; no launch or allocation. The matrices a
    /// combined kernel passes between its stages are operands
    /// ([`SamplingTemps`]), not workspace.
    pub fn sampling_workspace_size(
        &self,
        op: SamplingOp,
        rows: usize,
        vocab: usize,
    ) -> Result<usize> {
        self.kernels().sampling_workspace_size(op, rows, vocab)
    }
    /// Forwards to [`SamplingOps::sample`], traced under the selected kernel's name.
    pub fn sample(&self, args: SamplingArgs<'_>, workspace: Workspace<'_>) -> Result<LaunchInfo> {
        let op = args.op()?;
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        operands.push(Operand {
            name: "valid",
            desc: args.valid.desc,
        });
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        filter(&mut operands, &args.filter);
        for (name, temp) in [("temp0", &args.temps.first), ("temp1", &args.temps.second)] {
            if let Some(t) = temp {
                operands.push(Operand {
                    name,
                    desc: t.desc,
                });
            }
        }
        parameter(&mut operands, "seed", args.rng.seed);
        parameter(&mut operands, "offset", args.rng.offset);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().sample(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
    /// Forwards to [`SamplingOps::argmax`], traced as `argmax`: the greedy choice,
    /// which needs no workspace and reads the logits in their own dtype.
    pub fn argmax(&self, args: ArgmaxArgs<'_>) -> Result<LaunchInfo> {
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        operands.push(Operand {
            name: "valid",
            desc: args.valid.desc,
        });
        if let Some(t) = args.indices {
            operands.push(Operand {
                name: "indices",
                desc: t.desc,
            });
        }
        self.intercept("argmax", operands.as_slice(), || {
            self.kernels().argmax(args, &self.launch_ctx())
        })
    }
    /// Forwards to [`SamplingOps::sampling_transform`], traced under the
    /// selected kernel's name.
    pub fn sampling_transform(
        &self,
        args: SamplingTransformArgs<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let op = args.op();
        let mut operands = Operands::new(args.input.desc, args.out.desc);
        transform(&mut operands, &args.transform);
        self.intercept(op.name(), operands.as_slice(), || {
            self.kernels().sampling_transform(
                args,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
}
