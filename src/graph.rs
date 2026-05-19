// The IR.
//
// A computation graph is a Vec of ops. Each op is identified by its index
// in that Vec — that's the "NodeId" / "%N" you see when we print it. Ops
// that consume other ops' outputs hold the producer's NodeId as a number,
// which IS the edge in the DAG.
//
// Phase 4 adds `FusedAddRelu`: the output of the fusion pass. Computes
// relu(a + b) element-wise in a single loop, never materializing the
// intermediate add tensor. This is a "kernel" in the GPU sense — a
// single function that fuses what used to be two separate ops.

use crate::tensor::Tensor;

pub type NodeId = usize;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum Op {
    Const(Tensor),
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
    MatMul(NodeId, NodeId),
    Relu(NodeId),
    FusedAddRelu(NodeId, NodeId),
}

impl std::fmt::Display for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Op::Const(t) => write!(f, "Const(shape={:?})", t.shape),
            Op::Add(l, r) => write!(f, "Add(%{}, %{})", l, r),
            Op::Mul(l, r) => write!(f, "Mul(%{}, %{})", l, r),
            Op::MatMul(l, r) => write!(f, "MatMul(%{}, %{})", l, r),
            Op::Relu(x) => write!(f, "Relu(%{})", x),
            Op::FusedAddRelu(l, r) => write!(f, "FusedAddRelu(%{}, %{})", l, r),
        }
    }
}

#[derive(Debug)]
pub struct Graph {
    pub nodes: Vec<Op>,
    pub output: Option<NodeId>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            output: None,
        }
    }

    fn push(&mut self, op: Op) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(op);
        id
    }

    pub fn constant(&mut self, t: Tensor) -> NodeId {
        self.push(Op::Const(t))
    }

    pub fn add(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push(Op::Add(l, r))
    }

    #[allow(dead_code)]
    pub fn mul(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push(Op::Mul(l, r))
    }

    pub fn matmul(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push(Op::MatMul(l, r))
    }

    pub fn relu(&mut self, x: NodeId) -> NodeId {
        self.push(Op::Relu(x))
    }

    pub fn fused_add_relu(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push(Op::FusedAddRelu(l, r))
    }

    pub fn set_output(&mut self, id: NodeId) {
        self.output = Some(id);
    }
}
