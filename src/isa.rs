// isa.rs — phase 7. A hypothetical ML accelerator ISA + a Rust simulator.
//
// Every instruction targets a tensor register (rN). The simulator's
// `registers: Vec<Option<Tensor>>` is the accelerator's on-chip storage.
// `memory: HashMap<usize, Tensor>` is the slow DRAM tier — only touched
// by explicit SPILL/RELOAD instructions when registers run out.
//
// This is exactly what real accelerator backends emit at their lowest
// level: NVIDIA SASS, Cerebras' fabric ISA, TPU compiler output. The
// only thing we're cheating on is the simulator: a real hardware target
// would lower to actual binary encodings and run on real silicon. Ours
// runs in Rust.
//
// Key conceptual shift from the IR: the DAG is gone. Instructions are a
// flat linear sequence. Graph edges have become register-name references
// inside instruction operands. SSA's "one name per value" has been
// replaced by physical register reuse — every register gets overwritten
// many times during execution.

use std::collections::HashMap;

use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub enum Instruction {
    LoadConst { rd: usize, tensor: Tensor },
    Add { rd: usize, rs1: usize, rs2: usize },
    Mul { rd: usize, rs1: usize, rs2: usize },
    MatMul { rd: usize, rs1: usize, rs2: usize },
    Relu { rd: usize, rs1: usize },
    FusedAddRelu { rd: usize, rs1: usize, rs2: usize },
    Spill { slot: usize, rs: usize },
    Reload { rd: usize, slot: usize },
    Ret { rs: usize },
}

impl std::fmt::Display for Instruction {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Instruction::LoadConst { rd, tensor } => {
                let data_str = if tensor.data.len() > 6 {
                    format!("[{:?}, ...({} values)]", &tensor.data[..3], tensor.data.len())
                } else {
                    format!("{:?}", tensor.data)
                };
                write!(f, "LOAD_CONST       r{}, {}, shape={:?}", rd, data_str, tensor.shape)
            }
            Instruction::Add { rd, rs1, rs2 } => write!(f, "ADD              r{}, r{}, r{}", rd, rs1, rs2),
            Instruction::Mul { rd, rs1, rs2 } => write!(f, "MUL              r{}, r{}, r{}", rd, rs1, rs2),
            Instruction::MatMul { rd, rs1, rs2 } => write!(f, "MATMUL           r{}, r{}, r{}", rd, rs1, rs2),
            Instruction::Relu { rd, rs1 } => write!(f, "RELU             r{}, r{}", rd, rs1),
            Instruction::FusedAddRelu { rd, rs1, rs2 } => write!(f, "FUSED_ADD_RELU   r{}, r{}, r{}", rd, rs1, rs2),
            Instruction::Spill { slot, rs } => write!(f, "SPILL            m{}, r{}", slot, rs),
            Instruction::Reload { rd, slot } => write!(f, "RELOAD           r{}, m{}", rd, slot),
            Instruction::Ret { rs } => write!(f, "RET              r{}", rs),
        }
    }
}

pub fn simulate(instructions: &[Instruction], num_regs: usize) -> Tensor {
    let mut regs: Vec<Option<Tensor>> = vec![None; num_regs];
    let mut mem: HashMap<usize, Tensor> = HashMap::new();

    for instr in instructions {
        match instr {
            Instruction::LoadConst { rd, tensor } => {
                regs[*rd] = Some(tensor.clone());
            }
            Instruction::Add { rd, rs1, rs2 } => {
                let a = regs[*rs1].clone().expect("rs1 unset");
                let b = regs[*rs2].clone().expect("rs2 unset");
                assert_eq!(a.shape, b.shape, "ADD shape mismatch");
                let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
                regs[*rd] = Some(Tensor::new(data, a.shape.clone()));
            }
            Instruction::Mul { rd, rs1, rs2 } => {
                let a = regs[*rs1].clone().expect("rs1 unset");
                let b = regs[*rs2].clone().expect("rs2 unset");
                assert_eq!(a.shape, b.shape, "MUL shape mismatch");
                let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();
                regs[*rd] = Some(Tensor::new(data, a.shape.clone()));
            }
            Instruction::MatMul { rd, rs1, rs2 } => {
                let a = regs[*rs1].clone().expect("rs1 unset");
                let b = regs[*rs2].clone().expect("rs2 unset");
                let m = a.shape[0];
                let k = a.shape[1];
                let n = b.shape[1];
                assert_eq!(k, b.shape[0], "MATMUL inner dim mismatch");
                let mut data = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for p in 0..k {
                            sum += a.data[i * k + p] * b.data[p * n + j];
                        }
                        data[i * n + j] = sum;
                    }
                }
                regs[*rd] = Some(Tensor::new(data, vec![m, n]));
            }
            Instruction::Relu { rd, rs1 } => {
                let a = regs[*rs1].clone().expect("rs1 unset");
                let data: Vec<f32> = a.data.iter().map(|x| x.max(0.0)).collect();
                regs[*rd] = Some(Tensor::new(data, a.shape.clone()));
            }
            Instruction::FusedAddRelu { rd, rs1, rs2 } => {
                let a = regs[*rs1].clone().expect("rs1 unset");
                let b = regs[*rs2].clone().expect("rs2 unset");
                assert_eq!(a.shape, b.shape, "FUSED_ADD_RELU shape mismatch");
                let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| (x + y).max(0.0)).collect();
                regs[*rd] = Some(Tensor::new(data, a.shape.clone()));
            }
            Instruction::Spill { slot, rs } => {
                let v = regs[*rs].clone().expect("rs unset");
                mem.insert(*slot, v);
            }
            Instruction::Reload { rd, slot } => {
                let v = mem.remove(slot).expect("memory slot empty");
                regs[*rd] = Some(v);
            }
            Instruction::Ret { rs } => {
                return regs[*rs].clone().expect("rs unset");
            }
        }
    }
    panic!("instruction stream ended without RET");
}
