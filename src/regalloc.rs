// regalloc.rs — phase 7. Linear-scan register allocator + spill heuristic.
//
// Takes a Graph and a register budget, emits a Vec<Instruction> for the
// custom ISA. The algorithm:
//
//   1. Compute "last use" for each node: the highest instruction index
//      that reads its value. After that point, the value is dead.
//   2. Walk the IR in order. For each op:
//        a. Make sure every input is in a register (reload from memory
//           if it's been spilled). Pin those input registers so the
//           spill heuristic can't choose them.
//        b. Free registers whose values' last_use == this instruction
//           (their values die after this read).
//        c. Allocate a destination register. If none free, spill one:
//           pick the register whose current occupant has the LATEST
//           next use (Belady's optimal-ish heuristic — we approximate
//           "next use" with "last use" here, which is fine in our
//           single-pass setting).
//        d. Emit the instruction.
//   3. After all ops, emit RET pointing at whichever register holds the
//      output node (reload if needed).
//
// With our 5-node fused IR, this allocator emits:
//   - 5 instructions with num_regs=3 (no spills — everything fits)
//   - 9 instructions with num_regs=2 (4 extra spill/reload memory ops)
// + 1 RET in both cases.

use std::collections::HashMap;

use crate::graph::{Graph, NodeId, Op};
use crate::isa::Instruction;

#[derive(Clone)]
enum Location {
    Register(usize),
    Memory(usize),
}

struct Allocator {
    num_regs: usize,
    register_state: Vec<Option<NodeId>>,
    location: HashMap<NodeId, Location>,
    instructions: Vec<Instruction>,
    next_slot: usize,
    last_use: Vec<usize>,
}

impl Allocator {
    fn new(num_regs: usize, graph: &Graph) -> Self {
        let n = graph.nodes.len();
        let mut last_use = vec![0usize; n];
        for (i, op) in graph.nodes.iter().enumerate() {
            for input in inputs_of(op) {
                last_use[input] = last_use[input].max(i);
            }
        }
        if let Some(out_id) = graph.output {
            // The RET reads the output node after every other instruction has run.
            last_use[out_id] = n;
        }

        Self {
            num_regs,
            register_state: vec![None; num_regs],
            location: HashMap::new(),
            instructions: Vec::new(),
            next_slot: 0,
            last_use,
        }
    }

    fn find_free_register(&mut self, pinned: &[usize]) -> usize {
        // First pass: is anything free?
        for (i, slot) in self.register_state.iter().enumerate() {
            if slot.is_none() {
                return i;
            }
        }
        // No free register — spill someone. Choose the register whose
        // occupant's last_use is FARTHEST (i.e. we won't need it again
        // for the longest), as long as it's not pinned.
        let mut victim: Option<usize> = None;
        let mut victim_last_use: i64 = -1;
        for (i, slot) in self.register_state.iter().enumerate() {
            if pinned.contains(&i) {
                continue;
            }
            if let Some(node) = slot {
                let lu = self.last_use[*node] as i64;
                if lu > victim_last_use {
                    victim_last_use = lu;
                    victim = Some(i);
                }
            }
        }
        let victim = victim.expect("all registers pinned — can't spill anyone");
        let victim_node = self.register_state[victim].unwrap();
        let slot = self.next_slot;
        self.next_slot += 1;
        self.instructions
            .push(Instruction::Spill { slot, rs: victim });
        self.location
            .insert(victim_node, Location::Memory(slot));
        self.register_state[victim] = None;
        victim
    }

    fn ensure_in_register(&mut self, node: NodeId, pinned: &[usize]) -> usize {
        match self.location.get(&node).cloned() {
            Some(Location::Register(r)) => r,
            Some(Location::Memory(slot)) => {
                let r = self.find_free_register(pinned);
                self.instructions
                    .push(Instruction::Reload { rd: r, slot });
                self.register_state[r] = Some(node);
                self.location.insert(node, Location::Register(r));
                r
            }
            None => panic!("node %{} has no location yet", node),
        }
    }

    fn allocate_for(&mut self, node: NodeId, pinned: &[usize]) -> usize {
        let r = self.find_free_register(pinned);
        self.register_state[r] = Some(node);
        self.location.insert(node, Location::Register(r));
        r
    }

    fn free_dead_after(&mut self, current_idx: usize) {
        for i in 0..self.num_regs {
            if let Some(node) = self.register_state[i] {
                if self.last_use[node] <= current_idx {
                    self.location.remove(&node);
                    self.register_state[i] = None;
                }
            }
        }
    }

    fn run(mut self, graph: &Graph) -> Vec<Instruction> {
        for (i, op) in graph.nodes.iter().enumerate() {
            // Step 1: secure all input values in registers (reload if spilled).
            let mut input_regs: Vec<usize> = Vec::new();
            for input in inputs_of(op) {
                let r = self.ensure_in_register(input, &input_regs);
                input_regs.push(r);
            }

            // Step 2: free registers whose occupants die at this instruction.
            self.free_dead_after(i);

            // Step 3: allocate a destination register (possibly reusing a
            // just-freed input register).
            let rd = self.allocate_for(i, &input_regs);

            // Step 4: emit the instruction.
            let instr = match op {
                Op::Const(t) => Instruction::LoadConst { rd, tensor: t.clone() },
                Op::Add(_, _) => Instruction::Add { rd, rs1: input_regs[0], rs2: input_regs[1] },
                Op::Mul(_, _) => Instruction::Mul { rd, rs1: input_regs[0], rs2: input_regs[1] },
                Op::MatMul(_, _) => Instruction::MatMul { rd, rs1: input_regs[0], rs2: input_regs[1] },
                Op::Relu(_) => Instruction::Relu { rd, rs1: input_regs[0] },
                Op::FusedAddRelu(_, _) => Instruction::FusedAddRelu { rd, rs1: input_regs[0], rs2: input_regs[1] },
            };
            self.instructions.push(instr);
        }

        // Step 5: emit RET for the output node.
        if let Some(out_id) = graph.output {
            let r = self.ensure_in_register(out_id, &[]);
            self.instructions.push(Instruction::Ret { rs: r });
        }

        self.instructions
    }
}

fn inputs_of(op: &Op) -> Vec<NodeId> {
    match op {
        Op::Const(_) => vec![],
        Op::Add(l, r) | Op::Mul(l, r) | Op::MatMul(l, r) | Op::FusedAddRelu(l, r) => vec![*l, *r],
        Op::Relu(x) => vec![*x],
    }
}

pub fn allocate(graph: &Graph, num_regs: usize) -> Vec<Instruction> {
    Allocator::new(num_regs, graph).run(graph)
}
