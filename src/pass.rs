// Compiler passes — transformations that take a Graph and produce a new
// Graph with the same semantics but a different shape.
//
// `fuse_add_relu` is the first real pass. It scans for the pattern
// `Relu(Add(a, b))` where the intermediate Add has exactly one consumer
// (the Relu), and rewrites both nodes as a single `FusedAddRelu(a, b)`
// node. The "single consumer" check matters — if the Add output were
// also read by some other op, fusing would force us to recompute it,
// which would defeat the purpose.
//
// This is the same template every fusion pass follows:
//   1. analyze the graph (here: count consumers per node)
//   2. find pattern matches
//   3. emit a new graph with matches replaced by fused nodes,
//      remapping NodeIds because indices shift when nodes disappear.

use crate::graph::{Graph, NodeId, Op};

pub fn fuse_add_relu(g: &Graph) -> Graph {
    // 1. Count consumers per node. The output also counts as one consumer.
    let mut consumer_count = vec![0usize; g.nodes.len()];
    for op in &g.nodes {
        match op {
            Op::Const(_) => {}
            Op::Add(l, r)
            | Op::Mul(l, r)
            | Op::MatMul(l, r)
            | Op::FusedAddRelu(l, r) => {
                consumer_count[*l] += 1;
                consumer_count[*r] += 1;
            }
            Op::Relu(x) => consumer_count[*x] += 1,
        }
    }
    if let Some(out) = g.output {
        consumer_count[out] += 1;
    }

    // 2. Mark which Add nodes will be absorbed into a downstream Relu.
    let mut absorbed = vec![false; g.nodes.len()];
    for op in &g.nodes {
        if let Op::Relu(x) = op {
            if matches!(g.nodes[*x], Op::Add(_, _)) && consumer_count[*x] == 1 {
                absorbed[*x] = true;
            }
        }
    }

    // 3. Emit the new graph, remapping NodeIds as we go.
    let mut new_g = Graph::new();
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; g.nodes.len()];

    for (id, op) in g.nodes.iter().enumerate() {
        if absorbed[id] {
            continue; // this Add was folded into the Relu below
        }
        let new_id = match op {
            Op::Const(t) => new_g.constant(t.clone()),
            Op::Add(l, r) => new_g.add(old_to_new[*l].unwrap(), old_to_new[*r].unwrap()),
            Op::Mul(l, r) => new_g.mul(old_to_new[*l].unwrap(), old_to_new[*r].unwrap()),
            Op::MatMul(l, r) => new_g.matmul(old_to_new[*l].unwrap(), old_to_new[*r].unwrap()),
            Op::Relu(x) => {
                // If our input is an Add we're absorbing, emit FusedAddRelu
                // directly over the Add's operands (skipping the Add node).
                if let Op::Add(l, r) = &g.nodes[*x] {
                    if consumer_count[*x] == 1 {
                        new_g.fused_add_relu(
                            old_to_new[*l].unwrap(),
                            old_to_new[*r].unwrap(),
                        )
                    } else {
                        new_g.relu(old_to_new[*x].unwrap())
                    }
                } else {
                    new_g.relu(old_to_new[*x].unwrap())
                }
            }
            Op::FusedAddRelu(l, r) => new_g.fused_add_relu(
                old_to_new[*l].unwrap(),
                old_to_new[*r].unwrap(),
            ),
        };
        old_to_new[id] = Some(new_id);
    }

    if let Some(out) = g.output {
        new_g.set_output(old_to_new[out].expect("fusion: output node was absorbed"));
    }

    new_g
}
