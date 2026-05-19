// Naive graph interpreter — phase 4.
//
// Returns the full Vec of intermediate values (one per node). The final
// result is the value at index `graph.output`.

use crate::graph::{Graph, Op};
use crate::tensor::Tensor;

pub fn interpret(graph: &Graph) -> Vec<Tensor> {
    let mut values: Vec<Tensor> = Vec::with_capacity(graph.nodes.len());

    for op in &graph.nodes {
        let v = match op {
            Op::Const(t) => t.clone(),
            Op::Add(l, r) => element_wise(&values[*l], &values[*r], |a, b| a + b, "Add"),
            Op::Mul(l, r) => element_wise(&values[*l], &values[*r], |a, b| a * b, "Mul"),
            Op::MatMul(l, r) => matmul(&values[*l], &values[*r]),
            Op::Relu(x) => unary_element_wise(&values[*x], |a| a.max(0.0)),
            Op::FusedAddRelu(l, r) => fused_add_relu(&values[*l], &values[*r]),
        };
        values.push(v);
    }

    values
}

fn element_wise<F: Fn(f32, f32) -> f32>(l: &Tensor, r: &Tensor, op: F, name: &str) -> Tensor {
    assert_eq!(
        l.shape, r.shape,
        "{} shape mismatch: lhs {:?} vs rhs {:?}",
        name, l.shape, r.shape
    );
    let data: Vec<f32> = l.data.iter().zip(&r.data).map(|(a, b)| op(*a, *b)).collect();
    Tensor::new(data, l.shape.clone())
}

fn unary_element_wise<F: Fn(f32) -> f32>(x: &Tensor, op: F) -> Tensor {
    let data: Vec<f32> = x.data.iter().map(|a| op(*a)).collect();
    Tensor::new(data, x.shape.clone())
}

// The whole point of the fusion pass: this is one loop that does add and
// relu per element, never materializing the intermediate add tensor in
// memory. In a real GPU kernel, the add result would live in a register
// for one instruction before relu consumes it. Same idea here, just
// expressed via a Vec map closure.
fn fused_add_relu(l: &Tensor, r: &Tensor) -> Tensor {
    assert_eq!(
        l.shape, r.shape,
        "FusedAddRelu shape mismatch: lhs {:?} vs rhs {:?}",
        l.shape, r.shape
    );
    let data: Vec<f32> = l
        .data
        .iter()
        .zip(&r.data)
        .map(|(a, b)| (a + b).max(0.0))
        .collect();
    Tensor::new(data, l.shape.clone())
}

fn matmul(l: &Tensor, r: &Tensor) -> Tensor {
    assert_eq!(l.shape.len(), 2, "matmul lhs must be 2-D, got {:?}", l.shape);
    assert_eq!(r.shape.len(), 2, "matmul rhs must be 2-D, got {:?}", r.shape);
    let m = l.shape[0];
    let k = l.shape[1];
    let n = r.shape[1];
    assert_eq!(
        k, r.shape[0],
        "matmul inner dims must match: lhs is [{}, {}], rhs is {:?}",
        m, k, r.shape
    );

    let mut data = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += l.data[i * k + p] * r.data[p * n + j];
            }
            data[i * n + j] = sum;
        }
    }
    Tensor::new(data, vec![m, n])
}
