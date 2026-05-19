// autodiff.rs — phase 6. Reverse-mode automatic differentiation.
//
// Given the forward graph and the values that flowed through it, produce
// a gradient for each node: how much the output would change if you
// nudged that node's value by epsilon. Per-op backward rules:
//
//   Add(a, b):    grad_a = grad_b = grad_y                 (1:1 spread)
//   Mul(a, b):    grad_a = grad_y * b,  grad_b = grad_y * a  (swap)
//   Relu(x):      grad_x = grad_y * (x > 0)                (gate)
//   MatMul(X, W): grad_X = grad_Y @ W^T,
//                 grad_W = X^T @ grad_Y                    (transposed matmuls)
//   FusedAddRelu(a, b): grad_a = grad_b = grad_y * (out > 0)
//   Const:        nothing — it's a leaf
//
// The pass walks the graph BACKWARDS from the output node. We treat the
// output's gradient as a tensor of 1s (so the "loss" we differentiate is
// just the sum of the output). In real training this would be the
// gradient of a scalar loss function w.r.t. the network's output.
//
// Multiple consumers of a single node would each push gradient into it;
// the rule is to ACCUMULATE (sum) those contributions, hence the
// `accumulate` helper rather than overwrite.

use crate::graph::{Graph, NodeId, Op};
use crate::tensor::Tensor;

pub fn autodiff(graph: &Graph, forward_values: &[Tensor]) -> Vec<Option<Tensor>> {
    let out_id = graph.output.expect("autodiff: no output set");

    let mut grads: Vec<Option<Tensor>> = vec![None; graph.nodes.len()];
    grads[out_id] = Some(ones_like(&forward_values[out_id]));

    // Visit nodes from highest NodeId to lowest. By the time we reach a
    // node, every consumer of its output has already contributed to its
    // gradient (because consumers have higher NodeIds in topological order).
    for id in (0..graph.nodes.len()).rev() {
        let grad_out = match grads[id].clone() {
            Some(g) => g,
            None => continue, // unreachable from output
        };

        let op = &graph.nodes[id];
        match op {
            Op::Const(_) => {}
            Op::Add(l, r) => {
                accumulate(&mut grads, *l, &grad_out);
                accumulate(&mut grads, *r, &grad_out);
            }
            Op::Mul(l, r) => {
                let g_l = elementwise_mul(&grad_out, &forward_values[*r]);
                let g_r = elementwise_mul(&grad_out, &forward_values[*l]);
                accumulate(&mut grads, *l, &g_l);
                accumulate(&mut grads, *r, &g_r);
            }
            Op::Relu(x) => {
                let g_x = gate_by_positive(&grad_out, &forward_values[*x]);
                accumulate(&mut grads, *x, &g_x);
            }
            Op::FusedAddRelu(l, r) => {
                // Use the forward OUTPUT as the gate — output > 0 iff (l + r) > 0
                // since relu clamps non-positives to 0.
                let gated = gate_by_positive(&grad_out, &forward_values[id]);
                accumulate(&mut grads, *l, &gated);
                accumulate(&mut grads, *r, &gated);
            }
            Op::MatMul(l, r) => {
                let x_val = &forward_values[*l];
                let w_val = &forward_values[*r];
                let g_x = matmul_grad_lhs(&grad_out, w_val);
                let g_w = matmul_grad_rhs(x_val, &grad_out);
                accumulate(&mut grads, *l, &g_x);
                accumulate(&mut grads, *r, &g_w);
            }
        }
    }

    grads
}

fn ones_like(t: &Tensor) -> Tensor {
    Tensor::new(vec![1.0f32; t.data.len()], t.shape.clone())
}

fn accumulate(grads: &mut [Option<Tensor>], id: NodeId, g: &Tensor) {
    match &mut grads[id] {
        None => grads[id] = Some(g.clone()),
        Some(existing) => {
            assert_eq!(existing.shape, g.shape);
            for (a, b) in existing.data.iter_mut().zip(&g.data) {
                *a += b;
            }
        }
    }
}

fn elementwise_mul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape, b.shape);
    let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();
    Tensor::new(data, a.shape.clone())
}

fn gate_by_positive(grad: &Tensor, gate_value: &Tensor) -> Tensor {
    assert_eq!(grad.shape, gate_value.shape);
    let data: Vec<f32> = grad
        .data
        .iter()
        .zip(&gate_value.data)
        .map(|(g, v)| if *v > 0.0 { *g } else { 0.0 })
        .collect();
    Tensor::new(data, grad.shape.clone())
}

// grad_X = grad_Y @ W^T  for Y = X @ W
// Shapes: grad_y is [M, N], w is [K, N] → result is [M, K].
// We access W[k, n] instead of W[n, k] — the "transpose" is just a different
// indexing pattern; we don't materialize the transposed matrix.
fn matmul_grad_lhs(grad_y: &Tensor, w: &Tensor) -> Tensor {
    let m = grad_y.shape[0];
    let n = grad_y.shape[1];
    let k = w.shape[0];
    assert_eq!(n, w.shape[1], "matmul_grad_lhs: dim mismatch");

    let mut data = vec![0.0f32; m * k];
    for i in 0..m {
        for j in 0..k {
            let mut sum = 0.0;
            for p in 0..n {
                sum += grad_y.data[i * n + p] * w.data[j * n + p];
            }
            data[i * k + j] = sum;
        }
    }
    Tensor::new(data, vec![m, k])
}

// grad_W = X^T @ grad_Y  for Y = X @ W
// Shapes: x is [M, K], grad_y is [M, N] → result is [K, N].
fn matmul_grad_rhs(x: &Tensor, grad_y: &Tensor) -> Tensor {
    let m = x.shape[0];
    let k = x.shape[1];
    let n = grad_y.shape[1];
    assert_eq!(m, grad_y.shape[0], "matmul_grad_rhs: dim mismatch");

    let mut data = vec![0.0f32; k * n];
    for i in 0..k {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..m {
                sum += x.data[p * k + i] * grad_y.data[p * n + j];
            }
            data[i * n + j] = sum;
        }
    }
    Tensor::new(data, vec![k, n])
}
