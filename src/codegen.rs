// codegen.rs — phase 5. Lower the IR to naive C.
//
// We walk the graph in declaration order (which is already topological).
// Each node becomes a labeled block of C: a buffer declaration plus a
// nested loop that fills it. The interpreter we had was reading those
// same values from a Vec<Tensor> at runtime; the C code does the same
// reads/writes but compiled to native instructions by clang.
//
// Shape inference happens first because we need to know each node's
// output shape to size its C array and emit correct loop bounds.

use crate::graph::{Graph, NodeId, Op};

pub fn codegen(graph: &Graph) -> String {
    let shapes = infer_shapes(graph);

    let mut out = String::new();
    out.push_str("#include <stdio.h>\n\n");
    out.push_str("int main(void) {\n");

    for (id, op) in graph.nodes.iter().enumerate() {
        emit_op(&mut out, id, op, &shapes);
    }

    let out_id = graph.output.expect("codegen: no output set");
    let n = numel(&shapes[out_id]);
    out.push_str(&format!(
        "    printf(\"binary output = [\");\n    for (int i = 0; i < {n}; i++) {{ printf(\"%g%s\", t{o}[i], (i + 1 < {n}) ? \", \" : \"\"); }}\n    printf(\"]\\n\");\n",
        n = n, o = out_id
    ));
    out.push_str("    return 0;\n}\n");
    out
}

fn infer_shapes(graph: &Graph) -> Vec<Vec<usize>> {
    let mut shapes: Vec<Vec<usize>> = Vec::with_capacity(graph.nodes.len());
    for op in &graph.nodes {
        let s = match op {
            Op::Const(t) => t.shape.clone(),
            Op::Add(l, _) | Op::Mul(l, _) | Op::FusedAddRelu(l, _) => shapes[*l].clone(),
            Op::Relu(x) => shapes[*x].clone(),
            Op::MatMul(l, r) => vec![shapes[*l][0], shapes[*r][1]],
        };
        shapes.push(s);
    }
    shapes
}

fn numel(shape: &[usize]) -> usize {
    if shape.is_empty() { 1 } else { shape.iter().product() }
}

fn emit_op(out: &mut String, id: NodeId, op: &Op, shapes: &[Vec<usize>]) {
    let n = numel(&shapes[id]);
    out.push_str(&format!("    // %{} = {}\n", id, op));
    match op {
        Op::Const(t) => {
            // {:?} on f32 always emits a decimal point (e.g. `1.0`), so the
            // resulting `1.0f` is a valid C float literal. Display ({}) drops
            // the decimal for whole numbers, producing invalid `1f`.
            let data_str: Vec<String> = t.data.iter().map(|v| format!("{:?}f", v)).collect();
            out.push_str(&format!("    float t{}[{}] = {{{}}};\n", id, n, data_str.join(", ")));
        }
        Op::Add(l, r) => {
            out.push_str(&format!("    float t{}[{}];\n", id, n));
            out.push_str(&format!(
                "    for (int i = 0; i < {}; i++) t{}[i] = t{}[i] + t{}[i];\n",
                n, id, l, r
            ));
        }
        Op::Mul(l, r) => {
            out.push_str(&format!("    float t{}[{}];\n", id, n));
            out.push_str(&format!(
                "    for (int i = 0; i < {}; i++) t{}[i] = t{}[i] * t{}[i];\n",
                n, id, l, r
            ));
        }
        Op::Relu(x) => {
            out.push_str(&format!("    float t{}[{}];\n", id, n));
            out.push_str(&format!(
                "    for (int i = 0; i < {}; i++) {{ float v = t{}[i]; t{}[i] = v > 0.0f ? v : 0.0f; }}\n",
                n, x, id
            ));
        }
        Op::FusedAddRelu(l, r) => {
            out.push_str(&format!("    float t{}[{}];\n", id, n));
            out.push_str(&format!(
                "    for (int i = 0; i < {}; i++) {{ float v = t{}[i] + t{}[i]; t{}[i] = v > 0.0f ? v : 0.0f; }}\n",
                n, l, r, id
            ));
        }
        Op::MatMul(l, r) => {
            let m = shapes[*l][0];
            let k = shapes[*l][1];
            let n2 = shapes[*r][1];
            out.push_str(&format!("    float t{}[{}];\n", id, m * n2));
            out.push_str(&format!("    for (int i = 0; i < {}; i++) {{\n", m));
            out.push_str(&format!("        for (int j = 0; j < {}; j++) {{\n", n2));
            out.push_str("            float sum = 0.0f;\n");
            out.push_str(&format!("            for (int p = 0; p < {}; p++) {{\n", k));
            out.push_str(&format!(
                "                sum += t{}[i * {} + p] * t{}[p * {} + j];\n",
                l, k, r, n2
            ));
            out.push_str("            }\n");
            out.push_str(&format!("            t{}[i * {} + j] = sum;\n", id, n2));
            out.push_str("        }\n");
            out.push_str("    }\n");
        }
    }
    out.push('\n');
}
