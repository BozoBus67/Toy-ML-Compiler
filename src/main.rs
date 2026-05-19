mod autodiff;
mod codegen;
mod graph;
mod interpret;
mod isa;
mod pass;
mod regalloc;
mod tensor;

use std::process::Command;

use graph::Graph;
use isa::Instruction;
use tensor::Tensor;

fn main() {
    // ====================================================================
    // BUILD THE IR
    // Express the model `y = relu(x @ W + b)` as a graph of tensor ops.
    // Each builder call (constant/matmul/add/relu) pushes one Op into
    // g.nodes and returns a NodeId — the usize index later ops use to
    // reference it. End state: a 6-node DAG with output = NodeId(5).
    // ====================================================================
    let mut g = Graph::new();
    let x = g.constant(Tensor::matrix(vec![1.0, 2.0, 3.0], 1, 3));
    let w = g.constant(Tensor::matrix(
        vec![
             0.5, -0.5,
             1.0,  1.0,
            -1.0,  0.5,
        ],
        3, 2,
    ));
    let b = g.constant(Tensor::matrix(vec![0.1, -0.1], 1, 2));
    let xw = g.matmul(x, w);
    let pre = g.add(xw, b);
    let y = g.relu(pre);
    g.set_output(y);

    // ====================================================================
    // FUSION PASS — first real compiler transformation
    // Rewrite `Relu(Add(a, b))` chains as a single `FusedAddRelu(a, b)`
    // node, but only when the Add has exactly one consumer (otherwise
    // fusing would force recomputation). Returns a NEW graph with the
    // same semantics and fewer nodes — here 6 nodes collapse to 5, one
    // fewer materialized intermediate tensor.
    // ====================================================================
    let g_fused = pass::fuse_add_relu(&g);
    print_fused_ir(&g_fused);

    // ====================================================================
    // BACKEND A — C codegen → clang → native binary
    // Lower the IR to C source text, write it to /tmp/ml_compiler_out.c,
    // shell out to clang to produce a real ELF binary, run the binary,
    // print whatever it prints to stdout. clang handles the actual
    // machine-code generation so we don't have to emit assembly. Real
    // ML compilers do the same trick but emit LLVM IR instead of C
    // source — same idea, one less hop.
    // ====================================================================
    let c_code = codegen::codegen(&g_fused);
    let c_path = "/tmp/ml_compiler_out.c";
    let bin_path = "/tmp/ml_compiler_out";
    std::fs::write(c_path, &c_code).expect("write c failed");
    let compile = Command::new("clang")
        .args([c_path, "-o", bin_path])
        .output()
        .expect("clang invocation failed");
    if !compile.status.success() {
        eprintln!("clang failed:\n{}", String::from_utf8_lossy(&compile.stderr));
        std::process::exit(1);
    }
    let run = Command::new(bin_path).output().expect("binary failed");
    phase_5_print_result(&String::from_utf8_lossy(&run.stdout));

    // ====================================================================
    // REFERENCE EXECUTION — interpreter ("run the thing manually")
    // Walks the graph at Rust runtime, computing each node's tensor into
    // a Vec<Tensor>. No optimization, no codegen — the simplest possible
    // execution of the IR, structurally "PyTorch eager mode." Two uses:
    //   (a) ground-truth values to compare the compiled backends against
    //       (the C binary's "[0, 2.9]" and the simulator's "[0.0, 2.9]"
    //       should match what this would produce — if they don't, a
    //       compiler pass broke semantics);
    //   (b) source of forward tensor values that autodiff needs in order
    //       to apply its backward rules (e.g. Mul's rule g_a = g_y * b
    //       needs b's actual forward value).
    // ====================================================================
    let forward_values = interpret::interpret(&g_fused);

    // ====================================================================
    // AUTODIFF PASS — reverse-mode automatic differentiation
    // Walks the graph backwards from the output, applying per-op backward
    // rules (Add: 1:1 spread; Mul: swap-and-multiply; MatMul: two
    // transposed matmuls; Relu: gate by positive). Accumulates per-node
    // gradients into a Vec<Option<Tensor>>. No loss function here — we
    // seed the output's gradient as ones (equivalent to loss = sum(output))
    // because the project demos the autodiff *mechanism*, not training.
    // ====================================================================
    let grads = autodiff::autodiff(&g_fused, &forward_values);
    phase_6_print_result(&g_fused, &grads);

    // ====================================================================
    // BACKEND B — custom accelerator ISA + register allocation + simulator
    // Lower the IR to a flat Vec<Instruction> for a hypothetical tensor
    // accelerator (LOAD_CONST / ADD / MATMUL / RELU / FUSED_ADD_RELU /
    // SPILL / RELOAD / RET). The regalloc pass maps SSA NodeIds onto a
    // finite physical register file, inserting SPILL/RELOAD pairs when
    // the register budget runs out. isa::simulate plays the role of the
    // accelerator hardware. Run twice — 3 registers (no spills, 6 instrs)
    // vs 2 registers (forced spills, 10 instrs) — to see the allocator
    // working under pressure. Both produce identical output, proving the
    // spill machinery preserves semantics.
    // ====================================================================
    let program_3reg = regalloc::allocate(&g_fused, 3);
    let result_3 = isa::simulate(&program_3reg, 3);
    phase_7_print_result("Phase 7a", 3, &program_3reg, &result_3, "no spills");

    let program_2reg = regalloc::allocate(&g_fused, 2);
    let result_2 = isa::simulate(&program_2reg, 2);
    phase_7_print_result("Phase 7b", 2, &program_2reg, &result_2, "spills forced");

    print_summary(&result_3, &result_2, program_2reg.len());
}

fn print_fused_ir(g: &Graph) {
    println!("=== IR after fusion ({} nodes) ===", g.nodes.len());
    for (id, op) in g.nodes.iter().enumerate() {
        println!("  %{} = {}", id, op);
    }
    println!();
}

fn phase_5_print_result(stdout: &str) {
    print!("=== Phase 5 (C codegen + clang) === {}", stdout);
    println!();
}

fn phase_6_print_result(g: &Graph, grads: &[Option<Tensor>]) {
    println!("=== Phase 6 (autodiff: gradients w.r.t. Const nodes) ===");
    for (id, op) in g.nodes.iter().enumerate() {
        if let graph::Op::Const(_) = op {
            let label = match id { 0 => "x", 1 => "W", 2 => "b", _ => "?" };
            let grad = grads[id].as_ref().unwrap();
            println!("  d_out / d_%{} ({}) = {}", id, label, grad);
        }
    }
    println!();
}

fn phase_7_print_result(
    label: &str,
    num_regs: usize,
    program: &[Instruction],
    result: &Tensor,
    note: &str,
) {
    println!(
        "=== {}: assembly with {} registers ({} instructions, {}) ===",
        label,
        num_regs,
        program.len(),
        note
    );
    for instr in program {
        println!("  {}", instr);
    }
    println!("  -> simulator result = {}", result);
    println!();
}

fn print_summary(result_3: &Tensor, result_2: &Tensor, n_2reg_instrs: usize) {
    println!("results match across 3-reg / 2-reg: {}", result_3 == result_2);
    println!();
    println!("note: 5 IR nodes lower to 6 ISA instructions when we have enough");
    println!("registers (5 ops + 1 RET), but {} instructions when we don't —", n_2reg_instrs);
    println!("the extra ones are SPILL/RELOAD pairs the allocator inserted to");
    println!("juggle values through too-few registers. On real accelerators,");
    println!("each spill/reload is a DRAM round trip costing ~100x more than");
    println!("a register access, so the allocator's job (minimize spills) is");
    println!("often where the real perf wins or losses live.");
}
