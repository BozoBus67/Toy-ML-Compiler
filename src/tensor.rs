// Tensor — the value that flows on every edge of the graph.
//
// A multi-dimensional array of f32, parameterized by a shape vector:
//   shape [] (empty) = scalar (one element)
//   shape [N]        = 1-d vector of length N
//   shape [M, N]     = 2-d matrix, M rows x N cols (row-major in memory)
//   shape [B, M, N]  = batched matrix, etc.
//
// `data` is stored flat (row-major); `shape` tells you how to interpret
// indices. Real ML compilers (and frameworks like PyTorch) also track a
// `dtype` (we hardcode f32 here) and a `layout` (we hardcode row-major).
// Those become relevant when we care about hardware specifics later.

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        assert_eq!(
            data.len(),
            expected,
            "tensor data length {} doesn't match shape {:?} (expected {} elements)",
            data.len(),
            shape,
            expected,
        );
        Tensor { data, shape }
    }

    #[allow(dead_code)]
    pub fn scalar(v: f32) -> Self {
        Self::new(vec![v], vec![])
    }

    #[allow(dead_code)]
    pub fn vector(data: Vec<f32>) -> Self {
        let len = data.len();
        Self::new(data, vec![len])
    }

    pub fn matrix(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        Self::new(data, vec![rows, cols])
    }
}

impl std::fmt::Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:?} : shape={:?}", self.data, self.shape)
    }
}
