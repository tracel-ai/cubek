use super::{ConvolutionOperation, ConvolutionProblem, Dimensionality};

#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct ConvolutionParams {
    pub kernel_size: [u32; 3],
    pub stride: [u32; 3],
    pub dilation: [u32; 3],
    pub padding: [i32; 3],
    pub dimensionality: Dimensionality,
    pub operation: ConvolutionOperation,
}

impl ConvolutionParams {
    pub fn from_problem(problem: &ConvolutionProblem) -> Self {
        let dims = problem.dimensionality.num_dims();

        let mut params = ConvolutionParams {
            kernel_size: [0; 3],
            stride: [0; 3],
            dilation: [0; 3],
            padding: [0; 3],
            dimensionality: problem.dimensionality,
            operation: problem.operation,
        };
        params.kernel_size[0..dims].copy_from_slice(&problem.kernel_size);
        params.stride[0..dims].copy_from_slice(&problem.stride);
        params.dilation[0..dims].copy_from_slice(&problem.dilation);
        params.padding[0..dims].copy_from_slice(&problem.padding);
        params
    }

    pub(crate) fn has_non_unit_stride(&self) -> bool {
        let dims = self.dimensionality.num_dims();
        self.stride[..dims].iter().any(|&stride| stride != 1)
    }
}
