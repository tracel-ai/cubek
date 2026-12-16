//! Dense host `f64` tensor ([`HostTensor`]) for canonical reference evaluation.

use cubecl::tile::{Dimension, Space};

/// Row-major `f64` tensor on the host indexed by [`Dimension`] coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    pub dimensions: Vec<Dimension>,
    pub extents: Vec<usize>,
    pub data: Vec<f64>,
}

impl HostTensor {
    /// Allocate a zero-filled host tensor over `dimensions` using extents from `space`.
    pub fn zeros(dimensions: Vec<Dimension>, space: &Space) -> Self {
        let extents: Vec<usize> = dimensions.iter().map(|&d| space.extent(d)).collect();
        let len: usize = extents.iter().product::<usize>().max(1);
        Self {
            dimensions,
            extents,
            data: vec![0.0; len],
        }
    }

    /// Alias for [`from_data`](Self::from_data).
    pub fn new(dimensions: Vec<Dimension>, extents: Vec<usize>, data: Vec<f64>) -> Self {
        Self::from_data(dimensions, extents, data)
    }

    /// Construct a host tensor from pre-populated row-major `data`.
    pub fn from_data(dimensions: Vec<Dimension>, extents: Vec<usize>, data: Vec<f64>) -> Self {
        let expected: usize = extents.iter().product::<usize>().max(1);
        assert_eq!(
            data.len(),
            expected,
            "HostTensor::from_data: data length should match product of extents"
        );
        Self {
            dimensions,
            extents,
            data,
        }
    }

    /// Linear row-major index for a full-space coordinate lookup function.
    pub fn linear_index(&self, coord: &dyn Fn(Dimension) -> usize) -> usize {
        let mut idx = 0usize;
        for (&dim, &ext) in self.dimensions.iter().zip(&self.extents) {
            idx = idx * ext + coord(dim);
        }
        idx
    }

    /// Read the value at the point given by `coord` (broadcasting omitted dimensions).
    pub fn get(&self, coord: &dyn Fn(Dimension) -> usize) -> f64 {
        self.data[self.linear_index(coord)]
    }

    /// Write `value` at the point given by `coord`.
    pub fn set(&mut self, coord: &dyn Fn(Dimension) -> usize, value: f64) {
        let idx = self.linear_index(coord);
        self.data[idx] = value;
    }
}
