//! Dense row-major `f64` host tensor ([`HostTensor`]) indexed by `Space` dimensions.

use cubecl::tile::Dimension;

/// Dense row-major `f64` tensor on the host labeled by [`Dimension`]s.
///
/// # Assumptions
///
/// `dimensions.len() == extents.len()` and `data.len() == extents.iter().product::<usize>()`.
///
/// # Guarantees
///
/// Maps multi-dimensional coordinate tuples in `dimensions` order to dense row-major indices.
#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    /// Dimension labels in row-major order (Position Usage and Arrival Usage).
    pub dimensions: Vec<Dimension>,
    /// Extent of each dimension in `dimensions` order (Position Usage).
    pub extents: Vec<usize>,
    /// Row-major `f64` elements (Position Usage).
    pub data: Vec<f64>,
}

impl HostTensor {
    /// Create a zero-filled [`HostTensor`] spanning `dimensions` with `extents`.
    pub fn zeros(dimensions: Vec<Dimension>, extents: Vec<usize>) -> Self {
        let len: usize = extents.iter().product();
        Self {
            dimensions,
            extents,
            data: vec![0.0; len],
        }
    }

    /// Create a [`HostTensor`] from explicit row-major `data`.
    ///
    /// # Panics
    ///
    /// Panics if `dimensions.len() != extents.len()` or `data.len()` does not match the product of
    /// `extents`.
    pub fn from_data(dimensions: Vec<Dimension>, extents: Vec<usize>, data: Vec<f64>) -> Self {
        assert_eq!(dimensions.len(), extents.len());
        let expected: usize = extents.iter().product();
        assert_eq!(
            data.len(),
            expected,
            "HostTensor data len {} != product of extents {extents:?} ({expected})",
            data.len()
        );
        Self {
            dimensions,
            extents,
            data,
        }
    }

    /// Compute the row-major flat index for `coords`.
    ///
    /// # Panics
    ///
    /// Panics if `coords.len() != self.extents.len()` or any coordinate exceeds its extent.
    pub fn linear_index(&self, coords: &[usize]) -> usize {
        assert_eq!(coords.len(), self.extents.len());
        let mut idx = 0usize;
        for (&c, &ext) in coords.iter().zip(&self.extents) {
            assert!(c < ext, "coordinate {c} out of bounds for extent {ext}");
            idx = idx * ext + c;
        }
        idx
    }

    /// Read the scalar element at `coords`.
    ///
    /// # Panics
    ///
    /// Panics if `coords` is out of bounds.
    pub fn get(&self, coords: &[usize]) -> f64 {
        self.data[self.linear_index(coords)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_data_and_get_index_row_major() {
        let t = HostTensor::from_data(
            vec![Dimension(0), Dimension(1)],
            vec![2, 3],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        assert_eq!(t.get(&[1, 2]), 6.0);
        assert_eq!(HostTensor::zeros(vec![Dimension(0)], vec![0]).data.len(), 0);
    }
}
