use cubecl::prelude::*;

/// The four generators a unit advances, one independent stream per component.
///
/// Three Tausworthe generators and an LCG are combined by xor: the hybrid of GPU Gems 3, chapter
/// 37, with a combined period near 2^121. Every step is element-wise, so a wide line is genuine
/// SIMD rather than a component loop.
/// <https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-37-efficient-random-number-generation-and-application>
///
/// # Guarantees
///
/// - Component `c` of every value it returns depends on component `c` of its seeding alone.
#[derive(CubeType)]
pub struct PrngState<N: Size> {
    taus_0: Vector<u32, N>,
    taus_1: Vector<u32, N>,
    taus_2: Vector<u32, N>,
    lcg: Vector<u32, N>,
}

/// The four seeds a launch draws from the host generator, as one argument: the three Tausworthe
/// generators', then the LCG's.
#[derive(CubeLaunch, CubeType)]
pub struct Seeds {
    pub taus_0: u32,
    pub taus_1: u32,
    pub taus_2: u32,
    pub lcg: u32,
}

/// One Tausworthe component of L'Ecuyer's taus88: its three shifts, and the mask that zeroes the
/// low state bits outside its period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TausComponent {
    shift_in: u32,
    shift_out: u32,
    shift_back: u32,
    mask: u32,
}

/// The component of period 2^31 - 1.
const TAUS_0: TausComponent = TausComponent {
    shift_in: 13,
    shift_out: 19,
    shift_back: 12,
    mask: 4294967294,
};

/// The component of period 2^29 - 1.
const TAUS_1: TausComponent = TausComponent {
    shift_in: 2,
    shift_out: 25,
    shift_back: 4,
    mask: 4294967288,
};

/// The component of period 2^28 - 1.
const TAUS_2: TausComponent = TausComponent {
    shift_in: 3,
    shift_out: 11,
    shift_back: 17,
    mask: 4294967280,
};

/// The LCG's multiplier and increment, from Numerical Recipes.
const LCG_MULTIPLIER: u32 = 1664525;
const LCG_INCREMENT: u32 = 1013904223;

/// A large prime that spreads consecutive stream indices across the `u32` range.
const STREAM_SPREAD: u32 = 1000000007;

#[cube]
impl<N: Size> PrngState<N> {
    /// Give component `component` of unit `unit` the stream of the `unit * N + component`th
    /// generator, so a wider line splits the same sequence of streams further instead of repeating
    /// one.
    ///
    /// # Assumptions
    ///
    /// - `unit * N + N` fits a `u32`; a stream index past it wraps onto another unit's.
    pub fn seeded(unit: usize, seeds: &Seeds) -> PrngState<N> {
        // Truncation is fine here, a repeated seed is no issue.
        #[allow(arithmetic_overflow)]
        let stream = Vector::new(STREAM_SPREAD)
            * (Vector::new(unit as u32 * N::value() as u32) + component_indices::<N>());

        PrngState::<N> {
            taus_0: stream + Vector::new(seeds.taus_0),
            taus_1: stream + Vector::new(seeds.taus_1),
            taus_2: stream + Vector::new(seeds.taus_2),
            lcg: stream + Vector::new(seeds.lcg),
        }
    }

    /// Advance every generator and return their combined output.
    pub fn advance(&mut self) -> Vector<u32, N> {
        self.taus_0 = taus_step(self.taus_0, TAUS_0);
        self.taus_1 = taus_step(self.taus_1, TAUS_1);
        self.taus_2 = taus_step(self.taus_2, TAUS_2);
        self.lcg = lcg_step(self.lcg);
        combined(self.taus_0, self.taus_1, self.taus_2, self.lcg)
    }
}

#[cube]
fn component_indices<N: Size>() -> Vector<u32, N> {
    let mut indices = Vector::empty();

    #[unroll]
    for component in 0..N::value() {
        indices.insert(component, comptime!(component as u32));
    }

    indices
}

/// One step of the Tausworthe `component`.
#[cube]
fn taus_step<N: Size>(z: Vector<u32, N>, #[comptime] component: TausComponent) -> Vector<u32, N> {
    let b = ((z << Vector::new(component.shift_in)) ^ z) >> Vector::new(component.shift_out);

    ((z & Vector::new(component.mask)) << Vector::new(component.shift_back)) ^ b
}

/// One linear congruential step.
#[cube]
fn lcg_step<N: Size>(z: Vector<u32, N>) -> Vector<u32, N> {
    z * Vector::new(LCG_MULTIPLIER) + Vector::new(LCG_INCREMENT)
}

/// The four generators' states combined into one output.
#[cube]
fn combined<N: Size>(
    taus_0: Vector<u32, N>,
    taus_1: Vector<u32, N>,
    taus_2: Vector<u32, N>,
    lcg: Vector<u32, N>,
) -> Vector<u32, N> {
    taus_0 ^ taus_1 ^ taus_2 ^ lcg
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The first two draws of unit `unit`'s generator, seeded with these four seeds.
    #[cube(harness)]
    fn first_two_draws<N: Size>(
        unit: u32,
        taus_0: u32,
        taus_1: u32,
        taus_2: u32,
        lcg: u32,
    ) -> (Vector<u32, N>, Vector<u32, N>) {
        let seeds = Seeds {
            taus_0,
            taus_1,
            taus_2,
            lcg,
        };
        let mut state = PrngState::<N>::seeded(unit as usize, &seeds);
        let first = state.advance();
        (first, state.advance())
    }

    /// The draws of stream `stream` off `seeds`, as the generator's published steps compute them.
    fn host_draws(stream: u32, seeds: [u32; 4], count: usize) -> Vec<u32> {
        let spread = STREAM_SPREAD.wrapping_mul(stream);
        let [mut z0, mut z1, mut z2, mut z3] = seeds.map(|seed| spread.wrapping_add(seed));
        let taus = |z: u32, component: TausComponent| {
            let b = ((z << component.shift_in) ^ z) >> component.shift_out;
            ((z & component.mask) << component.shift_back) ^ b
        };
        (0..count)
            .map(|_| {
                z0 = taus(z0, TAUS_0);
                z1 = taus(z1, TAUS_1);
                z2 = taus(z2, TAUS_2);
                z3 = z3.wrapping_mul(LCG_MULTIPLIER).wrapping_add(LCG_INCREMENT);
                z0 ^ z1 ^ z2 ^ z3
            })
            .collect()
    }

    /// Each of the four components of unit 3 draws stream `3 · 4 + c`, step after step.
    #[test]
    fn each_component_draws_its_own_stream() {
        const SEEDS: [u32; 4] = [12_345, 67_890, 13_579, 24_680];
        let (first, second) = first_two_draws::harness::<TestRuntime, Const<4>>(
            3, SEEDS[0], SEEDS[1], SEEDS[2], SEEDS[3],
        );
        let expected: Vec<Vec<u32>> = (0..4).map(|c| host_draws(12 + c, SEEDS, 2)).collect();
        assert_eq!(first, expected.iter().map(|d| d[0]).collect::<Vec<_>>()[..]);
        assert_eq!(
            second,
            expected.iter().map(|d| d[1]).collect::<Vec<_>>()[..]
        );
    }
}
