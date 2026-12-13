use cubek_std::Hardware;

/// How a draw evaluates the transcendentals a distribution needs: the device's instructions, or
/// polynomials where the device has no vector math to issue them as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TranscendentalForm {
    /// `ln`, `cos` and `sin` as the device's instructions: a GPU's.
    Instructions,
    /// [`polynomial`](crate::random::polynomial)s: a CPU's, whose JIT scalarizes every
    /// transcendental into a libm call per component.
    Polynomial,
}

impl TranscendentalForm {
    /// The way `hw` evaluates transcendentals cheaply: a CPU runtime's JIT has no vector math
    /// behind them.
    pub fn from_hardware(hw: &Hardware) -> Self {
        match hw.properties.hardware.num_cpu_cores {
            Some(_) => Self::Polynomial,
            None => Self::Instructions,
        }
    }
}
