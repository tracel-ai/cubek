use crate::kernels::{RandomStrategy, RandomTensor, select};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl_environment::{rand::get_seeded_rng, sync::Mutex};
use cubek_std::Hardware;
use cubek_std::operand::PrngDistribution;
use rand::{RngExt, SeedableRng, rngs::StdRng};

static SEED: Mutex<Option<StdRng>> = Mutex::new(None);

/// Resets the convenience generator used by [`next_seed`].
/// Already reserved operation seeds are unaffected.
pub fn seed(seed: u64) {
    *SEED.lock() = Some(StdRng::seed_from_u64(seed));
}

/// Reserves a seed for one operation. Call before queueing asynchronous work.
/// Sampling functions use only their explicit seed and never advance this generator.
pub fn next_seed() -> u64 {
    SEED.lock().get_or_insert_with(get_seeded_rng).random()
}

/// `output` filled with draws of `distribution` at `params` off `seed`, by the kernel `strategy`
/// picks.
///
/// # Errors
///
/// Why the kernel `strategy` names cannot run on this device.
pub(crate) fn random(
    client: &Client,
    distribution: PrngDistribution,
    params: [f32; 2],
    output: TensorBinding,
    element: ElemType,
    strategy: RandomStrategy,
    seed: u64,
) -> Result<(), Decline> {
    // An empty output holds nothing to draw, and a launch of no cubes is refused.
    if output.shape.contains(&0) {
        return Ok(());
    }
    let seeds: [u32; 4] = StdRng::seed_from_u64(seed).random();
    let hw = Hardware::from_client(client);
    let tensor = RandomTensor::new(client, output, element, distribution);
    select(strategy, &hw).launch(&hw, &tensor, params, seeds)
}

#[cfg(test)]
mod tests {
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::Partitioning;
    use cubek_compose::PreparedLaunch;
    use cubek_compose::settings::ScopeSettings;
    use cubek_std::UnitDispatch;

    use super::*;
    use crate::kernels::{RandomKernel, VALUES};
    use crate::{
        assert_normal_respects_68_95_99_rule, assert_wald_wolfowitz_runs_test,
        random_bernoulli_with_strategy, random_normal_with_strategy, random_uniform_with_strategy,
    };

    #[test]
    fn explicit_draws_do_not_depend_on_or_advance_the_global_rng() {
        let draw = |seed| {
            draw_over_zeros(vec![4, 6], |client, output, dtype| {
                crate::random_uniform(client, 0., 1., output, dtype, seed)
            })
        };
        let expected = draw(7);
        seed(19);
        let next = next_seed();
        seed(19);
        assert_ne!(draw(23), expected);
        assert_eq!(draw(7), expected);
        assert_eq!(next_seed(), next);
    }

    /// The selector picks the plane kernel on a GPU and the unit kernel on a CPU, and nothing
    /// else checks the mapping against the device the suite runs on.
    #[test]
    fn the_selector_takes_runs_of_their_own_on_a_cpu() {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        let selected = select(RandomStrategy::Selected, &hw);
        match hw.unit_dispatch() {
            UnitDispatch::Sweeping { .. } => assert!(matches!(selected, RandomKernel::Unit(_))),
            UnitDispatch::Spread => assert!(matches!(selected, RandomKernel::Plane(_))),
        }
    }

    /// Both scopes write every value of the output, on whichever device runs the suite.
    #[test]
    fn every_routine_writes_every_value() {
        for strategy in specific_strategies() {
            let values = draw_over_zeros(vec![64, 64], |client, output, dtype| {
                random_uniform_with_strategy(client, 5.0, 17.0, output, dtype, strategy, 0)
            });

            let unwritten = values
                .iter()
                .filter(|&&v| !(5.0..17.0).contains(&v))
                .count();

            assert_eq!(
                unwritten, 0,
                "{strategy:?} left {unwritten} values unwritten"
            );
        }
    }

    /// Both scopes draw a normal distribution, and not merely values in range.
    #[test]
    fn every_routine_draws_a_normal_distribution() {
        for strategy in specific_strategies() {
            let values = draw_over_zeros(vec![512, 512], |client, output, dtype| {
                random_normal_with_strategy(client, 0.0, 1.0, output, dtype, strategy, 0)
            });

            assert_normal_respects_68_95_99_rule(&values, 0.0, 1.0);
        }
    }

    /// Neighbouring values are independent under both scopes.
    #[test]
    fn every_routine_draws_independent_neighbours() {
        for strategy in specific_strategies() {
            let values = draw_over_zeros(vec![512, 512], |client, output, dtype| {
                random_bernoulli_with_strategy(client, 0.5, output, dtype, strategy, 0)
            });

            // High bound slightly over 1 so 1.0 is included in the second bin.
            assert_wald_wolfowitz_runs_test(&values, 0., 1.1);
        }
    }

    /// The last run of either scope reaches past the output, and its writes past the end are
    /// masked: every value is still written, and nothing past it.
    #[test]
    fn every_routine_covers_the_overhanging_run() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let shape = vec![100_003];
        let tensor = RandomTensor::new(
            &client,
            TensorHandle::empty(&client, shape.clone(), f32::elem_type_native()).binding(),
            f32::elem_type_native(),
            PrngDistribution::Uniform,
        );
        let plane = PreparedLaunch::prepare_composable(
            &hw,
            tensor.problem(),
            &ScopeSettings::Plane(RandomKernel::default_plane_settings(&hw)),
        )
        .unwrap();
        let unit = PreparedLaunch::prepare_composable(
            &hw,
            tensor.problem(),
            &ScopeSettings::Unit(RandomKernel::default_unit_settings(&hw)),
        )
        .unwrap();
        let plane_concrete = Partitioning::new(
            plane.concrete_space().clone(),
            plane.blueprint().partitioning().levels().to_vec(),
        );
        let unit_concrete = Partitioning::new(
            unit.concrete_space().clone(),
            unit.blueprint().partitioning().levels().to_vec(),
        );
        assert!(
            plane_concrete.overhangs(VALUES) && unit_concrete.overhangs(VALUES),
            "{shape:?} splits evenly into runs on this machine; pick a shape that overhangs"
        );

        for strategy in specific_strategies() {
            let values = draw_over_zeros(shape.clone(), |client, output, dtype| {
                random_uniform_with_strategy(client, 5.0, 17.0, output, dtype, strategy, 0)
            });

            let unwritten = values
                .iter()
                .filter(|&&v| !(5.0..17.0).contains(&v))
                .count();

            assert_eq!(
                unwritten, 0,
                "{strategy:?} left {unwritten} values unwritten"
            );
        }
    }

    /// Each scope named outright, at its default on the test device.
    fn specific_strategies() -> [RandomStrategy; 2] {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        [
            RandomStrategy::Specific(RandomKernel::default_plane(&hw)),
            RandomStrategy::Specific(RandomKernel::default_unit(&hw)),
        ]
    }

    /// Draws over a buffer of zeros under a fixed seed, so a value the launch skips stays at zero
    /// rather than at whatever the allocation held.
    fn draw_over_zeros(
        shape: Vec<usize>,
        launch: impl FnOnce(&Client, TensorBinding, ElemType) -> Result<(), Decline>,
    ) -> Vec<f32> {
        let client = cubecl::test_device().client();
        let dtype = f32::elem_type_native();

        let zeros = vec![0.0f32; shape.iter().product()];
        let output = TensorHandle::new_contiguous(
            shape,
            client.create_from_slice(f32::as_bytes(&zeros)),
            dtype,
        );

        launch(&client, output.clone().binding(), dtype).unwrap();

        let read = client.read_one_unchecked_tensor(output.into_copy_descriptor());

        f32::from_bytes(&read).to_vec()
    }
}
