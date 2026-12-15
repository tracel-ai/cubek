//! The row tests every routine runs, written once over the strategy that names it and the longest
//! row it sorts.

macro_rules! rows {
    ($strategy:expr) => {
        rows!($strategy, usize::MAX);
    };
    ($strategy:expr, $capacity:expr) => {
        fn strategy() -> cubek_sort::kernels::SortStrategy {
            $strategy
        }

        fn capacity() -> usize {
            $capacity
        }

        #[test]
        fn sorts_rows_along_last_axis() {
            for descending in [false, true] {
                crate::sort::matches_reference(&[4, 1000], 1, descending, strategy());
            }
        }

        #[test]
        fn sorts_along_a_middle_axis() {
            for descending in [false, true] {
                crate::sort::matches_reference(&[3, 37, 5], 1, descending, strategy());
            }
        }

        #[test]
        fn sorts_rows_of_every_awkward_length() {
            for (n, descending) in [1, 2, 3, 31, 33, 1025]
                .into_iter()
                .flat_map(|n| [(n, false), (n, true)])
            {
                crate::sort::matches_reference(&[2, n], 1, descending, strategy());
            }
        }

        #[test]
        fn sorts_rows_of_length_one() {
            for descending in [false, true] {
                crate::sort::matches_reference(&[3, 1], 1, descending, strategy());
                crate::sort::matches_reference(&[1, 4], 0, descending, strategy());
            }
        }

        #[test]
        fn descending_puts_nan_first() {
            let nan = f32::NAN;
            let (values, indices) =
                crate::sort::run(&[5], 0, true, vec![1.0, nan, -2.0, nan, 0.0], strategy());
            assert!(
                crate::sort::same_values(&values, &[nan, nan, 1.0, 0.0, -2.0]),
                "{values:?}"
            );
            assert_eq!(indices, [1, 3, 0, 4, 2]);
        }

        #[test]
        fn ascending_puts_nan_last() {
            let nan = f32::NAN;
            let (values, indices) =
                crate::sort::run(&[5], 0, false, vec![1.0, nan, -2.0, nan, 0.0], strategy());
            assert!(
                crate::sort::same_values(&values, &[-2.0, 0.0, 1.0, nan, nan]),
                "{values:?}"
            );
            assert_eq!(indices, [2, 4, 0, 1, 3]);
        }

        #[test]
        fn ties_keep_lower_index_first() {
            let row = vec![2.0, 1.0, 2.0, 1.0];
            let (_, ascending) = crate::sort::run(&[4], 0, false, row.clone(), strategy());
            assert_eq!(ascending, [1, 3, 0, 2]);
            let (_, descending) = crate::sort::run(&[4], 0, true, row, strategy());
            assert_eq!(descending, [0, 2, 1, 3]);
        }

        #[test]
        fn values_only_matches_with_indices() {
            use crate::sort::{F32, U32, sort_on_device};
            let shape = [3, 33];
            let data = crate::sort::random_data(&shape);
            let sort =
                |index| sort_on_device(&shape, 1, false, data.clone(), F32, index, strategy());
            let (alone, none) = sort(None).unwrap();
            let (beside, _) = sort(Some(U32)).unwrap();
            assert!(none.is_none());
            assert!(crate::sort::same_values(&alone, &beside));
            let (want, _) = crate::sort::reference(&shape, 1, false, &data);
            assert!(crate::sort::same_values(&alone, &want));
        }

        #[test]
        fn sorts_a_permuted_input() {
            use crate::sort::{F32, U32, sort_binding};
            let data = crate::sort::random_data(&[5, 7]);
            let mut input = cubek_test_utils::TestInput::builder(crate::sort::client(), vec![5, 7])
                .dtype(F32)
                .custom(data.clone())
                .generate_without_host_data()
                .binding();
            input.shape = [7usize, 5].into_iter().collect();
            input.strides = [1usize, 7].into_iter().collect();
            let transposed: Vec<f32> = (0..7 * 5).map(|i| data[(i % 5) * 7 + i / 5]).collect();
            for descending in [false, true] {
                let (values, indices) = sort_binding(
                    &[7, 5],
                    1,
                    descending,
                    input.clone(),
                    F32,
                    Some(U32),
                    strategy(),
                )
                .unwrap();
                let (want_values, want_indices) =
                    crate::sort::reference(&[7, 5], 1, descending, &transposed);
                assert!(
                    crate::sort::same_values(&values, &want_values),
                    "{values:?}"
                );
                let indices: Vec<u32> = indices.unwrap().into_iter().map(|i| i as u32).collect();
                assert_eq!(indices, want_indices);
            }
        }

        #[test]
        fn int_and_index_dtypes() {
            use crate::sort::{I32, I64, sort_on_device};
            let features = crate::sort::client().properties().features.clone();
            if !features.supports_type(I64) {
                eprintln!("skipped: the test device stores no i64");
                return;
            }
            let data = vec![5.0, -3.0, 0.0, -3.0];
            let (values, indices) =
                sort_on_device(&[4], 0, false, data, I32, Some(I64), strategy()).unwrap();
            assert_eq!(values, [-3.0, -3.0, 0.0, 5.0]);
            assert_eq!(indices.unwrap(), [1, 3, 2, 0]);
        }

        #[test]
        fn empty_rows_launch_nothing() {
            let client = crate::sort::client();
            let empty = |dtype| {
                cubecl::std::tensor::TensorHandle::empty(&client, vec![3, 0], dtype).binding()
            };
            let sorted = cubek_sort::sort_with_strategy(
                &client,
                empty(crate::sort::F32),
                empty(crate::sort::F32),
                Some((empty(crate::sort::U32), crate::sort::U32)),
                1,
                false,
                crate::sort::F32,
                strategy(),
            );
            assert!(sorted.is_ok(), "{sorted:?}");
        }

        #[test]
        fn ties_and_nans_match_reference() {
            use crate::sort::{F32, U32, matches_reference_in, tie_data, tie_lengths};
            for n in tie_lengths().into_iter().filter(|&n| n <= capacity()) {
                let data = tie_data(2 * n, 5, 0.0, F32);
                matches_reference_in(&[2, n], &data, F32, U32, strategy());
            }
        }

        #[test]
        fn every_dtype_matches_reference() {
            use crate::sort::{
                F32, INDEX_TYPES, VALUE_TYPES, dtype_lengths, matches_reference_in, stores,
                tie_data,
            };
            let cases = VALUE_TYPES
                .iter()
                .enumerate()
                .map(|(i, &element)| (element, INDEX_TYPES[i % INDEX_TYPES.len()]))
                .chain(INDEX_TYPES.map(|index| (F32, index)));
            for n in dtype_lengths().into_iter().filter(|&n| n <= capacity()) {
                for (element, index) in cases.clone() {
                    if stores(element) && stores(index) {
                        let data = tie_data(2 * n, 97, 48.0, element);
                        matches_reference_in(&[2, n], &data, element, index, strategy());
                    }
                }
            }
        }

        #[test]
        fn indices_decline_rows_their_element_cannot_count() {
            use crate::sort::{
                F32, I8, U8, matches_reference_in, sort_on_device, stores, tie_data,
            };
            for (index, n) in [(U8, 257), (I8, 129), (F32, 2)] {
                let sorted = sort_on_device(
                    &[1, n],
                    1,
                    false,
                    vec![0.0; n],
                    F32,
                    Some(index),
                    strategy(),
                );
                assert!(
                    matches!(sorted, Err(cubecl::tile::launch::Decline::Unserved { .. })),
                    "{index:?} indices of {n} positions: {sorted:?}"
                );
            }
            for (index, n) in [(U8, 256), (I8, 128)] {
                if n <= capacity() && stores(index) {
                    let data = tie_data(n, 5, 0.0, F32);
                    matches_reference_in(&[1, n], &data, F32, index, strategy());
                }
            }
        }
    };
}
