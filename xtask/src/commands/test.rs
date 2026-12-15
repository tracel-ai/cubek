use tracel_xtask::prelude::*;

#[macros::extend_command_args(TestCmdArgs, Target, TestSubCommand)]
pub struct CubeKTestCmdArgs {
    /// Build in CI mode which excludes unsupported crates.
    #[arg(long)]
    pub ci: bool,
}

pub(crate) fn handle_command(
    args: CubeKTestCmdArgs,
    _env: Environment,
    _context: Context,
) -> anyhow::Result<()> {
    let backends: &[&str] = if args.ci {
        &["cubecl/cpu"]
    } else {
        &["cubecl/wgpu", "cubecl/cpu"]
    };
    for backend in backends {
        build_helpers::custom_crates_tests(
            vec![
                "cubek-attention",
                "cubek-convolution",
                "cubek-fft",
                "cubek-interpolate",
                "cubek-matmul",
                "cubek-pool",
                "cubek-quant",
                "cubek-random",
                "cubek-reduce",
                "cubek-rms-norm",
                "cubek-sort",
                "cubek-std",
                "cubek-swiglu",
                "cubek-test-utils",
            ],
            vec!["--features", backend],
            None,
            None,
            &format!("Test on backend {backend:?}"),
        )?;

        // The random family's accuracy tests live with its microkernels, which no crate above
        // runs, behind a feature off by default: its unit tests alone, the family alone.
        let random = format!("std,random,{backend}");
        build_helpers::custom_crates_tests(
            vec!["cubek-microkernel"],
            vec!["--lib", "--no-default-features", "--features", &random],
            None,
            None,
            &format!("Test cubek-microkernel's random family, backend {backend:?}"),
        )?;

        // The sort family's order tests live with its microkernels, which cubek-sort's tests do
        // not run, behind a feature off by default: its unit tests alone, the family alone.
        let sort = format!("std,sort,{backend}");
        build_helpers::custom_crates_tests(
            vec!["cubek-microkernel"],
            vec!["--lib", "--no-default-features", "--features", &sort],
            None,
            None,
            &format!("Test cubek-microkernel's sort family, backend {backend:?}"),
        )?;

        // The seam: cubek-matmul must build and pass with either architecture alone, or the
        // cfg attributes rot. Tiled alone builds every target and runs the tests whose kernel
        // the auto strategy picks; its routine tests are the default pass's. The
        // multi-level-only pass proves multi-level never grew a tile-DSL dependency.
        let tiled = format!("std,tiled,{backend}");
        for (scope, targets) in [
            ("unit tests", vec!["--lib"]),
            ("auto strategy tests", vec!["--test", "lib", "matmul::"]),
            ("every target", vec!["--all-targets", "--no-run"]),
        ] {
            let mut args = vec!["--no-default-features", "--features", &tiled];
            args.extend(targets);
            build_helpers::custom_crates_tests(
                vec!["cubek-matmul"],
                args,
                None,
                None,
                &format!("Test cubek-matmul's {scope} on tiled alone, backend {backend:?}"),
            )?;
        }
        let multi_level = format!("std,multi-level,{backend}");
        build_helpers::custom_crates_tests(
            vec!["cubek-matmul"],
            vec!["--no-default-features", "--features", &multi_level],
            None,
            None,
            &format!("Test cubek-matmul on multi-level alone, backend {backend:?}"),
        )?;
    }
    Ok(())
}
