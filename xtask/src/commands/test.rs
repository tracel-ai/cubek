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
                "cubek-std",
                "cubek-swiglu",
                "cubek-test-utils",
            ],
            vec!["--features", backend],
            None,
            None,
            &format!("Test on backend {backend:?}"),
        )?;

        // The map family's PRNG and procedural-filter unit tests live with its microkernels,
        // behind a feature off by default: its unit tests alone, the family alone.
        let map = format!("std,map,{backend}");
        build_helpers::custom_crates_tests(
            vec!["cubek-microkernel"],
            vec!["--lib", "--no-default-features", "--features", &map],
            None,
            None,
            &format!("Test cubek-microkernel's map family, backend {backend:?}"),
        )?;
    }
    Ok(())
}
