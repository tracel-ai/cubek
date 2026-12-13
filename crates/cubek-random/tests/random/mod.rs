mod normal {
    mod f32 {
        type TestDType = f32;
        include!("normal.rs");
    }
    mod f16 {
        type TestDType = half::f16;
        include!("normal.rs");
    }
}

mod bernoulli {
    type TestDType = f32;
    include!("bernoulli.rs");
}

mod uniform {
    type TestDType = f32;

    include!("uniform.rs");
}

mod uniform_upper_bound {
    mod f32 {
        type TestDType = f32;
        include!("uniform_upper_bound.rs");
    }
    mod f16 {
        type TestDType = half::f16;
        include!("uniform_upper_bound.rs");
    }
}
