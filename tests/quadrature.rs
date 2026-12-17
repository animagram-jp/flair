use flair::double_exponential::integrate;
use quadrature::double_exponential as reference;

fn assert_matches_reference<F>(label: &str, f: F, a: f64, b: f64, eps: f64)
where
    F: Fn(f64) -> f64,
{
    let o = integrate(&f, a, b, eps);
    let r = reference::integrate(&f, a, b, eps);
    assert_eq!(
        o.num_function_evaluations, r.num_function_evaluations,
        "{label}: evaluations flair={} quadrature={}",
        o.num_function_evaluations, r.num_function_evaluations
    );
    assert_eq!(
        o.integral.to_bits(),
        r.integral.to_bits(),
        "{label}: integral flair={:e} quadrature={:e}",
        o.integral,
        r.integral
    );
    assert_eq!(
        o.error_estimate.to_bits(),
        r.error_estimate.to_bits(),
        "{label}: error_estimate flair={:e} quadrature={:e}",
        o.error_estimate,
        r.error_estimate
    );
}

#[test]
fn integrate_matches_quadrature() {
    let cases: [(&str, fn(f64) -> f64, f64, f64, f64); 9] = [
        ("constant", |_| 0.5, -1.0, 1.0, 1e-14),
        ("exp_power", |x| (-x / 5.0).exp() * x.powf(-1.0 / 3.0), 0.0, 10.0, 1e-6),
        ("polynomial_power", |x| (1.0 - x).powf(5.0) * x.powf(-1.0 / 3.0), 0.0, 1.0, 1e-6),
        (
            "wide_interval",
            |x| (-x / 5000.0).exp() * (x / 1000.0).powf(-1.0 / 3.0),
            0.0,
            10000.0,
            1e-6,
        ),
        ("endpoint_singularity", |x| (1.0 - x).powf(0.99), 0.0, 1.0, 1e-6),
        ("kink", |x| x.abs(), -1.0, 1.0, 1e-6),
        ("double_kink", |x| (0.5 - x.abs()).abs(), -1.0, 1.0, 1e-6),
        ("circle", |x| (1.0 - x.powi(2)).sqrt().abs(), -1.0, 1.0, 1e-6),
        ("shifted_circle", |x| ((1.0 - x.powi(2)).sqrt() - 0.7).abs(), -1.0, 1.0, 1e-4),
    ];
    for (label, f, a, b, eps) in cases {
        assert_matches_reference(label, f, a, b, eps);
    }
}

#[test]
fn integrate_matches_quadrature_on_marchenko_pastur_density() {
    for beta in [0.05f64, 0.1, 0.25, 0.5, 0.75, 1.0] {
        let sb = beta.sqrt();
        let y_minus = (1.0 - sb) * (1.0 - sb);
        let y_plus = (1.0 + sb) * (1.0 + sb);
        let density = |x: f64| {
            let num = (y_plus - x) * (x - y_minus);
            if num <= 0.0 { 0.0 } else { num.sqrt() / (x * beta) }
        };
        let uppers: Vec<f64> =
            (1..=9).map(|i| y_minus + (y_plus - y_minus) * i as f64 / 10.0).collect();
        for m in uppers.into_iter().chain([y_plus]) {
            assert_matches_reference(&format!("beta={beta} m={m}"), density, y_minus, m, 1e-8);
        }
    }
}
