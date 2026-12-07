//! Large dataset benchmark for MILK

use milk_rs::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use std::time::Instant;

fn generate_mixture(n: usize, dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = Normal::new(0.0, 1.0).unwrap();
    let centres: Vec<f32> = (0..k * dim).map(|_| 8.0 * rng.random::<f32>()).collect();
    (0..n)
        .flat_map(|_| {
            let c = rng.random_range(0..k);
            (0..dim)
                .map(|j| centres[c * dim + j] + noise.sample(&mut rng) as f32)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn main() {
    let sizes = vec![
        (1_000, 10),
        (10_000, 30),
        (100_000, 50),
        // (500_000, 50), // Too large for quick test
    ];

    for (n, dim) in sizes {
        println!("\n=== n={}, dim={} ===", n, dim);
        let data = generate_mixture(n, dim, 8, 42);

        for metric in [MilkDist::Euclidean, MilkDist::Cosine, MilkDist::Correlation] {
            let start = Instant::now();
            let tree = milk_tree(&data, n, dim, metric, 1.0, 1, None, true).unwrap();
            let elapsed = start.elapsed();
            println!(
                "  {:?}: {} levels, {} nodes, {:.3}s",
                metric,
                tree.levels.len(),
                tree.n_nodes(),
                elapsed.as_secs_f64()
            );
        }
    }
}
