use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use std::fs::File;
use std::io::Write;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let n = 100;
    let dim = 10;
    let n_clusters = 5;
    let cluster_size = n / n_clusters;

    let mut data = vec![0.0f32; n * dim];
    for c in 0..n_clusters {
        let center: Vec<f32> = (0..dim)
            .map(|_| Normal::new(0.0, 4.0).unwrap().sample(&mut rng) as f32)
            .collect();
        for i in 0..cluster_size {
            let idx = c * cluster_size + i;
            for d in 0..dim {
                data[idx * dim + d] =
                    center[d] + Normal::new(0.0, 1.0).unwrap().sample(&mut rng) as f32;
            }
        }
    }

    let mut file = File::create("test_data.csv").unwrap();
    for i in 0..n {
        write!(file, "cell_{}", i).unwrap();
        for d in 0..dim {
            write!(file, ",{}", data[i * dim + d]).unwrap();
        }
        writeln!(file).unwrap();
    }
    println!("Created test_data.csv with {} cells x {}", n, dim);
}
