//! MILK run plus 2D tree layout on a MILK-format CSV (id column, no header).
//! Writes one row per node of the collapsed tree: `node,parent_row,x,y`, with
//! -1 for the parent of a root.
//!
//! `cargo run --release --features layout --example layout -- <csv> <out.csv> [metric] [percentile]`

use milk_rs::prelude::*;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (path, out) = (&args[1], &args[2]);
    let metric = parse_milk_dist(args.get(3).map_or("euclidean", |s| s.as_str())).unwrap();
    let percentile: f64 = args.get(4).map_or(1.0, |s| s.parse().expect("percentile"));

    let text = std::fs::read_to_string(path).expect("read csv");
    let rows: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let data: Vec<f32> = rows
        .iter()
        .flat_map(|l| l.split(',').skip(1))
        .map(|v| v.parse().expect("float"))
        .collect();
    let (n, dim) = (rows.len(), data.len() / rows.len());

    let tree = milk_tree(&data, n, dim, metric, percentile, 1, None, Verbosity::Quiet).unwrap();
    let layout = milk_layout(&tree, None, Verbosity::Detailed).unwrap();

    let mut w = std::io::BufWriter::new(std::fs::File::create(out).expect("create"));
    writeln!(w, "node,parent_row,x,y").unwrap();
    for ((&node, &p), xy) in layout
        .node
        .iter()
        .zip(&layout.parent)
        .zip(layout.coords.as_chunks::<2>().0)
    {
        let p = if p == NO_NODE { -1 } else { p as i64 };
        writeln!(w, "{node},{p},{},{}", xy[0], xy[1]).unwrap();
    }
}
