use std::{
    env, fs,
    io::{BufWriter, Write},
    thread,
};

use flair::{Freq, NoiseMode, forecast};

fn parse_freq(s: &str) -> Freq {
    match s {
        "10S" => Freq::secondly(10).unwrap(),
        "5T" => Freq::minutely(5).unwrap(),
        "10T" => Freq::minutely(10).unwrap(),
        "15T" => Freq::minutely(15).unwrap(),
        "30T" => Freq::minutely(30).unwrap(),
        "H" => Freq::hourly(1).unwrap(),
        "D" => Freq::Daily,
        "W" => Freq::Weekly,
        "M" => Freq::Monthly,
        "Q" => Freq::Quarterly,
        "A" | "Y" => Freq::Yearly,
        other => panic!("unsupported freq {other}"),
    }
}

fn run(line: &str) -> (Vec<f64>, Option<String>) {
    let mut it = line.split(' ');
    let freq = parse_freq(it.next().unwrap());
    let horizon: usize = it.next().unwrap().parse().unwrap();
    let n_samples: usize = it.next().unwrap().parse().unwrap();
    let seed: u64 = it.next().unwrap().parse().unwrap();
    let y: Vec<f64> = it.map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect();
    match forecast(&y, &freq, horizon, n_samples, seed, None, NoiseMode::Bootstrap) {
        Ok((s, _)) => (s.into_iter().flatten().collect(), None),
        Err(e) => {
            let last = y.iter().rev().copied().find(|v| v.is_finite()).unwrap_or(0.0);
            (vec![last; horizon * n_samples], Some(format!("{e:?}")))
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = fs::read_to_string(&args[1]).unwrap();
    let threads: usize = args[3].parse().unwrap();
    let lines: Vec<&str> = input.lines().collect();
    let chunk = lines.len().div_ceil(threads).max(1);
    let results: Vec<(Vec<f64>, Option<String>)> = thread::scope(|s| {
        let handles: Vec<_> = lines
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(|l| run(l)).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut out = BufWriter::new(fs::File::create(&args[2]).unwrap());
    for (i, (v, err)) in results.iter().enumerate() {
        for x in v {
            out.write_all(&x.to_le_bytes()).unwrap();
        }
        if let Some(e) = err {
            eprintln!("item {i}: {e}");
        }
    }
}
