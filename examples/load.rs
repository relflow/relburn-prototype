//! A lean HTTP client for benchmarks: `load <host:port> <requests.jsonl> <count> <connections> [answers]`.
//!
//! Every connection sends its next request once the last was answered. Prints latencies as JSON.

use anyhow::{Context, Result, ensure};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

struct Client {
    stream: TcpStream,
    held: Vec<u8>,
}

impl Client {
    fn ask(&mut self, host: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
        let mut request = format!(
            "POST /predict HTTP/1.1\r\nhost: {host}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        request.extend_from_slice(body);
        self.stream.write_all(&request)?;
        self.held.clear();
        let mut chunk = [0u8; 65536];
        loop {
            let read = self.stream.read(&mut chunk)?;
            ensure!(read > 0, "the server closed the connection");
            self.held.extend_from_slice(&chunk[..read]);
            let Some(end) = self.held.windows(4).position(|four| four == b"\r\n\r\n") else { continue };
            let head = std::str::from_utf8(&self.held[..end])?.to_ascii_lowercase();
            let length = head.lines().find_map(|line| line.strip_prefix("content-length:"));
            let length: usize = length.context("no content-length")?.trim().parse()?;
            if self.held.len() >= end + 4 + length {
                let status = head.split(' ').nth(1).context("no status")?.parse()?;
                return Ok((status, self.held[end + 4..end + 4 + length].to_vec()));
            }
        }
    }
}

/// One request: its number, milliseconds, status and answer.
type Seen = (usize, f64, u16, Vec<u8>);

fn main() -> Result<()> {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let [host, path, count, connections] = &given[..4] else {
        anyhow::bail!("load <host:port> <jsonl> <count> <connections>")
    };
    let text = std::fs::read_to_string(path)?;
    let bodies: Arc<Vec<Vec<u8>>> = Arc::new(text.lines().map(|line| line.as_bytes().to_vec()).collect());
    let (count, connections): (usize, usize) = (count.parse()?, connections.parse()?);
    let next = Arc::new(AtomicUsize::new(0));
    let start = Instant::now();
    let workers = (0..connections).map(|_| {
        let (host, bodies, next) = (host.clone(), bodies.clone(), next.clone());
        thread::spawn(move || -> Result<Vec<Seen>> {
            let stream = TcpStream::connect(&host)?;
            stream.set_nodelay(true)?;
            let mut client = Client { stream, held: Vec::new() };
            let mut seen = Vec::new();
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                if at >= count {
                    return Ok(seen);
                }
                let begun = Instant::now();
                let (status, answer) = client.ask(&host, &bodies[at % bodies.len()])?;
                seen.push((at, begun.elapsed().as_secs_f64() * 1e3, status, answer));
            }
        })
    });
    let workers: Vec<_> = workers.collect();
    let mut seen = Vec::with_capacity(count);
    for worker in workers {
        seen.extend(worker.join().expect("a client thread")?);
    }
    let seconds = start.elapsed().as_secs_f64();
    let failed = seen.iter().filter(|(_, _, status, _)| *status != 200).count();
    seen.sort_by_key(|(at, ..)| *at);
    if let Some(path) = given.get(4) {
        let lines: Vec<u8> =
            seen.iter().take(bodies.len()).flat_map(|(.., answer)| [answer.as_slice(), b"\n"].concat()).collect();
        std::fs::write(path, lines)?;
    }
    let mut times: Vec<f64> = seen.iter().map(|(_, time, ..)| *time).collect();
    times.sort_by(f64::total_cmp);
    let at = |share: f64| times[((times.len() - 1) as f64 * share).round() as usize];
    println!(
        "{{\"p50\": {:.4}, \"p90\": {:.4}, \"p99\": {:.4}, \"mean\": {:.4}, \"rate\": {:.1}, \"failed\": {failed}}}",
        at(0.5),
        at(0.9),
        at(0.99),
        times.iter().sum::<f64>() / times.len() as f64,
        count as f64 / seconds
    );
    Ok(())
}
