//! Standalone, local acoustic screening. The research search remains a separate step.
mod html;
mod media;

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};
use doparc_core::{scan, windows, Scan, SAMPLE_RATE};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Parser)]
#[command(
    version,
    about = "Check local audio for falling tones. No location or flight is inferred."
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
    /// Write structured JSON to stdout. Input paths and wall-clock times are omitted.
    #[arg(long, global = true)]
    json: bool,
    /// Render a self-contained interactive HTML report with observed tones and fits.
    #[arg(long, global = true, conflicts_with_all = ["json", "curves"])]
    html: bool,
    /// Write a new file (JSON by default). Never overwrite existing work.
    #[arg(long, global = true, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Include observed-frame masks and fitted frequency tracks. Keep them private.
    #[arg(long, global = true)]
    curves: bool,
}

#[derive(Subcommand)]
enum Action {
    /// Check a synthetic descending tone and silence, with no media dependencies.
    Demo,
    /// Inspect the first audio stream in one or more local files using FFmpeg.
    Scan(Inputs),
}

#[derive(Args)]
struct Inputs {
    /// Local WAV, MP3, FLAC, MP4, MOV or another supported media file.
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Recheck weak long windows with fixed 30 s excerpts.
    #[arg(long)]
    recover_short: bool,
    /// Concurrent workers. Defaults to available CPUs, capped at four.
    #[arg(short='j',long,value_parser=clap::value_parser!(u16).range(1..=16))]
    jobs: Option<u16>,
}

#[derive(Serialize)]
struct Report {
    schema: &'static str,
    version: &'static str,
    synthetic: bool,
    input_count: usize,
    candidates: usize,
    windows: Vec<Window>,
}

#[derive(Serialize)]
struct Window {
    file: usize,
    start_s: f64,
    #[serde(flatten)]
    details: Scan,
}

fn scan_file(
    idx: usize,
    path: &Path,
    batch: bool,
    recover: bool,
    curves: bool,
) -> Result<Vec<Window>, String> {
    let fail = |e: &str| format!("input {idx}: {e}");
    let audio = media::Audio::decode(path).map_err(fail)?;
    let ranges: Vec<_> = windows(audio.samples, batch).collect();
    if ranges.is_empty() {
        return Err(fail("at least 10 seconds of audio required"));
    }
    ranges
        .into_par_iter()
        .map(|span| {
            let start_s = span.start as f64 / SAMPLE_RATE as f64;
            let pcm = audio.read(span).map_err(fail)?;
            let mut details = scan(&pcm, recover).map_err(fail)?;
            if !curves {
                details.omit_curves();
            }
            Ok(Window {
                file: idx,
                start_s,
                details,
            })
        })
        .collect()
}

fn files(args: &Inputs, curves: bool) -> Result<Vec<Window>, String> {
    let jobs = args.jobs.map(usize::from).unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4)
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|_| "unable to start analysis workers")?;
    // Collect in input order regardless of when each worker finishes.
    let parts: Result<Vec<_>, _> = pool.install(|| {
        args.files
            .par_iter()
            .enumerate()
            .map(|(i, p)| scan_file(i + 1, p, args.files.len() > 1, args.recover_short, curves))
            .collect()
    });
    Ok(parts?.into_iter().flatten().collect())
}

fn demo(curves: bool) -> Result<Vec<Window>, String> {
    let mut phase = 0f64;
    let mut samples = vec![0f32; 32 * SAMPLE_RATE];
    // Independent example input. The model has no access to this generator.
    for (i, x) in samples.iter_mut().enumerate() {
        let t = i as f64 / SAMPLE_RATE as f64 - 16.0;
        let hz = 300. - 70. * t / (t * t + 16.).sqrt();
        phase += std::f64::consts::TAU * hz / SAMPLE_RATE as f64;
        *x = (0.42 * phase.sin() + 0.16 * (2. * phase).sin()) as f32;
    }
    let mut cases = Vec::new();
    for file in 1..=2 {
        let mut details = scan(&samples, false)?;
        if !curves {
            details.omit_curves();
        }
        cases.push(Window {
            file,
            start_s: 0.,
            details,
        });
        samples.fill(0.);
    }
    Ok(cases)
}

fn write_report(mut dest: impl Write, report: &Report, html: bool) -> Result<(), String> {
    if html {
        return html::render(&mut dest, report)
            .and_then(|_| dest.flush())
            .map_err(|_| "could not write HTML report".into());
    }
    serde_json::to_writer(&mut dest, report).map_err(|_| "could not encode or write report")?;
    writeln!(dest)
        .and_then(|_| dest.flush())
        .map_err(|_| "could not finish report".into())
}

fn save(path: &Path, report: &Report, html: bool) -> Result<(), String> {
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(folder)
        .map_err(|_| "cannot create output in this directory")?;
    write_report(temp.as_file_mut(), report, html)?;
    temp.persist_noclobber(path)
        .map_err(|_| "choose a writable, unused output path")?;
    Ok(())
}

fn run(cli: Cli) -> Result<(), String> {
    if cli.out.as_deref().is_some_and(Path::exists) {
        return Err("output already exists".into());
    }
    let include_trace = cli.curves || cli.html;
    let (synthetic, input_count, windows) = match &cli.command {
        Action::Demo => (true, 2, demo(include_trace)?),
        Action::Scan(args) => (false, args.files.len(), files(args, include_trace)?),
    };
    let candidates = windows.iter().filter(|w| w.details.candidate).count();
    let report = Report {
        schema: "doparc.scan/1",
        version: env!("CARGO_PKG_VERSION"),
        synthetic,
        input_count,
        candidates,
        windows,
    };
    if let Some(path) = &cli.out {
        return save(path, &report, cli.html);
    }
    let mut out = io::stdout().lock();
    if cli.json || cli.curves || cli.html {
        return write_report(&mut out, &report, cli.html);
    }
    let mut summary =
        String::from("Doparc · audio screening only. No flight or location confirmed.\n");
    if synthetic {
        summary.push_str("Synthetic controls: 1 descending tone, 2 silence.\n");
    }
    for window in &report.windows {
        let result = &window.details;
        let best = &result.tracks[0];
        let label = if result.candidate {
            format!("review tone {:.1} -> {:.1} Hz", best.first_hz, best.last_hz)
        } else {
            String::from("insufficient evidence")
        };
        summary.push_str(&format!(
            "Input {} · {:.2}–{:.2} s · {} · {}/{} supported frames\n",
            window.file,
            window.start_s,
            window.start_s + result.duration_s,
            label,
            best.supported_frames,
            best.frames
        ));
    }
    out.write_all(summary.as_bytes())
        .map_err(|_| "could not write output".into())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("doparc: {message}");
            ExitCode::FAILURE
        }
    }
}
