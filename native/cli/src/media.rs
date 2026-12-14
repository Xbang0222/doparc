//! Decode an ordinary local file, never a URL or a playlist. No shell interpolation.
//! Keep the resampled stream in an anonymous file so analysis memory depends on window size.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;

use doparc_core::SAMPLE_RATE;

const FORMATS: &str = "wav,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,mp3,flac,ogg,opus,aiff,asf,amr,caf,mpeg,mpegts,avi";
const MAX_BYTES: u64 = 24 * 3600 * SAMPLE_RATE as u64 * 4;

pub struct Audio {
    pub samples: usize,
    file: Mutex<File>,
}

impl Audio {
    pub fn decode(input: &Path) -> Result<Self, &'static str> {
        let path = input
            .canonicalize()
            .map_err(|_| "cannot read local input")?;
        if !path.is_file() {
            return Err("expected a local regular file");
        }
        let mut file = tempfile::tempfile().map_err(|_| "cannot create private scratch file")?;
        let mut child = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FORMATS,
                "-xerror",
                "-i",
            ])
            .arg(path)
            .args([
                "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "8000", "-f", "f32le",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "cannot start FFmpeg. Install ffmpeg on PATH")?;
        let bytes = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("missing pipe"))
            .and_then(|pipe| io::copy(&mut pipe.take(MAX_BYTES + 1), &mut file));
        if !matches!(bytes, Ok(n) if n<=MAX_BYTES) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(if bytes.is_err() {
                "could not write temporary audio"
            } else {
                "split inputs longer than 24 hours"
            });
        }
        let n = bytes.map_err(|_| "decode error")?;
        if !child.wait().is_ok_and(|s| s.success()) || n == 0 || n % 4 != 0 {
            return Err("could not decode the first audio stream");
        }
        Ok(Self {
            samples: (n / 4) as usize,
            file: Mutex::new(file),
        })
    }

    pub fn read(&self, span: Range<usize>) -> Result<Vec<f32>, &'static str> {
        if span.start >= span.end || span.end > self.samples || span.len() > 210 * SAMPLE_RATE {
            return Err("invalid audio window");
        }
        let mut data = vec![0u8; span.len() * 4];
        {
            let mut file = self.file.lock().map_err(|_| "audio stream unavailable")?;
            file.seek(SeekFrom::Start(span.start as u64 * 4))
                .and_then(|_| file.read_exact(&mut data))
                .map_err(|_| "incomplete decoded audio")?;
        }
        Ok(data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}
