//! Exercise the actual executable rather than calling the library in the test process.

use std::process::Command;

fn exe() -> Command {
    Command::new(env!("CARGO_BIN_EXE_doparc"))
}

#[test]
fn demo_without_interpreter_or_media_programs() {
    let response = exe()
        .env_clear()
        .env("PATH", "")
        .args(["demo", "--json"])
        .output()
        .unwrap();
    assert!(response.status.success());
    let data: serde_json::Value = serde_json::from_slice(&response.stdout).unwrap();
    assert_eq!(data["schema"], "doparc.scan/1");
    assert_eq!(data["candidates"], 1);
    assert_eq!(data["synthetic"], true);
    assert_eq!(data["windows"][0]["candidate"], true);
    assert_eq!(data["windows"][1]["candidate"], false);
    assert_eq!(data["windows"][1]["tracks"][0]["supported_frames"], 0);
    assert!(data["windows"][0]["tracks"][0]
        .get("frequency_hz")
        .is_none());
}

#[test]
fn existing_output_is_untouched_and_missing_input_is_redacted() {
    let temporary = tempfile::tempdir().unwrap();
    let output = temporary.path().join("previous.json");
    std::fs::write(&output, "keep the old file").unwrap();
    assert!(!exe()
        .args(["demo", "--out"])
        .arg(&output)
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(
        std::fs::read_to_string(output).unwrap(),
        "keep the old file"
    );
    let error = exe()
        .args(["scan", "https://example.invalid/secret-recording.wav"])
        .output()
        .unwrap();
    assert!(!error.status.success());
    assert!(!String::from_utf8_lossy(&error.stderr).contains("secret-recording"));
    assert!(error.stdout.is_empty());
    for jobs in ["0", "17"] {
        assert!(!exe()
            .args(["scan", "-j", jobs, "missing"])
            .output()
            .unwrap()
            .status
            .success());
    }
}

#[test]
fn file_output_can_include_a_consistent_trace() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("test.json");
    let response = exe()
        .args(["demo", "--curves", "--out"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(response.status.success());
    assert!(response.stdout.is_empty());
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for section in doc["windows"].as_array().unwrap() {
        let trace = &section["tracks"][0];
        let n = trace["frames"].as_u64().unwrap() as usize;
        assert_eq!(trace["observed"].as_array().unwrap().len(), n);
        assert_eq!(trace["frequency_hz"].as_array().unwrap().len(), n);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(file).unwrap().permissions().mode() & 0o077,
            0
        );
    }
}

#[test]
#[ignore = "requires ffmpeg, run with make rust-check"]
fn actual_audio_video_and_truncated_input() {
    let folder = tempfile::tempdir().unwrap();
    let dir = folder.path();
    for (name, length) in [("private silence.wav", "12"), ("short.wav", "3")] {
        assert!(Command::new("ffmpeg")
            .current_dir(dir)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=stereo",
                "-t",
                length,
                name
            ])
            .status()
            .unwrap()
            .success());
    }
    let status = Command::new("ffmpeg")
        .current_dir(dir)
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=5:duration=12",
            "-i",
            "private silence.wav",
            "-metadata",
            "title=private title",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "test.mp4",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let scan = |jobs| {
        exe()
            .current_dir(dir)
            .args([
                "scan",
                "--json",
                "-j",
                jobs,
                "private silence.wav",
                "test.mp4",
            ])
            .output()
            .unwrap()
    };
    let one = scan("1");
    let multi = scan("4");
    assert!(one.status.success() && multi.status.success());
    assert_eq!(one.stdout, multi.stdout);
    let text = String::from_utf8(one.stdout).unwrap();
    assert!(!text.contains("private"));
    let report: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(report["input_count"], 2);
    assert_eq!(report["candidates"], 0);
    assert_eq!(report["synthetic"], false);
    std::fs::write(dir.join("broken.wav"), b"RIFF").unwrap();
    for invalid in ["short.wav", "broken.wav"] {
        let attempt = exe()
            .current_dir(dir)
            .args(["scan", "--out", "error.json", invalid])
            .output()
            .unwrap();
        assert!(!attempt.status.success());
        assert!(!dir.join("error.json").exists());
    }
}
