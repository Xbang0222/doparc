//! Static document with local CSS controls. No input paths, embedded media or scripts.
use std::io::{self, Write};

use doparc_core::Track;

use crate::{Report, Window};

fn plot(output: &mut impl Write, window: &Window, track: &Track) -> io::Result<()> {
    let s = &window.details;
    let origin = window.start_s + s.local_start_s.unwrap_or(0.);
    let last = track.frames - 1;
    let time = |i: usize| s.first_frame_s + s.frame_step_s * i as f64;
    let x = |i: usize| 1000. * i as f64 / last as f64;
    let points = track
        .frequency_hz
        .iter()
        .enumerate()
        .filter(|(i, _)| track.observed[*i]);
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for (_, &hz) in points.clone() {
        low = low.min(hz);
        high = high.max(hz);
    }
    if let Some(fit) = &track.fit {
        for t in [time(0), time(last)] {
            let f = fit.predicted_hz(t);
            low = low.min(f);
            high = high.max(f);
        }
    }
    let margin = ((high - low) * 0.1).max(4.);
    low = (low - margin).floor().max(0.);
    high = (high + margin).ceil();
    let y = |hz: f64| 200. * (high - hz) / (high - low);
    write!(
        output,
        r#"<div class="plot"><div class="key"><span class="tick">有声音支持</span>"#
    )?;
    if track.fit.is_some() {
        write!(output, r#"<span class="dashed">匀速直线拟合</span>"#)?;
    }
    write!(
        output,
        r#"</div><figure><div class="axes"><div class="ys">"#
    )?;
    for i in 0..=4 {
        let f = high - (high - low) * i as f64 / 4.;
        write!(output, "<span>{f:.0} Hz</span>")?;
    }
    write!(
        output,
        r#"</div><svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="横轴为录音相对时间，纵轴为音调频率。测得的有效帧共 {} 个。" viewBox="0 0 1000 200" preserveAspectRatio="none"><path class="grid" d="M0 0H1000 M0 50H1000 M0 100H1000 M0 150H1000 M0 200H1000"/>"#,
        track.supported_frames
    )?;
    if let Some(fit) = &track.fit {
        write!(output, r#"<polyline class="model" points=""#)?;
        for i in 0..=last {
            write!(output, "{:.2},{:.2} ", x(i), y(fit.predicted_hz(time(i))))?;
        }
        write!(output, "\"/>")?;
    }
    write!(
        output,
        r##"<path fill="none" stroke="#007b74" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke" d=""##
    )?;
    for (i, &hz) in points {
        write!(output, "M{:.2} {:.2}h.01 ", x(i), y(hz))?;
    }
    write!(output, r#""/></svg><div class="xs">"#)?;
    for i in 0..=4 {
        let t = origin + time(0) + (time(last) - time(0)) * i as f64 / 4.;
        write!(output, "<span>{t:.2} s</span>")?;
    }
    write!(output, "</div></div></figure></div>")
}

fn show(output: &mut impl Write, window: &Window, track: &Track) -> io::Result<()> {
    if track.supported_frames == 0 {
        return write!(
            output,
            r#"<p class="empty">没有足够的音调信号。{} 个分析帧中没有一帧达到支持条件。</p>"#,
            track.frames
        );
    }
    plot(output, window, track)?;
    let change = 100. * track.fall;
    let label = if change >= 0. {
        "音调下降"
    } else {
        "音调上升"
    };
    write!(
        output,
        r#"<div class="metrics"><div><span>{label}</span><strong>{:.1}%</strong></div><div><span>支持帧</span><strong>{} / {}</strong></div><div><span>曲线评分</span><strong>{:.2}</strong></div></div>"#,
        change.abs(),
        track.supported_frames,
        track.frames,
        track.curve_quality
    )?;
    if let Some(fit) = &track.fit {
        write!(
            output,
            r#"<p class="note">拟合相对均方根误差 {:.2}%。横轴为文件内时间，只展示用于筛选的中段。</p>"#,
            100. * fit.relative_rms
        )
    } else {
        write!(
            output,
            r#"<p class="note">持续性、支持帧数或降调幅度不足，未拟合过飞曲线。</p>"#
        )
    }
}

pub fn render(output: &mut impl Write, report: &Report) -> io::Result<()> {
    write!(output, "{}", include_str!("report.html"))?;
    let label = if report.synthetic {
        "合成对照"
    } else {
        "本地媒体"
    };
    write!(
        output,
        r#"<header><strong>Doparc</strong><span>声音初筛　·　Rust {}</span></header><div class="intro"><div class="kicker">{}　 /　 {} 个输入</div><h1>{} 段值得复核，共 {} 段</h1><p>先看音调是否连续下降，再看它与拟合曲线的偏差。曲线评分达到 2 分会列为候选。分数不代表概率，初筛没有核对真实航迹。</p>"#,
        report.version,
        label,
        report.input_count,
        report.candidates,
        report.windows.len()
    )?;
    if report.synthetic {
        write!(
            output,
            r#"<p>第一个输入含基频和二次谐波，第二个是静音。最清楚的一条线可能是基频的两倍。</p>"#
        )?;
    }
    write!(output, r#"<div class="tools">"#)?;
    if report
        .windows
        .iter()
        .any(|w| w.details.tracks.iter().any(|t| t.fit.is_some()))
    {
        write!(
            output,
            r#"<label><input type="checkbox" id="fit" checked>显示拟合曲线</label>"#
        )?;
    }
    if report.candidates > 0 && report.candidates < report.windows.len() {
        write!(
            output,
            r#"<label><input type="checkbox" id="review">只看候选片段</label>"#
        )?;
    }
    write!(output, "</div></div>")?;
    for window in &report.windows {
        let s = &window.details;
        let (class, status) = if s.candidate {
            ("ok", "值得复核")
        } else {
            ("skip mute", "证据不足")
        };
        write!(
            output,
            r#"<section class="{class}"><div class="row"><h2>输入 {}　·　{:.2}–{:.2} s</h2><strong>{status}</strong></div>"#,
            window.file,
            window.start_s,
            window.start_s + s.duration_s
        )?;
        if let Some(start) = s.local_start_s {
            write!(
                output,
                r#"<small>补查 30 秒片段，起点 {:.2} s</small>"#,
                window.start_s + start
            )?;
        }
        show(output, window, &s.tracks[0])?;
        if let Some(second) = s.tracks.get(1).filter(|t| t.supported_frames > 0) {
            write!(output, "<details><summary>查看第二条音调</summary>")?;
            show(output, window, second)?;
            write!(output, "</details>")?;
        }
        write!(output, "</section>")?;
    }
    write!(
        output,
        r#"<footer>报告未写入原始文件名、绝对时间或地点。音调轨迹仍可能包含敏感信息，请谨慎分享。</footer></main></body></html>"#
    )
}
