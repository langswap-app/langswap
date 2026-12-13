"""Exercise the optional renderer without downloading models or fonts."""

import shutil
import subprocess

import numpy as np
import pytest

av = pytest.importorskip("av")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("skia")

from langswap.screen_text import render


def overlay(**overrides):
    return {
        "id": 2,
        "start": 0.3,
        "end": 0.7,
        "kind": "subtitle",
        "text": "Hello!",
        "boxes": [[0.10, 0.66, 0.8, 0.08]],
    } | overrides


def test_missing_glyph_and_oversize_text_leave_original_visible():
    planned, review = render._prepare(
        [overlay(text="\U0010ffff"), overlay(id=3, text="Never clip me. " * 300)],
        "en",
        480,
        320,
    )
    assert planned == []
    assert [row["id"] for row in review] == [2, 3]
    assert "U+10FFFF" in review[0]["reason"]
    assert "fit" in review[1]["reason"]


def test_two_rows_use_one_caption_and_hide_only_keeps_both_masks():
    boxes = [[0.1, 0.72, 0.8, 0.07], [0.3, 0.81, 0.4, 0.07]]
    text = "Read the translated transcript once."
    reflow = render._reflow(text, np.asarray(boxes))
    assert reflow.count("\n") == 1
    assert reflow.replace("\n", " ") == text
    source = np.zeros((320, 480, 3), np.uint8)
    for line_y in (248, 279):
        cv2.putText(
            source,
            "CAPTION",
            (167, line_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
    planned, review = render._prepare([overlay(boxes=boxes, text="")], "en", 480, 320)
    assert not review
    render._composite(source, 0.5, planned)
    assert source.max() < 30


def test_moving_label_suppresses_jitter_and_interpolates():
    samples = [
        {"time": i, "box": [x, 0.1, 0.2, 0.1]} for i, x in enumerate([0.1, 0.11, 0.099])
    ]
    assert render._motion(samples) is None
    samples[2]["box"][0] = 0.50
    times, offsets = render._motion(samples)
    assert np.array_equal(times, [0, 1, 2])
    assert offsets[2, 0] - offsets[0, 0] == pytest.approx(0.4)


def test_arabic_joins_and_digits_render_on_the_left():
    def ink(text):
        return render._tile(text, "ar", 960, 540, 30, True)[0][:, :, 0]

    try:
        joined = ink("ببب")
    except ValueError as exc:
        if "No installed font" in str(exc):
            pytest.skip("Install an Arabic font to verify shaping.")
        raise
    # Arabic initial/medial forms must differ from explicitly disconnected forms.
    disconnected = ink("ب\u200cب\u200cب")
    assert not np.array_equal(disconnected, joined)
    mixed = ink("مرحبا 123")
    digits = ink("123")[5:-5, 5:-5]
    matches = cv2.matchTemplate(mixed, digits, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(matches)
    assert score > 0.80 and x < mixed.shape[1] / 4


@pytest.mark.parametrize(("language", "word"), [("ru", "Космос"), ("ja", "日本語")])
def test_unspaced_wrapping_and_font_coverage(language, word):
    planned, warnings = render._prepare([overlay(text=word * 9)], language, 480, 420)
    if warnings:
        # Some minimal Linux containers ship no CJK fonts.
        assert "No installed font" in warnings[0]["reason"]
        assert not planned
        return
    tile = planned[0][3][0]
    assert 35 < tile.shape[0] < 130
    assert tile.shape[1] < 480
    assert np.max(tile[[0, -1]]) == 0
    assert np.max(tile[:, [0, -1]]) == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires FFmpeg")
def test_vfr_presentation_times_visible_interval_and_compressed_audio(tmp_path):
    source = tmp_path / "dub.mp4"
    result = tmp_path / "rendered.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:duration=1.2:size=320x180:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=1.2",
            "-vf",
            "select='if(lt(t,0.6),1,not(mod(n,2)))'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    assert not render.render_video(source, result, [overlay()], target_language="en")

    def audio(path):
        with av.open(str(path)) as media:
            return [(p.pts, bytes(p)) for p in media.demux(audio=0) if p.size]

    with av.open(str(source)) as before, av.open(str(result)) as after:
        timeline = [f.time for f in before.decode(video=0)]
        frames = list(after.decode(video=0))
        assert [f.time for f in frames] == timeline
        for frame in frames:
            visible = frame.to_ndarray(format="gray").max() > 160
            assert visible == (0.3 <= frame.time < 0.7)
    original = audio(source)
    assert original and audio(result) == original


def test_flat_caption_plate_extends_under_the_whole_translation():
    source = np.full((320, 480, 3), 142, np.uint8)
    source[210:253, 178:302] = (15, 20, 29)
    cv2.putText(
        source, "OLD", (209, 239), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )
    entry = overlay(
        text="A much longer translated caption", boxes=[[0.4, 0.68, 0.20, 0.08]]
    )
    planned, review = render._prepare([entry], "en", 480, 320)
    assert not review
    render._composite(source, 0.5, planned)
    # The original plate occupied x=178..302. Its replacement also covers
    # the wider text, leaving the rest of the picture untouched.
    width = planned[0][3][0].shape[1]
    x = 240 - width // 2
    assert x < 178
    assert np.array_equal(source[230, x], [15, 20, 29])
    assert np.all(source[:185] == 142)
    assert np.any(source[217:244] == 255)


def test_hide_erases_descenders_outside_a_tight_box_on_a_dark_plate():
    frame = np.full((300, 480, 3), 128, np.uint8)
    frame[190:246, 120:360] = [16, 23, 31]
    cv2.putText(
        frame, "Play", (180, 224), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3
    )
    entry = overlay(text="", boxes=[[0.36, 0.68, 0.25, 0.067]])
    planned, review = render._prepare([entry], "en", 480, 300)
    assert not review
    render._composite(frame, 0.5, planned)
    assert frame[190:246, 120:360].max() < 40
    assert np.all(frame[:190] == 128)
