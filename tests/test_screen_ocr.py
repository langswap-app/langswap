"""Portable screen OCR tests without model downloads."""

from io import BytesIO
from subprocess import CompletedProcess

import pytest

from langswap.screen_text import ocr


def installed(monkeypatch, *packs):
    def list_languages(cmd, **kwargs):
        assert cmd == ["tesseract", "--list-langs"]
        return CompletedProcess(cmd, 0, "List of languages\n" + "\n".join(packs))

    monkeypatch.setattr(ocr.subprocess, "run", list_languages)


def test_newly_installed_pack_is_usable_without_changing_code(monkeypatch):
    installed(monkeypatch, "eng", "custom_ocr")
    assert ocr.resolve_language("custom_ocr") == "custom_ocr"
    assert (
        ocr.resolve_language("Regional variant", "custom_ocr+eng") == "custom_ocr+eng"
    )
    with pytest.raises(RuntimeError, match="OCR.*Regional variant.*original text"):
        ocr.resolve_language("Regional variant", "custom_ocr+absent")


def test_languages_are_discovered_from_model_inventory(monkeypatch):
    pytest.importorskip("langcodes")
    pytest.importorskip("language_data")
    installed(monkeypatch, "eng", "chi_tra", "chi_sim", "srp_latn")
    assert ocr.resolve_language("english") == "eng"
    assert ocr.resolve_language("zh-Hant") == "chi_tra"
    assert ocr.resolve_language("zh-CN") == "chi_sim"
    assert ocr.resolve_language("sr-Latn") == "srp_latn"
    with pytest.raises(RuntimeError, match="OCR.*Swahili"):
        ocr.resolve_language("Swahili")
    installed(monkeypatch, "swa")
    assert ocr.resolve_language("Swahili") == "swa"
    assert ocr.resolve_language("sw-KE") == "swa"
    assert ocr.language_tag("Arabic") == "ar"
    assert ocr.language_tag("pt_br") == "pt-BR"


def test_missing_binary_identifies_stage_and_language(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(ocr.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="OCR.*Russian.*Tesseract"):
        ocr.resolve_language("Russian")


def test_two_rows_and_moving_label_survive_an_ocr_dropout():
    def line(text, x, y):
        return {"text": text, "box": [x, y, 0.25, 0.04], "confidence": 0.96}

    rows = [line("こんな日", 0.30, 0.76), line("مرحبا", 0.30, 0.83)]
    frames = [
        [*rows, line("Новость", 0.04, 0.10)],
        rows,
        [*rows, line("Новость", 0.06, 0.10)],
    ]
    tracks = ocr._track(frames, 6)
    assert [t["text"] for t in tracks] == ["こんな日", "مرحبا", "Новость"]
    assert tracks[2]["box"][0] == pytest.approx(0.05)
    assert [s["box"][0] for s in tracks[2]["samples"]] == [0.04, 0.06]
    assert tracks[1]["start"] == 0 and tracks[1]["end"] == 0.5
    assert not ocr._track([[], [], [line("Fleeting", 0.1, 0.1)]], 6)


def test_merge_sparse_words_without_duplicating_glyphs_from_another_pass():
    # Rightmost word first in logical order. The second OCR view repeats a fragment.
    tsv = "5\t1\t1\t1\t1\t1\t210\t92\t70\t22\t93\tمرحبا\n5\t1\t2\t1\t1\t1\t120\t92\t80\t22\t94\tبالعالم\n5\t1\t3\t1\t1\t1\t120\t592\t80\t22\t90\tبالعالم"
    assert [r["text"] for r in ocr._lines(tsv, 960, 500)] == ["مرحبا بالعالم"]


def test_frame_boundaries_at_buffer_split():
    first = b"\xff\xd8" + b"x" * 65533 + b"\xff\xd9"
    second = b"\xff\xd8abc\xff\xd9"
    assert list(ocr._frames(BytesIO(first + second))) == [first, second]
    with pytest.raises(RuntimeError, match="Incomplete"):
        list(ocr._frames(BytesIO(first + second[:-1])))


@pytest.fixture
def stable_video(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    class Capture:
        index = -1
        blank = None

        def grab(self):
            self.index += 1
            return self.index < 50

        def retrieve(self):
            return True, np.full(
                (32, 64, 3), 0 if self.index == self.blank else 255, np.uint8
            )

        def get(self, key):
            assert key == cv2.CAP_PROP_POS_MSEC
            return 40 * self.index

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    return Capture


def test_refinement_preserves_a_single_blank_frame_between_captions(stable_video):
    stable_video.blank = 25
    tracks = [
        {"start": 0.0, "end": 1.0, "box": [0.1, 0.1, 0.5, 0.4]},
        {"start": 1.0, "end": 2.0, "box": [0.1, 0.1, 0.5, 0.4]},
    ]
    ocr._refine_edges("video.mp4", tracks)
    assert tracks[0]["end"] == 1.0
    assert tracks[1]["start"] == 1.04


@pytest.mark.parametrize("blank", [None, 25])
def test_two_ocr_misses_join_only_on_visually_stable_video(stable_video, blank):
    stable_video.blank = blank
    line = {"box": [0.3, 0.2, 0.3, 0.08], "text": "Title", "confidence": 0.91}
    tracks = ocr._track([[line]] * 5 + [[], []] + [[line]] * 5, 6)
    assert len(tracks) == 2
    ocr._refine_edges("video.mp4", tracks)
    if blank is not None:
        assert len(tracks) == 2
    else:
        assert len(tracks) == 1
        assert tracks[0]["start"] == 0 and tracks[0]["end"] == 2
        assert len(tracks[0]["samples"]) == 10


@pytest.mark.parametrize("change", [{"text": "Title?"}, {"box": [0.4, 0.2, 0.3, 0.08]}])
def test_still_regions_must_also_match_text_and_location(stable_video, change):
    line = {"box": [0.3, 0.2, 0.3, 0.08], "text": "Title", "confidence": 0.91}
    tracks = ocr._track([[line]] * 5 + [[], []] + [[line | change]] * 5, 6)
    ocr._refine_edges("video.mp4", tracks)
    assert len(tracks) == 2
