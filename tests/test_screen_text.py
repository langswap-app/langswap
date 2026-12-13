"""Check matching, mode selection and reuse without loading any speech models."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from langswap import screen_text
from langswap.pipeline_models.models import TranslationPipelineConfig
from langswap.screen_text.matching import plan


def row(i, text, *, start=0, end=2, box=(0.2, 0.8, 0.6, 0.05), confidence=0.96):
    return {
        "id": i,
        "text": text,
        "start": start,
        "end": end,
        "box": list(box),
        "confidence": confidence,
        "samples": [],
    }


def cue(text, translation, start=0, end=2):
    return SimpleNamespace(text=text, translation=translation, start=start, end=end)


@pytest.mark.parametrize(
    "mode,subtitle,label_count",
    [("hide", "", 0), ("labels", "", 1), ("all", "My edited translation!", 1)],
)
def test_modes_use_edited_transcript_and_group_rows(mode, subtitle, label_count):
    segments = [cue("Здравствуй, мир!", "My edited translation!")]
    tracks = [
        row(2, "мир!", box=(0.4, 0.87, 0.2, 0.05)),
        row(1, "Здравствуй,"),
        row(3, "Автор", box=(0.04, 0.1, 0.16, 0.04)),
    ]
    overlays, labels, review = plan(tracks, segments, mode)
    assert len(overlays) == 1 and not review
    assert overlays[0]["text"] == subtitle
    assert len(overlays[0]["boxes"]) == 2
    assert len(labels) == label_count
    if label_count:
        assert labels[0]["source"] == "Автор"


def test_same_words_at_a_different_time_do_not_use_the_wrong_translation():
    segments = [cue("Right", "Направо", 0, 1), cue("Right", "Верно", 2, 3)]
    subtitles, _, _ = plan([row(1, "Right", start=2, end=3)], segments, "all")
    assert subtitles[0]["text"] == "Верно"
    assert subtitles[0]["segments"] == [1]


def test_a_title_card_can_match_one_sentence_in_a_long_asr_segment():
    segments = [
        cue(
            "I'm here. Doctors can apply! It is true.",
            "Я здесь. Врачи могут подать заявку! Это правда.",
        )
    ]
    titles = [row(1, "Doctors can apply!", box=(0.15, 0.4, 0.7, 0.1))]
    subs, labels, review = plan(titles, segments, "all")
    assert subs[0]["text"] == "Врачи могут подать заявку!"
    assert not labels and not review


def test_uncertain_or_clipped_regions_stay_visible():
    tracks = [
        row(1, "One", confidence=0.3),
        row(2, "Bad crop", box=(0, 0.2, 0.15, 0.06)),
        row(3, "Hello"),
    ]
    overlays, labels, review = plan(
        tracks, [cue("Hello to our guests", "Привет гостям")], "all"
    )
    assert not overlays and not labels
    assert {item["id"] for item in review} == {1, 2, 3}


def test_split_captions_preserve_word_order_and_clause_boundaries():
    pytest.importorskip("regex")
    segments = [cue("It works on the ship or on land", "На корабле, а также на суше")]
    tracks = [row(1, "It works on the ship", end=1), row(2, "or on land", start=1)]
    overlays, _, _ = plan(tracks, segments, "all")
    assert [entry["text"] for entry in overlays] == ["На корабле,", "а также на суше"]


def test_unspaced_text_is_split_only_on_grapheme_boundaries():
    regex = pytest.importorskip("regex")
    text = "นักเรียนไทย"
    overlays, _, _ = plan(
        [row(1, "元気", end=1), row(2, "です", start=1)], [cue("元気です", text)], "all"
    )
    assert "".join(entry["text"] for entry in overlays) == text
    assert sum(len(regex.findall(r"\X", entry["text"])) for entry in overlays) == len(
        regex.findall(r"\X", text)
    )


def test_default_off_never_imports_vision_or_touches_media(tmp_path, monkeypatch):
    for name in (
        "skia",
        "av",
        "cv2",
        "langswap.screen_text.ocr",
        "langswap.screen_text.render",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    config = TranslationPipelineConfig(
        "swahili", "vietnamese", "input.mp4", str(tmp_path), "job"
    )
    assert config.screen_text == "off"
    assert (
        screen_text.process(
            tmp_path / "dub.mp4",
            tmp_path / "new.mp4",
            [],
            mode="off",
            source_language=None,
            target_language="vietnamese",
            translate_label=None,
        )
        == tmp_path / "dub.mp4"
    )
    assert not list(tmp_path.iterdir())


def test_new_pair_and_no_label_request_for_matched_dialogue(tmp_path, monkeypatch):
    from langswap.screen_text import ocr

    tracks = [row(1, "Habari dunia"), row(2, "Mwalimu", box=(0.06, 0.1, 0.2, 0.05))]
    monkeypatch.setattr(ocr, "resolve_language", lambda source, model: "future-pack")
    detect = Mock(return_value=tracks)
    monkeypatch.setattr(ocr, "detect", detect)
    monkeypatch.setattr(ocr, "language_tag", lambda target: "future-locale")

    def render(original, tmp, overlays, *, target_language):
        assert target_language == "future-locale"
        tmp.write_bytes(b"rendered")
        return []

    monkeypatch.setitem(
        sys.modules, "langswap.screen_text.render", SimpleNamespace(render_video=render)
    )
    original = tmp_path / "dub.mp4"
    original.write_bytes(b"original")
    dest = tmp_path / "out.mp4"
    translate = Mock(return_value="先生")
    segments = [cue("Habari dunia", "こんにちは世界")]
    opts = {
        "source_language": "New Source",
        "target_language": "New Target",
        "translate_label": translate,
    }
    screen_text.process(original, dest, segments, mode="hide", **opts)
    translate.assert_not_called()
    screen_text.process(original, dest, segments, mode="all", **opts)
    translate.assert_called_once_with(
        "Mwalimu", [["Habari dunia", "こんにちは世界"]], "New Source", "New Target"
    )
    assert detect.call_count == 1
    report = json.loads(dest.with_suffix(".screen.json").read_text())
    assert report["cached_ocr"]
    assert [r["text"] for r in report["overlays"]] == ["こんにちは世界", "先生"]
    assert original.read_bytes() == b"original"
    segments[0].translation = "Edited"
    screen_text.process(original, dest, segments, mode="all", **opts)
    assert (
        json.loads(dest.with_suffix(".screen.json").read_text())["overlays"][0]["text"]
        == "Edited"
    )
    assert detect.call_count == 1
    original.write_bytes(b"replaced")
    screen_text.process(original, dest, segments, mode="all", **opts)
    assert detect.call_count == 2


def test_failed_translation_reports_pair_and_does_not_publish(tmp_path, monkeypatch):
    from langswap.screen_text import ocr

    monkeypatch.setattr(ocr, "language_tag", str)
    monkeypatch.setattr(
        screen_text, "_tracks", lambda *_: ([row(1, "Mji")], "swa", False)
    )
    monkeypatch.setitem(
        sys.modules, "langswap.screen_text.render", SimpleNamespace(render_video=None)
    )
    translate = Mock(side_effect=ValueError("Unknown language"))
    destination = tmp_path / "old.mp4"
    destination.write_bytes(b"previous result")
    with pytest.raises(
        RuntimeError, match="Label translation.*Swahili.*Arabic.*original text"
    ):
        screen_text.process(
            tmp_path / "dub.mp4",
            destination,
            [],
            mode="all",
            source_language="Swahili",
            target_language="Arabic",
            translate_label=translate,
        )
    assert destination.read_bytes() == b"previous result"


def test_saved_render_uses_clean_dub_and_avoids_resynthesis(tmp_path):
    pipeline = Mock()
    session = SimpleNamespace(
        job_dir=tmp_path,
        pipeline=pipeline,
        config=SimpleNamespace(screen_text="all", watermark=False),
    )
    original = tmp_path / "dub_without_text.mp4"
    original.touch()
    assert screen_text.render_saved(session, "off") == original
    pipeline.apply_screen_text.assert_not_called()
    result = screen_text.render_saved(session, "hide")
    pipeline.apply_screen_text.assert_called_once_with(
        original, result, "hide", ocr_language=None, device=None
    )
    pipeline._generate_speech.assert_not_called()
    pipeline._merge.assert_not_called()


def test_repeated_short_sentences_are_whole_and_in_order():
    tracks = [row(1, "Yes!", end=1), row(2, "Yes!", start=1)]
    cues = [cue("Yes! Yes!", "Да! Именно!")]
    subs, labels, review = plan(tracks, cues, "all")
    assert [s["text"] for s in subs] == ["Да!", "Именно!"]
    assert not labels and not review


def test_unusable_splits_are_flagged_instead_of_rendering_punctuation():
    pytest.importorskip("regex")
    tracks = [row(1, "That's", end=1), row(2, "right!", start=1)]
    subs, labels, review = plan(tracks, [cue("That's right!", "Да!")], "all")
    assert not subs and not labels and len(review) == 2


def test_keep_adjacent_heading_separate_from_spoken_card():
    tracks = [
        row(1, "Quiz", box=(0.35, 0.32, 0.30, 0.09)),
        row(2, "Doctors can", box=(0.25, 0.44, 0.50, 0.1)),
        row(3, "apply", box=(0.33, 0.57, 0.34, 0.08)),
    ]
    subs, labels, review = plan(
        tracks, [cue("Doctors can apply.", "Врачи могут подать заявку.")], "all"
    )
    assert [s["source"] for s in subs] == ["Doctors can\napply"]
    assert [s["source"] for s in labels] == ["Quiz"]
    assert not review


def test_a_name_and_job_title_keep_their_layout_in_the_label_prompt():
    rows = [
        row(1, "Jane Doe", box=(0.10, 0.67, 0.20, 0.055)),
        row(2, "Engineer", box=(0.10, 0.74, 0.24, 0.04)),
    ]
    subs, labels, review = plan(rows, [], "all")
    assert not subs and not review
    translate = Mock(return_value="Джейн Доу\nИнженер")
    assert not list(screen_text._translate_labels(labels, [], translate, "en", "ru"))
    translate.assert_called_once_with("Jane Doe\nEngineer", [], "en", "ru")
    assert labels[0]["text"] == "Джейн Доу\nИнженер"
