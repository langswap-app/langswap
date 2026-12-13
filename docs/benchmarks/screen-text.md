# On-screen text benchmark

The comparison uses one dub per input. Both sides have the same audio. Only the right side translates on-screen text. [HaiTiger23’s Studio work](https://github.com/langswap-app/langswap/pull/17) supplied the starting point for tracking and masking.

## Footage and results

All times are seconds. Source ranges refer to the full videos. The first two clips use controlled captions burned into real footage before dubbing. The quiz uses NASA’s own graphics throughout. These clips informed development and do not measure accuracy on unseen material.

| Reel start | Source and range | Dub | Dialogue matched | Matches consistent with SRT | Added processing |
| --- | --- | --- | --- | --- | --- |
| 0.00 | [Dmitry Yemets interview](https://commons.wikimedia.org/wiki/File:Интервью_с_Дмитрием_Емцом.webm), 0.72–18.96 | Russian → English | 6/6 | 6/6 | 8.60 s |
| 18.24 | [ISS radio](https://commons.wikimedia.org/wiki/File:Connecting_Classrooms_to_Space-_Ham_Radio_Explainer_by_NASA_Astronaut_Nichole_Ayers_%28jsc2025m000040%29.webm), 8.96–25.56 | English → Russian | 4/4 | 4/4 | 10.10 s |
| 34.84 | [Astronaut quiz](https://commons.wikimedia.org/wiki/File:This_video_explores_some_of_the_most_common_beliefs_about_becoming_a_NASA_astronaut_and_reveals_which_ones_are_fact_and_which_are_fiction_%28Astronaut_Requirements_Myth_or_Fact%29.webm), 3.20–20.56 | English → Russian | 3/6 | 3/3 | 18.05 s |

- The ten added captions include six two-line cues. Their twenty start and end boundaries matched the input frames at 25 fps. For each passage we joined the rendered captions in time order and compared against the relevant final SRT sentences, normalizing whitespace only. This checks text agreement. Word-level timing was not measured.
- The quiz has three spoken questions and three spoken “Myth” answers. ASR missed every answer. The screen pass translated all three as labels (“МИФ”). The Russian dub still omits those answers and uses a single speaker for the four original voices. These count as three missed dialogue matches.
- All eight intended independent graphics received translations. They comprise the interview title, the ISS nameplate, three quiz headings and three name/occupation blocks. The ISS label uses “Айерс” where the dub transcript has “Эйерс”. The first quiz title correctly describes biomedical engineering while the dub says “биомеханик”. The third title uses an awkward line break after “бывший”. Small background signage, including the bookshelf sign, was missed. The ISS logo and three cropped sign detections stayed visible and were flagged for review.
- We saw no clipped target lines or dropped quiz headings in the sampled frames. Masking can soften the area around letters. The rendered headings lose the original blue color and long titles take more lines. Hiding captions may leave empty backing plates. The re-encoded picture outside overlays can also change slightly. No overlay intersected the ISS passage from 4.15 to 7.20 s. Mean absolute 8-bit luma difference across those 77 frames was 0.90 out of 255.
- Audio payload and decoded PCM SHA-256 hashes matched for each pair. We also switched the interview through `hide`, `labels` and `off`. Both additional exports reused OCR and preserved the audio. The baseline dub includes speech errors such as “Mangchegorsk” and “мы вращаем Землю”. Matching captions inherit those errors.

## How to repeat the comparison

1. Trim the clips to the source ranges above and encode at 960 × 540, 25 fps. For the first two, use the cue sheet below. The third uses the original graphics without adding text.
2. On main [7a3b967](https://github.com/langswap-app/langswap/commit/7a3b967d1543bde386cb6aaaa4bc94dabef55f56), run `python main.py local ru.mp4 english russian --device cuda`. Reverse the languages on the other two clips. The Linux baseline used Silero VAD, faster-whisper large-v3, Gemma 4 E2B via llama.cpp, OmniVoice and the default single-speaker mix.
3. With the [screen dependencies](../advanced.md#on-screen-text) installed, use [ced4ccb](https://github.com/langswap-app/langswap/commit/ced4ccb59e5f23f0722ad48193686726070e42ab) to run `python main.py screen data/<id> --screen-text all --translation openai` on copies of those completed jobs. For the measured pass the OpenAI-compatible client pointed to local Ollama with `OPENAI_TRANSLATION_MODEL=gemma3:12b`. Only labels use this override. The Mac used an M4 Pro, Tesseract 5.5.5 with `rus` or `eng`, Skia 144.1 and PyAV 19.1.0. Each timing is one run with an empty OCR cache. It includes detection, matching, label inference and rendering, excluding CLI startup and the original dub.
4. Compare `resulted_video.mp4` and `screen-all.mp4` with the source. Check `screen-all.screen.json` against `translated_transcript.srt`. For each export, run `ffmpeg -v error -i FILE -map 0:a:0 -c:a copy -f hash -hash sha256 -`. Repeat with `-c:a pcm_f32le` for decoded audio.

A separate synthetic test on da775d7 used Swahili OCR, a supplied translated sentence and local label inference into Arabic and Japanese. It exercised OCR, label inference and rendering without audio synthesis. The last Linux development build used Gemma 4 E2B for labels. The final code was benchmarked on macOS. Hosted APIs and cloud storage were not exercised live.

## Cue sheet

Times are relative to the trimmed inputs. The controls used white 32 px bold Arial over dark backing plates, wrapping at 38 characters. The Russian title “Встреча с писателем” appears at the upper left from 0.36 to 4.10 s. The ISS speaker title was already in the footage.

| Clip | Start | End | Burned-in text |
| --- | --- | --- | --- |
| Interview | 0.36 | 3.90 | Здравствуйте, меня зовут Дмитрий Емец, я писатель. |
| Interview | 4.55 | 7.66 | Записываю это обращение немножко до мероприятия, |
| Interview | 8.28 | 9.99 | во время своего визита в Мончегорск, |
| Interview | 10.03 | 11.95 | поэтому простите, что такой формат. |
| Interview | 12.51 | 14.57 | Проблема чтения — это очень важная вещь, |
| Interview | 14.77 | 17.76 | особенно проблема запуска новых читателей. |
| ISS | 7.31 | 9.70 | One of the most rewarding activities we get to do while on board |
| ISS | 9.71 | 11.84 | is talk to schools and kids like you |
| ISS | 11.87 | 14.79 | using the International Space Station’s amateur radio system, |
| ISS | 14.95 | 16.18 | or ISS ham radio. |

The interview is by ЦБС Мончегорск under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The two public-domain NASA excerpts are credited to Johnson Space Center and NASA Headquarters. Adaptations include trimming, resizing, dubbing and caption changes. No endorsement is implied.
