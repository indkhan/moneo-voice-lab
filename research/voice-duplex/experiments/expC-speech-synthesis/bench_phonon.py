"""Run with uv run --python 3.11 --with ptts==0.7.1 bench_phonon.py."""
from time import perf_counter
import ptts

print("model", ptts.DEFAULT_MODEL, flush=True)
start = perf_counter()
tts = ptts.TTS(lang="en")
print("load_seconds", round(perf_counter() - start, 3))
for trial in range(6):
    start = perf_counter()
    samples = 0
    with tts.stream("Your groceries came to forty euros and fifteen cents.") as audio:
        for chunk in audio:
            if samples == 0:
                first_ms = (perf_counter() - start) * 1000
            samples += len(chunk)
    elapsed = perf_counter() - start
    print(trial, "first_pcm_ms", round(first_ms, 1), "samples", samples,
          "real_time_factor", round(elapsed / (samples / 24000), 3), flush=True)
