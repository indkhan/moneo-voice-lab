"""Offline speech engines and a Windows WASAPI duplex transport."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from call import FRAME, FRAME_MS


def recognizer(model, download):
    from faster_whisper import WhisperModel
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        whisper = WhisperModel(
            model, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=not download
        )
    except LocalEntryNotFoundError as error:
        raise RuntimeError(f"Model {model!r} is missing. Use --download-model or point --model at a local copy.") from error

    def transcribe(pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        segments, _ = whisper.transcribe(
            samples, language="en", beam_size=1, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    return transcribe


class NemotronRecognizer:
    def __init__(self, path, *, flush_silence_ms: int = 0):
        try:
            import transcribe_cpp as tc
        except ImportError as error:
            raise RuntimeError("Install the transcribe_cpp 0.4.2 wheel for --asr nemotron.") from error
        if not Path(path).is_file():
            raise RuntimeError(f"Nemotron GGUF missing at {path}. Supply its local path with --model.")
        self.runtime = tc
        self.model = tc.Model(str(path), backend="cpu")
        self.flush_silence = (
            np.zeros(int(16_000 * flush_silence_ms // 1000), dtype=np.float32)
            if flush_silence_ms > 0
            else None
        )

    def close(self):
        self.model.close()

    def __call__(self, chunks, cancelled, on_partial=None):
        start = perf_counter()
        compute = 0.0
        with self.model.session(n_threads=4) as session:
            try:
                stream = session.stream(language="en")
            except self.runtime.UnsupportedRequest:
                stream = session.stream(language=None)
            with stream:
                compute += perf_counter() - start
                for pcm in chunks:
                    start = perf_counter()
                    stream.feed(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
                    if on_partial is not None:
                        on_partial(stream.text().full.strip())
                    compute += perf_counter() - start
                if cancelled.is_set():
                    return "", round(compute * 1_000, 1)
                start = perf_counter()
                if self.flush_silence is not None:
                    stream.feed(self.flush_silence)
                stream.finalize()
                transcript = stream.text().full.strip()
                compute += perf_counter() - start
        return transcript, round(compute * 1_000, 1)


class EndpointASRRecognizer:
    """Backend-agnostic endpoint GGUF recognizer (`transcribe_cpp`: Parakeet v3/Ultra, Rumble, etc.)."""

    def __init__(self, path, *, backend="vulkan", n_threads=4, language=None):
        import os

        if not Path(path).is_file():
            raise RuntimeError(f"ASR GGUF missing at {path}")
        tc_backend = "vulkan" if backend in ("gpu", "vulkan") else backend
        # Select discrete NVIDIA RTX 3050 Vulkan device (device 1 when Intel UHD is 0) if unset
        if tc_backend == "vulkan" and not os.environ.get("GGML_VK_VISIBLE_DEVICES"):
            os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
        try:
            import transcribe_cpp as tc
        except ImportError as error:
            raise RuntimeError("Install transcribe_cpp to use EndpointASRRecognizer.") from error
        self.runtime = tc
        self.path = str(path)
        self.backend = tc_backend
        self.n_threads = int(n_threads)
        self.language = language
        self.model = tc.Model(str(path), backend=tc_backend)
        # Warm up Vulkan pipelines once so first live rescue call is fast (~120 ms)
        with self.model.session(n_threads=self.n_threads) as session:
            try:
                session.run(np.zeros(16_000, dtype=np.float32), language=self.language, timestamps="none")
            except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                session.run(np.zeros(16_000, dtype=np.float32), timestamps="none")

    def close(self):
        self.model.close()

    def __call__(self, pcm: bytes) -> str:
        if not pcm:
            return ""
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        with self.model.session(n_threads=self.n_threads) as session:
            try:
                res = session.run(samples, language=self.language, timestamps="none")
            except (self.runtime.UnsupportedRequest, self.runtime.InvalidArgument, self.runtime.NotImplementedByModel):
                res = session.run(samples, timestamps="none")
        return (res.text if hasattr(res, "text") else str(res)).strip()


def speak(text, voice_name="Microsoft Zira Desktop"):
    import pythoncom
    from win32com.client import Dispatch

    pythoncom.CoInitialize()
    voice = stream = format_ = None
    try:
        voice = Dispatch("SAPI.SpVoice")
        voice.Voice = voice.GetVoices(f"Name={voice_name}").Item(0)
        stream = Dispatch("SAPI.SpMemoryStream")
        format_ = Dispatch("SAPI.SpAudioFormat")
        format_.Type = 18  # SAFT16kHz16BitMono
        stream.Format = format_
        voice.AllowAudioOutputFormatChangesOnNextSet = False
        voice.AudioOutputStream = stream
        voice.Speak(text)
        pcm = np.frombuffer(bytes(stream.GetData()), dtype="<i2")
        signal = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 128)
        if not len(signal):
            raise RuntimeError("SAPI returned silent audio")
        return pcm[signal[0] : signal[-1] + 1].tobytes()
    finally:
        voice = stream = format_ = None
        pythoncom.CoUninitialize()


def convert(pcm, channels, count):
    samples = np.frombuffer(pcm, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if len(samples) == count:
        return samples.astype("<i2", copy=False).tobytes()
    if len(samples) % count == 0:
        samples = samples.reshape(count, -1).mean(axis=1)
    else:
        positions = np.arange(count) * (len(samples) / count)
        samples = np.interp(positions, np.arange(len(samples)), samples)
    return samples.astype("<i2").tobytes()


def lowpass(ratio, taps=241, cutoff=7_600, rate=48_000):
    """Kaiser-windowed sinc at the high rate, unity DC gain."""
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff / rate * np.sinc(2 * cutoff / rate * n) * np.kaiser(taps, 8.0)
    return h / h.sum()


class Resampler:
    """Stateful integer-ratio polyphase FIR. Group delay is (taps - 1) / 2 high-rate samples."""

    def __init__(self, ratio, up):
        self.ratio, self.up = ratio, up
        self.h = lowpass(ratio)
        self.history = np.zeros(len(self.h) - 1)
        self.phase = 0

    def __call__(self, samples):
        x = np.asarray(samples, dtype=np.float64)
        if self.up:
            stuffed = np.zeros(len(x) * self.ratio)
            stuffed[:: self.ratio] = x * self.ratio
            x = stuffed
        buffer = np.concatenate([self.history, x])
        self.history = buffer[len(buffer) - len(self.history):]
        y = np.convolve(buffer, self.h, "valid")
        if not self.up:
            y = y[self.phase :: self.ratio]
            self.phase = (self.phase - len(x)) % self.ratio
        return np.clip(np.round(y), -32768, 32767).astype("<i2").tobytes()


def mono(pcm, channels):
    samples = np.frombuffer(pcm, dtype="<i2")
    return samples.reshape(-1, channels).mean(axis=1) if channels > 1 else samples


class Wasapi:
    def __init__(self, input_index, output_index, process, monitor=False, synthetic_input=False, resampler="linear"):
        self.resampler = resampler
        self.input_index = input_index
        self.output_index = output_index
        self.process = process
        self.monitor = monitor
        self.synthetic_input = synthetic_input
        self.stack = ExitStack()
        self.callbacks = 0
        self.callback_flags = 0
        self.monitor_frames = []
        self.mic_frames = []
        self.monitor_flags = 0
        self.monitor_error = None

    def __enter__(self):
        import pyaudiowpatch as pa

        self.pa = pa
        try:
            driver = self.stack.enter_context(pa.PyAudio())
            host = driver.get_host_api_info_by_type(pa.paWASAPI)
            self.input = driver.get_device_info_by_index(
                host["defaultInputDevice"] if self.input_index is None else self.input_index
            )
            self.output = driver.get_device_info_by_index(
                host["defaultOutputDevice"] if self.output_index is None else self.output_index
            )
            if (
                self.input["hostApi"] != host["index"]
                or self.output["hostApi"] != host["index"]
                or self.input["isLoopbackDevice"]
            ):
                raise ValueError("Select a WASAPI microphone and speaker from the devices list")
            rate = int(self.output["defaultSampleRate"])
            self.frame_size = rate * FRAME_MS // 1_000
            fir = self.resampler == "fir" and self.frame_size == 3 * FRAME
            self.up = Resampler(3, up=True) if fir else None
            self.down = Resampler(3, up=False) if fir else None
            self.stream = self.stack.enter_context(driver.open(
                format=pa.paInt16, channels=1, rate=rate, frames_per_buffer=self.frame_size,
                input=True, input_device_index=self.input["index"],
                output=True, output_device_index=self.output["index"],
                stream_callback=self.duplex, start=False,
            ))
            if self.monitor:
                self.open_monitor(driver)
            self.stream.start_stream()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)

    def open_monitor(self, driver):
        try:
            device = driver.get_wasapi_loopback_analogue_by_dict(self.output)
            rate = int(device["defaultSampleRate"])
            channels = device["maxInputChannels"]

            def collect(pcm, frames, _times, flags):
                at = perf_counter()
                self.monitor_flags |= flags
                self.monitor_frames.append((at, monitor_down(mono(pcm, channels)) if monitor_down else
                                            convert(pcm, channels, round(frames * FRAME / frame_size))))
                return None, self.pa.paContinue

            frame_size = rate * FRAME_MS // 1_000
            monitor_down = Resampler(3, up=False) if self.resampler == "fir" and frame_size == 3 * FRAME else None
            self.stack.enter_context(driver.open(
                format=self.pa.paInt16, channels=channels, rate=rate, frames_per_buffer=frame_size,
                input=True, input_device_index=device["index"], stream_callback=collect,
            ))
        except (OSError, ValueError) as error:
            self.monitor_error = str(error)

    def duplex(self, pcm, frames, _times, flags):
        at = perf_counter()
        if frames != self.frame_size:
            raise RuntimeError(f"Expected {self.frame_size} device frames, got {frames}")
        self.callbacks += 1
        self.callback_flags |= flags
        mic = None if self.synthetic_input else (self.down(mono(pcm, 1)) if self.down else convert(pcm, 1, FRAME))
        if self.monitor and mic is not None:
            self.mic_frames.append((at, mic))
        output = self.process(mic, at)
        if self.up:
            return self.up(np.frombuffer(output, dtype="<i2")), self.pa.paContinue
        return convert(output, 1, frames), self.pa.paContinue


def list_devices():
    import pyaudiowpatch as pa

    with pa.PyAudio() as driver:
        host = driver.get_host_api_info_by_type(pa.paWASAPI)
        for device in driver.get_device_info_generator_by_host_api(host_api_index=host["index"]):
            if device["isLoopbackDevice"]:
                continue
            role = "input" if device["maxInputChannels"] else "output"
            default = " (default)" if device["index"] == host[f"default{role.title()}Device"] else ""
            print(f"{device['index']:2}  {role:6}  {device['name']}{default}")
