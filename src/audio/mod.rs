pub mod capture;
pub mod devices;
pub mod playback;
pub mod stt {
    pub mod parakeet;
}
pub mod tts {
    pub mod kokoro;
}

pub use capture::{
    compute_rms, normalize_to_16k_mono, read_wav_f32, write_wav_f32, AudioCapture, CaptureError,
    EnergyVad, VadConfig, VadState,
};
pub use devices::{list_audio_devices, AudioDeviceError, AudioDeviceInfo};
pub use playback::{AudioPlayback, PlaybackError};
pub use stt::parakeet::{ParakeetSttEngine, SttEngine, SttError, TranscriptionOutput};
pub use tts::kokoro::{
    split_sentences, KokoroTtsEngine, SynthesizedAudio, TtsBackend, TtsError, VoicePreset,
    DEFAULT_VOICE_PRESETS, KOKORO_SAMPLE_RATE,
};
