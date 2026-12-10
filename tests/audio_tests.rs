use clara::audio::{
    compute_rms, list_audio_devices, normalize_to_16k_mono, read_wav_f32, split_sentences,
    write_wav_f32, AudioCapture, EnergyVad, KokoroTtsEngine, ParakeetSttEngine, SttEngine,
    TtsBackend, VadConfig, VadState,
};
use clara::core::state::HealthStatus;
use std::path::PathBuf;

#[test]
fn audio_resampling_vad_wav_and_sentence_chunking() {
    // 1. Stereo 48kHz -> Mono 16kHz resampling
    let mut stereo_48k = Vec::new();
    for i in 0..4800 {
        let sample = (i as f32 * 0.05).sin() * 0.5;
        stereo_48k.push(sample);
        stereo_48k.push(sample);
    }
    let mono_16k = normalize_to_16k_mono(&stereo_48k, 48_000, 2);
    assert!((mono_16k.len() as i32 - 1600).abs() <= 2);

    // 2. WAV roundtrip
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("test.wav");
    write_wav_f32(&wav_path, &mono_16k, 16_000).unwrap();
    let (loaded, rate, ch) = read_wav_f32(&wav_path).unwrap();
    assert_eq!(rate, 16_000);
    assert_eq!(ch, 1);
    assert_eq!(loaded.len(), mono_16k.len());

    // 3. Energy VAD silence -> speech -> end-of-utterance
    let mut vad = EnergyVad::new(VadConfig {
        energy_threshold: 0.02,
        silence_timeout_ms: 200,
        sample_rate: 16_000,
    });
    let silence = vec![0.001f32; 1600];
    let speech = vec![0.25f32; 1600];
    assert_eq!(vad.feed(&silence), VadState::Silence);
    assert_eq!(vad.feed(&speech), VadState::Speech);
    assert_eq!(vad.feed(&silence), VadState::Speech); // 100ms < 200ms
    assert_eq!(vad.feed(&silence), VadState::EndOfUtterance); // 3200 samples = 200ms >= 200ms
    // Verify RMS helper
    assert!(compute_rms(&speech) > 0.2);

    // 4. Kokoro sentence splitting
    let chunks = split_sentences(
        "Hello there, friend! How is your research going? Let us inspect the latest logs.",
    );
    assert_eq!(chunks.len(), 3);
}

#[tokio::test]
async fn parakeet_and_kokoro_never_fabricate_when_models_missing() {
    let stt = ParakeetSttEngine::new(None);
    assert_eq!(stt.health_check().await.status, HealthStatus::Unavailable);
    let err = stt
        .transcribe_pcm(vec![0.1f32; 1600], 16_000, 1)
        .await
        .expect_err("must fail honestly when Parakeet ONNX model is missing");
    assert!(err.to_string().contains("not configured"));

    let stt_bad_dir = ParakeetSttEngine::new(Some(PathBuf::from("/nonexistent/parakeet")));
    assert_eq!(
        stt_bad_dir.health_check().await.status,
        HealthStatus::Unavailable
    );

    let tts = KokoroTtsEngine::new(
        Some(PathBuf::from("/nonexistent/kokoro.onnx")),
        Some(PathBuf::from("/nonexistent/voices.bin")),
    );
    assert_eq!(tts.health_check().await.status, HealthStatus::Unavailable);
    let tts_err = tts
        .synthesize("Hello", "af_heart", 1.0, 1.0)
        .await
        .expect_err("must fail honestly when Kokoro ONNX files are missing");
    assert!(tts_err.to_string().contains("missing"));

    // Cancellation flag behavior
    let cap = AudioCapture::new();
    cap.cancel();
    assert_eq!(cap.current_rms(), 0.0);

    // Device enumeration runs real `pactl` (or reports error honestly if daemon absent)
    let _ = list_audio_devices().await;
}

/// Hardware/Model acceptance test — run explicitly with:
/// `CLARA_PARAKEET_ONNX_DIR=/path/to/onnx CLARA_KOKORO_ONNX=/path/to/0.onnx CLARA_KOKORO_VOICES=/path/to/0.bin cargo test -- --ignored`
#[tokio::test]
#[ignore = "requires local Parakeet and Kokoro ONNX model weights"]
async fn live_onnx_parakeet_and_kokoro_roundtrip() {
    let kokoro_model = PathBuf::from(
        std::env::var("CLARA_KOKORO_ONNX").expect("set CLARA_KOKORO_ONNX"),
    );
    let kokoro_voices = PathBuf::from(
        std::env::var("CLARA_KOKORO_VOICES").expect("set CLARA_KOKORO_VOICES"),
    );
    let parakeet_dir = PathBuf::from(
        std::env::var("CLARA_PARAKEET_ONNX_DIR").expect("set CLARA_PARAKEET_ONNX_DIR"),
    );

    let tts = KokoroTtsEngine::new(Some(kokoro_model), Some(kokoro_voices));
    tts.ensure_loaded(false).await.unwrap();
    let audio = tts
        .synthesize("Testing local speech synthesis and recognition.", "af_heart", 1.0, 1.0)
        .await
        .unwrap();
    assert!(!audio.samples.is_empty());

    let stt = ParakeetSttEngine::new(Some(parakeet_dir));
    let transcript = stt
        .transcribe_pcm(audio.samples, audio.sample_rate, 1)
        .await
        .unwrap();
    assert!(transcript.text.to_lowercase().contains("speech"));
}
