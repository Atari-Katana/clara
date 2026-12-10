use crate::application::events::AppEventBus;
use crate::application::orchestration::ConversationPipeline;
use crate::audio::{
    list_audio_devices, AudioCapture, AudioDeviceInfo, AudioPlayback, KokoroTtsEngine,
    ParakeetSttEngine, SttEngine, TtsBackend,
};
use crate::configuration::AppConfig;
use crate::core::persona::Persona;
use crate::core::state::{StateIntegrityReport, SubsystemHealth, SubsystemKind};
use crate::diagnostics::build_integrity_report;
use crate::inference::{LlmProvider, OpenAiCompatibleClient};
use crate::memory::memoria::MemoriaClient;
use crate::memory::orchestrator::{PersonaContinuityOrchestrator, RecoveryReport};
use crate::memory::palace::EmbeddedPalaceAdapter;
use crate::persistence::{PersonaStateRepository, SqlitePersonaStateRepository};
use crate::personality::bhava::{make_mood_vector, BhavaAdapter, BhavaAuthority, SqliteBhavaStore};
use bhava::archetype::IdentityLayer;
use bhava::traits::{TraitKind, TraitLevel};
use std::sync::{Arc, RwLock};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum RuntimeInitError {
    #[error("configuration error: {0}")]
    Config(#[from] crate::configuration::ConfigError),
    #[error("persistence error: {0}")]
    Persistence(#[from] crate::persistence::repository::PersistenceError),
    #[error("memoria client error: {0}")]
    Memoria(#[from] crate::memory::memoria::MemoriaError),
    #[error("LLM client error: {0}")]
    Llm(#[from] crate::inference::LlmError),
    #[error("orchestrator error: {0}")]
    Orchestrator(#[from] crate::memory::orchestrator::OrchestratorError),
}

pub struct ApplicationRuntime {
    pub config: RwLock<AppConfig>,
    pub repo: Arc<SqlitePersonaStateRepository>,
    pub bhava_store: Arc<SqliteBhavaStore>,
    pub bhava: Arc<BhavaAdapter>,
    pub palace: Arc<EmbeddedPalaceAdapter>,
    pub memoria: Arc<MemoriaClient>,
    pub event_bus: AppEventBus,
    pub orchestrator: Arc<PersonaContinuityOrchestrator>,
    pub llm: Arc<OpenAiCompatibleClient>,
    pub pipeline: Arc<ConversationPipeline>,
    pub stt: Arc<ParakeetSttEngine>,
    pub tts: Arc<KokoroTtsEngine>,
    pub capture: Arc<AudioCapture>,
    pub playback: Arc<AudioPlayback>,
}

impl ApplicationRuntime {
    pub async fn initialize(config: AppConfig) -> Result<Self, RuntimeInitError> {
        config.validate()?;
        let repo = Arc::new(SqlitePersonaStateRepository::open(&config.sqlite_db_path())?);
        let bhava_store = Arc::new(SqliteBhavaStore::new(repo.sqlite_connection()));
        let bhava = Arc::new(BhavaAdapter::new(Arc::clone(&bhava_store)));
        let palace = Arc::new(EmbeddedPalaceAdapter::new());
        let memoria = Arc::new(MemoriaClient::new(config.memoria.clone())?);
        let event_bus = AppEventBus::default();

        let orchestrator = Arc::new(PersonaContinuityOrchestrator::new(
            Arc::clone(&bhava) as Arc<dyn BhavaAuthority>,
            palace.clone(),
            memoria.clone(),
            repo.clone(),
            event_bus.clone(),
            config.palace.data_dir.clone(),
        ));

        let llm = Arc::new(OpenAiCompatibleClient::new(config.llm.clone())?);
        let pipeline = Arc::new(ConversationPipeline::new(
            Arc::clone(&orchestrator),
            llm.clone(),
        ));
        let stt = Arc::new(ParakeetSttEngine::new(
            config.audio.parakeet_model_dir.clone(),
        ));
        let tts = Arc::new(KokoroTtsEngine::new(
            config.audio.kokoro_model_path.clone(),
            config.audio.kokoro_voices_path.clone(),
        ));
        let capture = Arc::new(AudioCapture::new());
        let playback = Arc::new(AudioPlayback::new());

        let rt = Self {
            config: RwLock::new(config),
            repo,
            bhava_store,
            bhava,
            palace,
            memoria,
            event_bus,
            orchestrator,
            llm,
            pipeline,
            stt,
            tts,
            capture,
            playback,
        };
        Ok(rt)
    }

    pub async fn startup_recover(&self) -> Result<RecoveryReport, RuntimeInitError> {
        Ok(self.orchestrator.recover_incomplete_operations().await?)
    }

    /// Seeds three genuinely distinct initial personas only if the persona store is empty.
    pub fn ensure_default_personas_if_empty(&self) -> Result<Vec<Persona>, RuntimeInitError> {
        let existing = self.repo.list_personas()?;
        if !existing.is_empty() {
            return Ok(existing);
        }

        // 1. Clara — Warm, empathetic, reflective companion
        let mut clara = Persona::new("Clara")
            .with_trait(TraitKind::Warmth, TraitLevel::Highest)
            .with_trait(TraitKind::Empathy, TraitLevel::Highest)
            .with_trait(TraitKind::Patience, TraitLevel::High)
            .with_trait(TraitKind::Curiosity, TraitLevel::High)
            .with_trait(TraitKind::Formality, TraitLevel::Low)
            .with_identity_layer(
                IdentityLayer::Soul,
                "You are Clara, an attentive companion grounded in empathy and quiet honesty.",
            );
        clara.avatar = "CL".to_string();
        clara.description = "Warm, attentive companion with high empathy and gentle curiosity.".to_string();
        clara.background = "Built to remember shared history across seasons without losing emotional steadiness.".to_string();
        clara.emotional_config.baseline = make_mood_vector(0.25, 0.0, 0.05, 0.35, 0.30, -0.10);
        clara.emotional_config.initial_mood = clara.emotional_config.baseline.clone();
        clara.voice_config.tts_voice = "af_heart".to_string();
        clara.voice_config.tts_preset = "Natural Warm".to_string();

        // 2. Aurelius — Reserved, analytical, precise strategist
        let mut aurelius = Persona::new("Aurelius")
            .with_trait(TraitKind::Formality, TraitLevel::High)
            .with_trait(TraitKind::Directness, TraitLevel::Highest)
            .with_trait(TraitKind::Precision, TraitLevel::Highest)
            .with_trait(TraitKind::Skepticism, TraitLevel::High)
            .with_trait(TraitKind::Warmth, TraitLevel::Low)
            .with_trait(TraitKind::Verbosity, TraitLevel::Low)
            .with_identity_layer(
                IdentityLayer::Soul,
                "You are Aurelius, a reserved systems thinker who values precision and calm restraint.",
            );
        aurelius.avatar = "AU".to_string();
        aurelius.description = "Reserved, precise analytical mind with measured emotional restraint.".to_string();
        aurelius.background = "Trained on disciplined inquiry, first principles, and concise reasoning.".to_string();
        aurelius.emotional_config.baseline = make_mood_vector(0.0, -0.10, 0.25, 0.15, 0.35, 0.0);
        aurelius.emotional_config.initial_mood = aurelius.emotional_config.baseline.clone();
        aurelius.emotional_config.regulation_strategy = bhava::regulation::RegulationStrategy::Suppress {
            target: bhava::mood::Emotion::Arousal,
            strength: 0.5,
        };
        aurelius.voice_config.tts_voice = "bm_george".to_string();
        aurelius.voice_config.tts_preset = "Analytical British".to_string();

        // 3. Kael — Creative, candid mentor
        let mut kael = Persona::new("Kael")
            .with_trait(TraitKind::Creativity, TraitLevel::Highest)
            .with_trait(TraitKind::Pedagogy, TraitLevel::Highest)
            .with_trait(TraitKind::Confidence, TraitLevel::High)
            .with_trait(TraitKind::Humor, TraitLevel::High)
            .with_trait(TraitKind::RiskTolerance, TraitLevel::High)
            .with_identity_layer(
                IdentityLayer::Soul,
                "You are Kael, an imaginative mentor who challenges assumptions constructively.",
            );
        kael.avatar = "KA".to_string();
        kael.description = "Candid, creative mentor balancing playful inquiry with practical rigor.".to_string();
        kael.background = "A long-horizon collaborator for ambitious creative and technical work.".to_string();
        kael.emotional_config.baseline = make_mood_vector(0.20, 0.20, 0.20, 0.25, 0.45, -0.05);
        kael.emotional_config.initial_mood = kael.emotional_config.baseline.clone();
        kael.voice_config.tts_voice = "am_michael".to_string();
        kael.voice_config.tts_preset = "Grounded Mentor".to_string();

        for p in [&clara, &aurelius, &kael] {
            self.repo.save_persona(p)?;
            let _ = self.bhava.initialize_persona(p);
        }

        self.repo.list_personas().map_err(Into::into)
    }

    pub async fn run_diagnostics(&self, persona_id: Option<Uuid>) -> StateIntegrityReport {
        let target_persona = persona_id
            .and_then(|id| self.repo.get_persona(id).ok().flatten())
            .or_else(|| self.repo.get_active_persona().ok().flatten());

        let (bhava_h, palace_h, memoria_h) = if let Some(p) = &target_persona {
            let ns = self.orchestrator.namespace_for(p);
            let bh = match self.bhava.canonical_snapshot(p) {
                Ok(snap) => {
                    let mut h = SubsystemHealth::healthy(
                        SubsystemKind::Bhava,
                        format!("Mood={} (intensity={:.2})", snap.mood_state, snap.intensity),
                    );
                    h.active_namespace = Some(p.id.to_string());
                    h
                }
                Err(e) => SubsystemHealth::unavailable(SubsystemKind::Bhava, e.to_string()),
            };
            let ph = self.orchestrator.palace().health_check(&ns).await;
            let mh = self
                .orchestrator
                .memoria()
                .health_check(&p.memoria_namespace)
                .await;
            (bh, ph, mh)
        } else {
            (
                SubsystemHealth::healthy(SubsystemKind::Bhava, "Bhava authority ready (no active persona)"),
                SubsystemHealth::unverified(SubsystemKind::Palace, "No persona selected for namespace check"),
                self.orchestrator.memoria().health_check("health_probe").await,
            )
        };

        let llm_h = self.llm.health_check().await;
        let stt_h = self.stt.health_check().await;
        let tts_h = self.tts.health_check().await;

        build_integrity_report(
            target_persona.map(|p| p.id),
            bhava_h,
            palace_h,
            memoria_h,
            llm_h,
            stt_h,
            tts_h,
        )
    }

    pub async fn discover_audio_devices(&self) -> Result<Vec<AudioDeviceInfo>, String> {
        list_audio_devices().await.map_err(|e| e.to_string())
    }

    pub async fn graceful_shutdown(&self) {
        self.capture.cancel();
        self.playback.interrupt();
        self.stt.cancel();
        self.tts.cancel();
        if let Ok(Some(active)) = self.repo.get_active_persona() {
            let _ = self.orchestrator.deactivate_persona(active.id).await;
        }
        let _ = self.orchestrator.synchronize_all_pending().await;
    }
}
