use crate::configuration::LlmConfig;
use crate::core::conversation::{ChatMessage, MessageRole};
use crate::core::prompts::{PromptComposer, PromptContextInput};
use crate::inference::{LlmCompletionRequest, LlmError, LlmProvider};
use crate::memory::orchestrator::{
    ExperienceInput, OrchestratorError, PersonaContinuityOrchestrator, PersonaMemoryContext,
};
use crate::persistence::PersonaStateRepository;
use crate::personality::bhava::{EmotionalEventInterpreter, EmotionalTransitionOutput};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;
use tokio::sync::mpsc;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("orchestrator error: {0}")]
    Orchestrator(#[from] OrchestratorError),
    #[error("bhava error: {0}")]
    Bhava(#[from] crate::personality::bhava::BhavaAuthorityError),
    #[error("persistence error: {0}")]
    Persistence(#[from] crate::persistence::repository::PersistenceError),
    #[error("LLM inference error: {0}")]
    Llm(#[from] LlmError),
    #[error("no active persona selected")]
    NoActivePersona,
    #[error("user message cannot be empty")]
    EmptyInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationTurnResult {
    pub persona_id: Uuid,
    pub conversation_id: Uuid,
    pub session_id: String,
    pub user_message: ChatMessage,
    pub assistant_message: ChatMessage,
    pub post_turn_emotion: EmotionalTransitionOutput,
    pub palace_turn_drawer_id: Option<String>,
    pub context_snapshot: PersonaMemoryContext,
}

pub struct ConversationPipeline {
    orchestrator: Arc<PersonaContinuityOrchestrator>,
    llm: Arc<dyn LlmProvider>,
}

impl ConversationPipeline {
    pub fn new(
        orchestrator: Arc<PersonaContinuityOrchestrator>,
        llm: Arc<dyn LlmProvider>,
    ) -> Self {
        Self { orchestrator, llm }
    }

    pub fn orchestrator(&self) -> &Arc<PersonaContinuityOrchestrator> {
        &self.orchestrator
    }

    pub fn llm(&self) -> &Arc<dyn LlmProvider> {
        &self.llm
    }

    /// Executes the full 21-step stateful conversation pipeline.
    pub async fn execute_turn(
        &self,
        persona_id: Option<Uuid>,
        user_text: &str,
        llm_config: &LlmConfig,
        stream_tx: Option<mpsc::Sender<String>>,
    ) -> Result<ConversationTurnResult, PipelineError> {
        if user_text.trim().is_empty() {
            return Err(PipelineError::EmptyInput);
        }

        let repo: &Arc<dyn PersonaStateRepository> = self.orchestrator.repository();

        // Step 1 & 2: Identify active persona and load configuration
        let persona = match persona_id {
            Some(id) => repo
                .get_persona(id)?
                .ok_or(OrchestratorError::PersonaNotFound(id))?,
            None => repo.get_active_persona()?.ok_or(PipelineError::NoActivePersona)?,
        };

        // Ensure an active conversation session exists (or activate persona)
        let session = match self.orchestrator.active_session(persona.id) {
            Some(s) => s,
            None => {
                self.orchestrator.activate_persona(persona.id).await?;
                self.orchestrator
                    .active_session(persona.id)
                    .ok_or(PipelineError::NoActivePersona)?
            }
        };

        // Step 3: Retrieve canonical Bhava state
        let _ = self.orchestrator.bhava().apply_time_decay(&persona);

        // Step 4 & 5: Interpret user message & process pre-turn emotional event through Bhava
        let pre_proposal = EmotionalEventInterpreter::interpret_message(
            user_text,
            &persona.emotional_config,
            "user_turn_input",
        );
        let pre_emotion = self
            .orchestrator
            .process_emotional_event(persona.id, &session.session_id, pre_proposal, Vec::new())
            .await?;

        // Persist user message to SQLite conversation_messages
        let user_msg = ChatMessage {
            id: Uuid::new_v4(),
            conversation_id: session.conversation_id,
            persona_id: persona.id,
            role: MessageRole::User,
            content: user_text.to_string(),
            emotional_snapshot_json: serde_json::to_string(&pre_emotion.resulting_state).ok(),
            palace_ref: None,
            memoria_ref: None,
            created_at: Utc::now(),
        };
        repo.append_message(&user_msg)?;

        // Steps 6, 7, 8: Retrieve Palace memories, Memoria history, build unified PersonaMemoryContext
        let context = self
            .orchestrator
            .build_conversation_context(persona.id, session.conversation_id, user_text)
            .await?;

        let recent_messages = repo.list_messages(session.conversation_id, 24)?;
        // Exclude the just-appended user message from recent_messages because PromptComposer appends it as Layer 8
        let history_without_latest: Vec<ChatMessage> = recent_messages
            .into_iter()
            .filter(|m| m.id != user_msg.id)
            .collect();

        let palace_refs_for_prompt: Vec<(String, String, String)> = context
            .relevant_memories
            .iter()
            .map(|m| {
                (
                    m.drawer_id.clone(),
                    m.room.clone(),
                    m.verbatim_content.clone(),
                )
            })
            .collect();

        let mut memoria_refs_for_prompt: Vec<(String, String)> = context
            .emotional_trajectory
            .iter()
            .rev()
            .take(5)
            .map(|t| {
                (
                    format!("emotional_trajectory:{}", t.source),
                    format!("{} mood={} intensity={:.2} trigger={}", t.timestamp.to_rfc3339(), t.mood_label, t.intensity, t.trigger),
                )
            })
            .collect();
        for rel in context.relationship_history.iter().take(4) {
            memoria_refs_for_prompt.push(("relationship_history".to_string(), rel.content.clone()));
        }

        // Steps 9, 10, 11, 12: Compose 8-layer prompt with Bhava conditioning & non-executable memories
        let composed = PromptComposer::compose(PromptContextInput {
            persona: &persona,
            bhava_conditioning: &context.bhava_conditioning_prompt,
            palace_memories: &palace_refs_for_prompt,
            memoria_history: &memoria_refs_for_prompt,
            recent_messages: &history_without_latest,
            current_user_message: user_text,
        });

        // Steps 13 & 14: Submit context to LLM & stream response
        let req = LlmCompletionRequest::from_config(llm_config, composed.messages);
        let llm_resp = if let Some(tx) = stream_tx {
            self.llm.stream_complete(req, tx).await?
        } else {
            self.llm.complete(req).await?
        };

        // Step 18a: Store verbatim turn in Palace
        let turn_idx = session.turn_counter;
        let palace_drawer_id = self
            .orchestrator
            .record_verbatim_turn(
                persona.id,
                &session.session_id,
                turn_idx,
                user_text,
                &llm_resp.content,
                3.0,
            )
            .await?;

        // Steps 15, 16, 17: Analyze conversational outcome & validate post-turn emotional proposal -> Bhava
        let combined_outcome = format!("{user_text}\n{}", llm_resp.content);
        let mut post_proposal = EmotionalEventInterpreter::interpret_message(
            &combined_outcome,
            &persona.emotional_config,
            "conversational_turn_outcome",
        );
        post_proposal.caused_by_user = false;
        let palace_refs = palace_drawer_id.iter().cloned().collect::<Vec<_>>();
        let post_emotion = self
            .orchestrator
            .process_emotional_event(
                persona.id,
                &session.session_id,
                post_proposal,
                palace_refs,
            )
            .await?;

        // Persist assistant message in SQLite with Palace ref & resulting Bhava state
        let assistant_msg = ChatMessage {
            id: Uuid::new_v4(),
            conversation_id: session.conversation_id,
            persona_id: persona.id,
            role: MessageRole::Assistant,
            content: llm_resp.content.clone(),
            emotional_snapshot_json: serde_json::to_string(&post_emotion.resulting_state).ok(),
            palace_ref: palace_drawer_id.clone(),
            memoria_ref: None,
            created_at: Utc::now(),
        };
        repo.append_message(&assistant_msg)?;

        // Step 18b & 19: Record significant conversational experience if emotional intensity/deviation warrants it
        if post_emotion.intensity >= 0.45
            || (user_text.len() > 140 && turn_idx % 3 == 0)
        {
            let title = format!("Meaningful exchange (mood: {})", post_emotion.mood_label);
            let desc = format!(
                "User: {} | Assistant: {}",
                truncate(&user_text.replace('\n', " "), 120),
                truncate(&llm_resp.content.replace('\n', " "), 140)
            );
            let _ = self
                .orchestrator
                .record_conversation_experience(
                    persona.id,
                    &session.session_id,
                    ExperienceInput {
                        title,
                        category: "conversation_milestone".to_string(),
                        description: desc,
                        emotional_relevance: post_emotion.intensity.clamp(0.1, 1.0),
                        room: None,
                        source_file: palace_drawer_id.clone(),
                        significant_for_memoria: true,
                        kg_triple: None,
                    },
                )
                .await;
        }

        // Auto-snapshot on configured turn cadence
        let cadence = persona.memory_policy.auto_snapshot_interval_turns as usize;
        if cadence > 0 && (turn_idx + 1).is_multiple_of(cadence) {
            let snap_name = format!(
                "auto_{}_turn_{}",
                persona.id.simple(),
                turn_idx + 1
            );
            let _ = self
                .orchestrator
                .create_persona_snapshot(
                    persona.id,
                    &snap_name,
                    &format!("Automatic milestone snapshot at turn {}", turn_idx + 1),
                    true,
                )
                .await;
        }

        // Step 20 & 21: Flush Bhava state (events already emitted to Inspector)
        self.orchestrator.bhava().flush_persistence(persona.id)?;

        Ok(ConversationTurnResult {
            persona_id: persona.id,
            conversation_id: session.conversation_id,
            session_id: session.session_id,
            user_message: user_msg,
            assistant_message: assistant_msg,
            post_turn_emotion: post_emotion,
            palace_turn_drawer_id: palace_drawer_id,
            context_snapshot: context,
        })
    }
}

fn truncate(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push_str("...");
    }
    out
}
