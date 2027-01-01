//! Native foreground AI conversation transaction.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use bot_adapters::openrouter_chat::OpenRouterPricingCache;
use bot_core::ai_pricing::calculate_billing_for_segments;
use bot_core::ai_prompt::{
    ConversationPromptInput, HistoryMessage, PromptContent, PromptImage, PromptMessage, PromptRole,
    RetrievedMessage, build_conversation_prompt, build_system_prompt,
};
use bot_core::ai_reserve::{
    EstimatedMessage, TokenEstimateValue, chat_output_token_limit,
    estimate_chat_reserve_credit_units_with_pricing,
};
use bot_core::ai_response_cleanup::cleanup_response;
use bot_core::ai_usage::stable_provider_segment_id;
use bot_core::chat_model::ChatModel;
use bot_core::locale::{Locale, format_date};
use bot_core::provider_pricing::VENICE_PROVIDER;
use bot_core::provider_stream_policy::ProviderStreamEvent;
use bot_core::text_cleanup::sanitize_summary_text;
use chrono::{DateTime, FixedOffset, Offset, Utc};
use serde_json::{Map, Value, json};

use crate::ai_dispatch::{
    AiConversationInput, AiConversationSource, AiDelivery, AiPreparation, AiReplyMetadata,
    AiStreamEvent, CreditlessLimit, LinkImage,
};
use crate::chat_tool_loop::{
    ChatRoundStream, ChatToolLoopError, ChatToolLoopEvent, NativeToolRuntime, provider_error_kind,
    run_chat_tool_loop_events,
};
use crate::compaction_scheduler::{
    CompactionScheduleContext, MemoryCompactionPlan, MemoryCompactionScheduler, PayerSource,
};
use crate::error_text;
use crate::media::{MediaExecution, MediaKind, MediaPipelineError, MediaRuntime, PreparedMedia};
use crate::youtube::YoutubeContextRuntime;

const MAX_HISTORY_MESSAGES: usize = 40;
const MAX_SUMMARY_MESSAGES: usize = 200;
const SYSTEM_CONTEXT_EXTRA_TOKENS_ESTIMATE: i64 = 4_000;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConversationMemory {
    pub summary: Option<String>,
    pub history: Vec<HistoryMessage>,
    pub retrieved: Vec<RetrievedMessage>,
    pub compaction_plan: Option<MemoryCompactionPlan>,
    /// The message being replied to is the last entry of `history`.
    pub reply_target_is_latest: bool,
}

pub trait ConversationState {
    fn reply_metadata(
        &mut self,
        chat_id: &str,
        message_id: &str,
    ) -> Result<Option<AiReplyMetadata>, String>;

    fn load_memory(
        &mut self,
        chat_id: &str,
        search_text: &str,
        reply_to_message_id: Option<&str>,
        current_message_id: Option<&str>,
        max_history_messages: usize,
    ) -> Result<ConversationMemory, String>;

    fn record_incoming(&mut self, input: &AiConversationInput) -> Result<(), String>;

    /// Save a delivered reply. `tool_notes` lists the calls behind it that
    /// changed something, so later messages can see what it did.
    fn record_outgoing(
        &mut self,
        input: &AiConversationInput,
        sent_message_id: Option<i64>,
        text: &str,
        tool_notes: &[String],
    ) -> Result<(), String>;

    fn load_summary_memory(
        &mut self,
        chat_id: &str,
        max_history_messages: usize,
    ) -> Result<ConversationMemory, String> {
        self.load_memory(chat_id, "", None, None, max_history_messages)
    }

    /// Keeps a reply that could not be delivered, so a retry of the same
    /// update can send it without running the model and its tools again.
    fn save_undelivered_reply(&mut self, operation_id: &str, reply: &str) -> Result<(), String>;

    /// Returns the reply an earlier attempt could not deliver. It stays
    /// saved until a resend ends, so a crash during the resend loses nothing.
    fn load_undelivered_reply(&mut self, operation_id: &str) -> Result<Option<String>, String>;

    /// Removes a saved reply once it needs no further resend.
    fn clear_undelivered_reply(&mut self, operation_id: &str) -> Result<(), String>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReserveRequest {
    pub user_id: i64,
    pub chat_id: Option<i64>,
    pub operation_id: String,
    pub reservation_id: String,
    pub amount: i64,
    pub creditless_user_hourly_limit: i64,
    pub group_pays_first: bool,
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveDenial {
    CreditlessHourlyCap {
        limit: i64,
    },
    /// The operation was already settled or refunded, so this is a retry of
    /// an update an earlier attempt already handled.
    AlreadySettled,
}

impl ReserveDenial {
    #[must_use]
    pub const fn hourly_limit(self) -> Option<i64> {
        match self {
            Self::CreditlessHourlyCap { limit } => Some(limit),
            Self::AlreadySettled => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReserveDecision {
    pub authorized: bool,
    pub user_balance: i64,
    pub chat_balance: i64,
    pub source: Option<PayerSource>,
    pub denial: Option<ReserveDenial>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProviderSegmentRequest {
    pub user_id: i64,
    pub chat_id: Option<i64>,
    pub operation_id: String,
    pub segment_id: String,
    pub segment: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettlementRequest {
    pub user_id: i64,
    pub chat_id: Option<i64>,
    pub operation_id: String,
    pub actual_credit_units: i64,
    pub delivered: bool,
    pub reason: String,
    pub billing_segments: Vec<Value>,
}

pub trait ConversationBilling {
    fn reserve(&mut self, request: ReserveRequest) -> Result<ReserveDecision, String>;

    fn record_segment(&mut self, request: ProviderSegmentRequest) -> Result<(), String>;

    fn settle(&mut self, request: SettlementRequest) -> Result<(), String>;

    fn abort_operation(&mut self, operation_id: &str) -> Result<(), String>;

    fn release_operation(&mut self, operation_id: &str);

    /// Returns `Ok(None)` when balances cannot be read.
    fn personal_balance(&mut self, user_id: i64) -> Result<Option<i64>, String>;
}

/// One billing shared by the reply and the tools it runs, so a tool holds
/// credits under the reply's operation with the payer the reply chose.
impl<Billing: ConversationBilling> ConversationBilling for Arc<Mutex<Billing>> {
    fn reserve(&mut self, request: ReserveRequest) -> Result<ReserveDecision, String> {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reserve(request)
    }

    fn record_segment(&mut self, request: ProviderSegmentRequest) -> Result<(), String> {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_segment(request)
    }

    fn settle(&mut self, request: SettlementRequest) -> Result<(), String> {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .settle(request)
    }

    fn abort_operation(&mut self, operation_id: &str) -> Result<(), String> {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .abort_operation(operation_id)
    }

    fn release_operation(&mut self, operation_id: &str) {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .release_operation(operation_id);
    }

    fn personal_balance(&mut self, user_id: i64) -> Result<Option<i64>, String> {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .personal_balance(user_id)
    }
}

/// Holds credits for a tool's cost under the reply's operation, like the
/// reply's own context extension. The reply's settlement then charges what
/// the tool really cost and gives back the rest.
pub struct ReplyCredits<Billing> {
    billing: Billing,
    input: AiConversationInput,
    holds: usize,
}

impl<Billing> ReplyCredits<Billing> {
    #[must_use]
    pub fn new(billing: Billing, input: &AiConversationInput) -> Self {
        Self {
            billing,
            input: input.clone(),
            holds: 0,
        }
    }
}

/// Holds credits for a tool's cost before the tool spends them.
pub trait CreditHold {
    /// Holds `amount` credit units for `kind`, or says why it could not.
    fn hold(&mut self, kind: &str, amount: i64) -> Result<ReserveDecision, String>;
}

impl<Billing: ConversationBilling> CreditHold for ReplyCredits<Billing> {
    fn hold(&mut self, kind: &str, amount: i64) -> Result<ReserveDecision, String> {
        self.holds += 1;
        let operation_id = operation_id(&self.input);
        let metadata = Map::from_iter([
            ("operation_id".to_owned(), json!(operation_id)),
            ("message_id".to_owned(), json!(self.input.message_id.0)),
            ("origin_chat_id".to_owned(), json!(self.input.chat_id.0)),
            ("usage_tag".to_owned(), json!(kind)),
            ("reserved_credit_units".to_owned(), json!(amount)),
            ("credit_scale".to_owned(), json!(100)),
        ]);
        self.billing.reserve(ReserveRequest {
            user_id: self.input.sender_id.0,
            chat_id: group_chat_id(&self.input),
            reservation_id: format!("{operation_id}:{kind}:{}", self.holds),
            operation_id,
            amount,
            creditless_user_hourly_limit: self.input.creditless_limit.hourly(),
            group_pays_first: self.input.group_pays_first,
            metadata,
        })
    }
}

pub trait ConversationToolFactory {
    type Tools: NativeToolRuntime;

    fn create(&mut self, input: &AiConversationInput) -> Result<Self::Tools, String>;
}

#[derive(Debug, Clone)]
struct PendingConversation {
    input: AiConversationInput,
    text: String,
    segments: Vec<Value>,
    kind: PendingKind,
    compaction_plan: Option<MemoryCompactionPlan>,
    compaction_payer: Option<PayerSource>,
    tool_notes: Vec<String>,
    /// The reply is the confirmation of a tool that already ran, sent in
    /// place of an answer the model failed to give. It is true, so it is
    /// kept in the history even though the model did not write it.
    tool_fallback: bool,
}

/// A reply whose delivery failed, kept for a retry of the same update.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct UndeliveredReply {
    text: String,
    /// Whether the reply belongs in the chat history once delivered.
    record: bool,
    tool_notes: Vec<String>,
}

/// A saved reply that a retry is sending again.
struct Redelivery {
    input: AiConversationInput,
    reply: UndeliveredReply,
}

/// A partial answer at least this long is delivered when the stream fails.
const MIN_KEPT_PARTIAL_REPLY_CHARS: usize = 80;

#[derive(Debug, Clone, Copy)]
enum PendingKind {
    Conversation { provider_failed: bool },
    MediaCommand,
    SummaryCommand { provider_failed: bool },
}

#[derive(Debug, Default)]
struct PreparedConversationMedia {
    execution: Option<MediaExecution>,
    image: Option<PromptImage>,
    segments: Vec<Value>,
    reserve_decision: Option<ReserveDecision>,
    diagnostics: Vec<String>,
}

#[derive(Debug, Default)]
struct PreparedYoutubeContext {
    matched: bool,
    context: Option<String>,
    transcript: Option<String>,
    segments: Vec<Value>,
    reserve_decision: Option<ReserveDecision>,
    diagnostics: Vec<String>,
    failed: bool,
}

struct PreparedPrompt<Tools> {
    messages: Vec<PromptMessage>,
    tools: Tools,
    compaction_plan: Option<MemoryCompactionPlan>,
}

pub struct NativeConversation<Provider, Tools, State, Billing> {
    provider: Provider,
    uncensored_provider: Option<Provider>,
    tools: Tools,
    state: State,
    billing: Billing,
    persona: String,
    model: String,
    max_tool_rounds: usize,
    media: Option<Box<dyn MediaRuntime>>,
    uncensored_media: Option<Box<dyn MediaRuntime>>,
    youtube: Option<Box<dyn YoutubeContextRuntime>>,
    compaction_scheduler: Option<Box<dyn MemoryCompactionScheduler>>,
    openrouter_pricing: Option<Arc<OpenRouterPricingCache>>,
    pending: HashMap<String, PendingConversation>,
    redeliveries: HashMap<String, Redelivery>,
}

impl<Provider, Tools, State, Billing> NativeConversation<Provider, Tools, State, Billing> {
    #[must_use]
    pub fn new(
        provider: Provider,
        tools: Tools,
        state: State,
        billing: Billing,
        persona: &str,
        model: &str,
        max_tool_rounds: usize,
    ) -> Self {
        Self {
            provider,
            uncensored_provider: None,
            tools,
            state,
            billing,
            persona: persona.to_owned(),
            model: model.to_owned(),
            max_tool_rounds,
            media: None,
            uncensored_media: None,
            youtube: None,
            compaction_scheduler: None,
            openrouter_pricing: None,
            pending: HashMap::new(),
            redeliveries: HashMap::new(),
        }
    }

    #[must_use]
    pub fn with_openrouter_pricing(mut self, pricing: Arc<OpenRouterPricingCache>) -> Self {
        self.openrouter_pricing = Some(pricing);
        self
    }

    /// Answers the chats that pick the uncensored model with `provider`.
    #[must_use]
    pub fn with_uncensored_model(mut self, provider: Provider) -> Self {
        self.uncensored_provider = Some(provider);
        self
    }

    /// The provider and model that answer a message.
    fn chat_model(&self, input: &AiConversationInput) -> (&Provider, &str) {
        match (input.chat_model, &self.uncensored_provider) {
            (ChatModel::Uncensored, Some(provider)) => (provider, ChatModel::Uncensored.id()),
            _ => (&self.provider, &self.model),
        }
    }

    #[must_use]
    pub fn with_media(mut self, media: Box<dyn MediaRuntime>) -> Self {
        self.media = Some(media);
        self
    }

    /// Reads the media of the chats that pick the uncensored model. The
    /// others, and all of them without it, use [`Self::with_media`].
    #[must_use]
    pub fn with_uncensored_media(mut self, media: Box<dyn MediaRuntime>) -> Self {
        self.uncensored_media = Some(media);
        self
    }

    fn media_for(
        &mut self,
        input: &AiConversationInput,
    ) -> Result<&mut Box<dyn MediaRuntime>, String> {
        match (input.chat_model, &mut self.uncensored_media) {
            (ChatModel::Uncensored, Some(media)) => Ok(media),
            _ => self
                .media
                .as_mut()
                .ok_or_else(|| "native media runtime disappeared".to_owned()),
        }
    }

    #[must_use]
    pub fn with_youtube(mut self, youtube: Box<dyn YoutubeContextRuntime>) -> Self {
        self.youtube = Some(youtube);
        self
    }

    #[must_use]
    pub fn with_compaction_scheduler(
        mut self,
        scheduler: Box<dyn MemoryCompactionScheduler>,
    ) -> Self {
        self.compaction_scheduler = Some(scheduler);
        self
    }

    fn preparation_error(locale: Locale) -> &'static str {
        match locale {
            Locale::Es => "Me quedé reculando y no te pude responder. Probá de nuevo",
            Locale::En => "I could not answer. Try again",
        }
    }

    /// What a refused reservation sends. A retry of an update an earlier
    /// attempt already answered (or refunded) ends silently instead of
    /// claiming the credits ran out.
    fn denied(input: &AiConversationInput, decision: &ReserveDecision) -> AiPreparation {
        if decision.denial == Some(ReserveDenial::AlreadySettled) {
            AiPreparation::Silent {
                diagnostics: vec![format!(
                    "AI message {} was already settled; the retry sends nothing",
                    input.message_id.0
                )],
            }
        } else if input.spontaneous {
            AiPreparation::silent()
        } else {
            AiPreparation::reply(Self::insufficient(input.locale, input, decision), None)
        }
    }

    fn insufficient(
        locale: Locale,
        input: &AiConversationInput,
        decision: &ReserveDecision,
    ) -> String {
        if let Some(ReserveDenial::CreditlessHourlyCap { limit }) = decision.denial {
            if matches!(input.creditless_limit, CreditlessLimit::Member(_)) {
                // Say it is the member's own limit, so nobody reads it as
                // the group's limit for everyone.
                return match (limit, locale) {
                    (0, Locale::Es) => {
                        "Un admin hizo que el grupo no te pague mensajes de IA, boludo. Cargá créditos con /topup si querés seguir"
                            .to_owned()
                    }
                    (0, Locale::En) => {
                        "An admin stopped the group from paying for your AI messages. Use /topup to keep going"
                            .to_owned()
                    }
                    (1, Locale::Es) => {
                        "Un admin te limitó a 1 mensaje de IA por hora pagado por el grupo, boludo. Cargá créditos con /topup si querés seguir"
                            .to_owned()
                    }
                    (1, Locale::En) => {
                        "An admin limited you to 1 group-funded AI message per hour. Use /topup to keep going"
                            .to_owned()
                    }
                    (_, Locale::Es) => format!(
                        "Un admin te limitó a {limit} mensajes de IA por hora pagados por el grupo, boludo. Cargá créditos con /topup si querés seguir"
                    ),
                    (_, Locale::En) => format!(
                        "An admin limited you to {limit} group-funded AI messages per hour. Use /topup to keep going"
                    ),
                };
            }
            return match (limit, locale) {
                // A zero limit is no hourly allowance at all, so there is no
                // limit to reach.
                (0, Locale::Es) => {
                    "El grupo no te paga mensajes de IA, boludo. Cargá créditos con /topup si querés seguir"
                        .to_owned()
                }
                (0, Locale::En) => {
                    "The group doesn't pay for your AI messages. Use /topup to keep going".to_owned()
                }
                (1, Locale::Es) => {
                    "Llegaste al límite de 1 mensaje de IA por hora que paga el grupo, boludo. Cargá créditos con /topup si querés seguir"
                        .to_owned()
                }
                (1, Locale::En) => {
                    "You reached the limit of 1 group-funded AI message per hour. Use /topup to keep going"
                        .to_owned()
                }
                (_, Locale::Es) => format!(
                    "Llegaste al límite de {limit} mensajes de IA por hora que paga el grupo, boludo. Cargá créditos con /topup si querés seguir"
                ),
                (_, Locale::En) => format!(
                    "You reached the limit of {limit} group-funded AI messages per hour. Use /topup to keep going"
                ),
            };
        }
        if matches!(input.chat_type.as_str(), "group" | "supergroup") {
            match locale {
                Locale::Es => format!(
                    "Se quedaron secos de créditos de IA en este grupo, boludo\n\nTu saldo personal: {}\nSaldo del grupo: {}\n\nMetele /topup por privado y, si querés, pasale saldo al grupo con /transfer <monto>. Para ver bien la miseria, mandá /balance",
                    format_credit_units(decision.user_balance),
                    format_credit_units(decision.chat_balance),
                ),
                Locale::En => format!(
                    "This group is out of AI credits\n\nYour personal balance: {}\nGroup balance: {}\n\nUse /topup in private and /transfer <amount> to fund the group. Use /balance to see the balances",
                    format_credit_units(decision.user_balance),
                    format_credit_units(decision.chat_balance),
                ),
            }
        } else {
            match locale {
                Locale::Es => format!(
                    "Te quedaste seco de créditos de IA, boludo. Saldo: {}\nMetele /topup si querés que siga laburando",
                    format_credit_units(decision.user_balance),
                ),
                Locale::En => format!(
                    "You are out of AI credits. Balance: {}\nUse /topup to add more",
                    format_credit_units(decision.user_balance),
                ),
            }
        }
    }
}

impl<Provider, ToolFactory, State, Billing>
    NativeConversation<Provider, ToolFactory, State, Billing>
where
    Provider: ChatRoundStream,
    ToolFactory: ConversationToolFactory,
    State: ConversationState,
    Billing: ConversationBilling,
{
    /// The reply an earlier attempt of this update prepared but could not
    /// deliver. A retry sends it again instead of running the model and its
    /// tools a second time, which could repeat what they did (a poll, a
    /// task). A store failure falls back to the normal path, where billing
    /// refuses a settled operation and the retry ends silently.
    fn saved_reply(
        &mut self,
        operation_id: &str,
        input: &AiConversationInput,
    ) -> Option<AiPreparation> {
        let saved = match self.state.load_undelivered_reply(operation_id) {
            Ok(saved) => saved?,
            Err(error) => {
                eprintln!("AI undelivered reply read failed operation={operation_id}: {error}");
                return None;
            }
        };
        let Ok(reply) = serde_json::from_str::<UndeliveredReply>(&saved) else {
            eprintln!("AI undelivered reply is invalid operation={operation_id}");
            // The normal path answers instead and saves a new reply if needed.
            let _cleared = self.state.clear_undelivered_reply(operation_id);
            return None;
        };
        let text = reply.text.clone();
        self.redeliveries.insert(
            operation_id.to_owned(),
            Redelivery {
                input: input.clone(),
                reply,
            },
        );
        Some(AiPreparation::Reply {
            text,
            completion_id: Some(operation_id.to_owned()),
            diagnostics: vec![format!(
                "AI reply resent from an earlier attempt operation={operation_id}"
            )],
        })
    }

    /// A reply sent after this attempt already settled its operation, such
    /// as a refusal after an early refund. Billing has nothing left to do,
    /// but a failed send must still be saved: a retry finds the operation
    /// settled and would otherwise end silently.
    fn settled_reply(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
        preparation: AiPreparation,
    ) -> AiPreparation {
        let AiPreparation::Reply {
            text, diagnostics, ..
        } = preparation
        else {
            return preparation;
        };
        self.redeliveries.insert(
            operation_id.to_owned(),
            Redelivery {
                input: input.clone(),
                reply: UndeliveredReply {
                    text: text.clone(),
                    record: false,
                    tool_notes: Vec::new(),
                },
            },
        );
        AiPreparation::Reply {
            text,
            completion_id: Some(operation_id.to_owned()),
            diagnostics,
        }
    }

    fn save_undelivered(
        &mut self,
        operation_id: &str,
        reply: &UndeliveredReply,
    ) -> Result<(), String> {
        let encoded = serde_json::to_string(reply).map_err(error_text)?;
        self.state.save_undelivered_reply(operation_id, &encoded)
    }

    /// Finishes a resent reply. Billing settled on the first attempt, so
    /// only the history is left, or the reply is kept for the next retry.
    fn finish_redelivery(
        &mut self,
        delivery: &AiDelivery,
        redelivery: &Redelivery,
    ) -> Result<(), String> {
        if !delivery.delivered && delivery.retry {
            // Saved for the next retry. A resent reply is saved already, but a
            // reply this attempt settled early is not.
            return self.save_undelivered(&delivery.completion_id, &redelivery.reply);
        }
        // Cleared first: a reply in the history must not be sent again.
        self.state
            .clear_undelivered_reply(&delivery.completion_id)?;
        if delivery.delivered && redelivery.reply.record {
            self.state.record_outgoing(
                &redelivery.input,
                delivery.sent_message_id.map(|id| id.0),
                &redelivery.reply.text,
                &redelivery.reply.tool_notes,
            )?;
        }
        Ok(())
    }

    fn reserve(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
        reservation_kind: &str,
        amount: i64,
        estimated_prompt_messages: usize,
    ) -> Result<ReserveDecision, String> {
        let mut metadata = Map::from_iter([
            ("operation_id".to_owned(), json!(operation_id)),
            ("message_id".to_owned(), json!(input.message_id.0)),
            ("origin_chat_id".to_owned(), json!(input.chat_id.0)),
            ("usage_tag".to_owned(), json!(reservation_kind)),
            ("reserved_credit_units".to_owned(), json!(amount)),
            (
                "estimated_prompt_messages".to_owned(),
                json!(estimated_prompt_messages),
            ),
            ("model".to_owned(), json!(self.chat_model(input).1)),
        ]);
        metadata.insert("credit_scale".to_owned(), json!(100));
        self.billing.reserve(ReserveRequest {
            user_id: input.sender_id.0,
            chat_id: group_chat_id(input),
            operation_id: operation_id.to_owned(),
            reservation_id: format!("{operation_id}:{reservation_kind}"),
            amount,
            creditless_user_hourly_limit: input.creditless_limit.hourly(),
            group_pays_first: input.group_pays_first,
            metadata,
        })
    }

    fn settle_immediately(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
        reason: &str,
    ) -> Result<(), String> {
        self.billing.settle(SettlementRequest {
            user_id: input.sender_id.0,
            chat_id: group_chat_id(input),
            operation_id: operation_id.to_owned(),
            actual_credit_units: 0,
            delivered: false,
            reason: reason.to_owned(),
            billing_segments: Vec::new(),
        })
    }

    fn finish_preparation<T>(
        &mut self,
        operation_id: &str,
        result: Result<T, String>,
    ) -> Result<T, String> {
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                self.pending.remove(operation_id);
                self.billing
                    .abort_operation(operation_id)
                    .map_err(|abort_error| {
                        format!("{error}; operation abort failed: {abort_error}")
                    })?;
                Err(error)
            }
        }
    }

    fn prompt(
        &mut self,
        input: &AiConversationInput,
        media_context: Option<&MediaExecution>,
        image_context: Option<&PromptImage>,
        link_context: Option<&str>,
    ) -> Result<PreparedPrompt<ToolFactory::Tools>, String> {
        let tools = self.tools.create(input)?;
        let memory = self.state.load_memory(
            &input.chat_id.0.to_string(),
            &input.message_text,
            input
                .reply_to_message_id
                .map(|id| id.0.to_string())
                .as_deref(),
            Some(&input.message_id.0.to_string()),
            MAX_HISTORY_MESSAGES,
        )?;
        let date = formatted_date(input.timestamp, input.timezone_offset_hours, input.locale);
        let mut messages = vec![PromptMessage::text(
            PromptRole::System,
            build_system_prompt(&self.persona, input.locale, &date, true, false),
        )];
        let mut conversation = build_conversation_prompt(&ConversationPromptInput {
            locale: input.locale,
            chat_type: input.chat_type.clone(),
            chat_title: input.chat_title.clone(),
            first_name: input.sender_first_name.clone(),
            username: input.sender_username.clone(),
            formatted_time: formatted_time(input.timestamp, input.timezone_offset_hours),
            timezone_offset_hours: input.timezone_offset_hours,
            message_text: input.message_text.clone(),
            reply_context: input.reply_context.clone(),
            reply_target_is_latest: memory.reply_target_is_latest,
            link_context: link_context.map(str::to_owned),
            enable_web_search: true,
            summary: memory.summary,
            history: memory.history,
            retrieved: memory.retrieved,
        });
        if let Some(media) = media_context {
            append_media_context(&mut conversation, media, input.locale);
        }
        if let Some(image) = image_context {
            append_image_context(&mut conversation, image, input.locale);
        }
        messages.extend(conversation);
        Ok(PreparedPrompt {
            messages,
            tools,
            compaction_plan: memory.compaction_plan,
        })
    }

    fn prepare_youtube(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
    ) -> Result<PreparedYoutubeContext, String> {
        let Some(reserve_amount) = self
            .youtube
            .as_mut()
            .map(|runtime| {
                runtime.reserve_credit_units(&input.message_text, input.reply_context.as_deref())
            })
            .transpose()?
            .flatten()
        else {
            return Ok(PreparedYoutubeContext::default());
        };
        let reserve_decision = if reserve_amount > 0 {
            Some(self.reserve(input, operation_id, "youtube_transcript", reserve_amount, 0)?)
        } else {
            None
        };
        if reserve_decision
            .as_ref()
            .is_some_and(|decision| !decision.authorized)
        {
            return Ok(PreparedYoutubeContext {
                matched: true,
                reserve_decision,
                ..PreparedYoutubeContext::default()
            });
        }
        let runtime = self.youtube.as_mut().ok_or("YouTube runtime disappeared")?;
        match runtime.prepare(&input.message_text, input.reply_context.as_deref()) {
            Ok(Some(preparation)) => Ok(PreparedYoutubeContext {
                matched: true,
                context: preparation.context,
                transcript: preparation.transcript,
                segments: preparation.billing_segment.into_iter().collect(),
                reserve_decision,
                diagnostics: preparation.diagnostics,
                failed: preparation.failed,
            }),
            Ok(None) => Ok(PreparedYoutubeContext {
                matched: true,
                reserve_decision,
                ..PreparedYoutubeContext::default()
            }),
            Err(error) => Ok(PreparedYoutubeContext {
                matched: true,
                reserve_decision,
                diagnostics: vec![format!("YouTube transcript preparation failed: {error}")],
                failed: true,
                ..PreparedYoutubeContext::default()
            }),
        }
    }

    /// Puts the picture behind a link in the prompt. Failing only costs the
    /// picture: the turn goes on, and the model is told it's missing.
    fn prepare_link_image(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
    ) -> Result<PreparedConversationMedia, String> {
        let LinkImage::Attached { bytes, source_url } = &input.link_image else {
            return Ok(PreparedConversationMedia::default());
        };
        let prepared = self.media_for(input)?.prepare_image_bytes_for_prompt(bytes);
        Ok(match prepared {
            Ok(image) => {
                println!(
                    "Media trace: {}",
                    serde_json::json!({
                        "event": "ai_link_image",
                        "operation_id": operation_id,
                        "source_url": source_url,
                        "downloaded_bytes": bytes.len(),
                        "prompt_bytes": image.bytes.len(),
                    })
                );
                PreparedConversationMedia {
                    image: Some(PromptImage {
                        bytes: image.bytes,
                        mime: image.mime,
                    }),
                    ..PreparedConversationMedia::default()
                }
            }
            Err(error) => PreparedConversationMedia {
                diagnostics: vec![format!("AI link image: {error}")],
                ..PreparedConversationMedia::default()
            },
        })
    }

    fn prepare_media(
        &mut self,
        input: &AiConversationInput,
        operation_id: &str,
    ) -> Result<PreparedConversationMedia, String> {
        if self.media.is_none() {
            return Ok(PreparedConversationMedia::default());
        }
        let selected = input
            .audio_file_id
            .as_deref()
            .map(|file_id| (MediaKind::Audio, file_id, input.audio_duration_seconds))
            .or_else(|| {
                input
                    .photo_file_id
                    .as_deref()
                    .map(|file_id| (MediaKind::Image, file_id, None))
            });
        let Some((kind, file_id, duration)) = selected else {
            return self.prepare_link_image(input, operation_id);
        };
        if kind == MediaKind::Image {
            let direct_image = self
                .media_for(input)?
                .prepare_image_for_prompt(file_id)
                .unwrap_or_default();
            if let Some(image) = direct_image {
                return Ok(PreparedConversationMedia {
                    image: Some(PromptImage {
                        bytes: image.bytes,
                        mime: image.mime,
                    }),
                    ..PreparedConversationMedia::default()
                });
            }
        }
        let prepared = match self.media_for(input)?.prepare(kind, file_id, duration) {
            Ok(prepared) => prepared,
            Err(error) => {
                println!(
                    "Media trace: {}",
                    serde_json::json!({
                        "event": "ai_media_preparation_failure",
                        "operation_id": operation_id,
                        "kind": format!("{kind:?}"),
                        "file_id": file_id,
                        "duration_hint_seconds": duration,
                        "error": error.chars().take(300).collect::<String>(),
                    })
                );
                return Ok(PreparedConversationMedia {
                    diagnostics: vec![format!("AI media preparation: {error}")],
                    ..PreparedConversationMedia::default()
                });
            }
        };
        let reserve_amount = prepared.reserve_credit_units();
        let reservation_kind = match kind {
            MediaKind::Image => "image_context_media",
            MediaKind::Audio => "auto_audio_media",
        };
        let decision = if reserve_amount > 0 {
            Some(self.reserve(input, operation_id, reservation_kind, reserve_amount, 1)?)
        } else {
            None
        };
        if decision
            .as_ref()
            .is_some_and(|decision| !decision.authorized)
        {
            return Ok(PreparedConversationMedia {
                reserve_decision: decision,
                ..PreparedConversationMedia::default()
            });
        }
        let prompt = media_prompt(kind, input.locale);
        match self.media_for(input)?.execute(prepared, prompt) {
            Ok(execution) => {
                let segments = execution
                    .billing_segment
                    .clone()
                    .into_iter()
                    .collect::<Vec<_>>();
                Ok(PreparedConversationMedia {
                    execution: Some(execution),
                    image: None,
                    segments,
                    reserve_decision: decision,
                    diagnostics: Vec::new(),
                })
            }
            Err(error) => Ok(PreparedConversationMedia {
                reserve_decision: decision,
                diagnostics: {
                    println!(
                        "Media trace: {}",
                        serde_json::json!({
                            "event": "ai_media_provider_failure",
                            "operation_id": operation_id,
                            "kind": format!("{kind:?}"),
                            "file_id": file_id,
                            "error": error.chars().take(300).collect::<String>(),
                        })
                    );
                    vec![format!("AI media provider: {error}")]
                },
                ..PreparedConversationMedia::default()
            }),
        }
    }

    fn prepare_media_command_transaction(
        &mut self,
        input: AiConversationInput,
    ) -> Result<AiPreparation, String> {
        if let Some(saved) = self.saved_reply(&operation_id(&input), &input) {
            return Ok(saved);
        }
        if let Some(preparation) = self.prepare_youtube_media_command(&input)? {
            return Ok(preparation);
        }
        let operation_id = operation_id(&input);
        let selected = input
            .audio_file_id
            .as_deref()
            .map(|file_id| (MediaKind::Audio, file_id, input.audio_duration_seconds))
            .or_else(|| {
                input
                    .photo_file_id
                    .as_deref()
                    .map(|file_id| (MediaKind::Image, file_id, None))
            });
        let Some((kind, file_id, duration)) = selected else {
            let text = if input.has_reply {
                media_command_none(input.locale)
            } else {
                media_command_reply_required(input.locale)
            };
            return Ok(AiPreparation::reply(text, None));
        };

        // prepare checks the media cache before downloading, decoding, or
        // looking up provider pricing. Cached results are therefore free even
        // when the pricing catalog is unavailable.
        let prepared = match self.media_for(&input)?.prepare(kind, file_id, duration) {
            Ok(prepared) => prepared,
            Err(error) => {
                println!(
                    "Media trace: {}",
                    serde_json::json!({
                        "event": "media_command_preparation_failure",
                        "operation_id": operation_id,
                        "kind": format!("{kind:?}"),
                        "file_id": file_id,
                        "duration_hint_seconds": duration,
                        "error": error.chars().take(300).collect::<String>(),
                    })
                );
                let text = media_command_prepare_error(
                    kind,
                    input.visual_media_kind.as_deref(),
                    input.locale,
                    &error,
                );
                return Ok(AiPreparation::Reply {
                    text,
                    completion_id: None,
                    diagnostics: vec![format!("media command preparation: {error}")],
                });
            }
        };
        let prompt = match input.visual_media_kind.as_deref() {
            Some("sticker") => sticker_prompt(input.locale),
            Some("animation") => gif_prompt(input.locale),
            _ => media_prompt(kind, input.locale),
        };
        if matches!(prepared, PreparedMedia::Cached { .. }) {
            return Ok(match self.media_for(&input)?.execute(prepared, prompt) {
                Ok(execution) => AiPreparation::reply(sanitize_summary_text(&execution.text), None),
                Err(error) => {
                    println!(
                        "Media trace: {}",
                        serde_json::json!({
                            "event": "media_command_cached_failure",
                            "operation_id": operation_id,
                            "kind": format!("{kind:?}"),
                            "file_id": file_id,
                            "error": error.chars().take(300).collect::<String>(),
                        })
                    );
                    AiPreparation::Reply {
                        text: media_command_provider_error(
                            kind,
                            input.visual_media_kind.as_deref(),
                            input.locale,
                        )
                        .to_owned(),
                        completion_id: None,
                        diagnostics: vec![format!("media command cached result: {error}")],
                    }
                }
            });
        }

        // Preparation determines the exact audio/image reserve. Reserve it
        // immediately before the paid provider call.
        let admission = self.reserve(
            &input,
            &operation_id,
            "transcribe_command_media",
            prepared.reserve_credit_units(),
            1,
        )?;
        if !admission.authorized {
            return Ok(Self::denied(&input, &admission));
        }
        let (text, segments, diagnostics) = match self.media_for(&input)?.execute(prepared, prompt)
        {
            Ok(execution) => {
                let text = sanitize_summary_text(&execution.text);
                (
                    text,
                    execution.billing_segment.into_iter().collect(),
                    Vec::new(),
                )
            }
            Err(error) => {
                println!(
                    "Media trace: {}",
                    serde_json::json!({
                        "event": "media_command_provider_failure",
                        "operation_id": operation_id,
                        "kind": format!("{kind:?}"),
                        "file_id": file_id,
                        "error": error.chars().take(300).collect::<String>(),
                    })
                );
                (
                    media_command_provider_error(
                        kind,
                        input.visual_media_kind.as_deref(),
                        input.locale,
                    )
                    .to_owned(),
                    Vec::new(),
                    vec![format!("media command provider: {error}")],
                )
            }
        };
        Ok(self.prepare_media_command_reply(input, operation_id, text, segments, diagnostics))
    }

    fn prepare_media_command_reply(
        &mut self,
        input: AiConversationInput,
        operation_id: String,
        text: String,
        segments: Vec<Value>,
        diagnostics: Vec<String>,
    ) -> AiPreparation {
        self.pending.insert(
            operation_id.clone(),
            PendingConversation {
                input,
                text: text.clone(),
                segments,
                kind: PendingKind::MediaCommand,
                compaction_plan: None,
                compaction_payer: None,
                tool_notes: Vec::new(),
                tool_fallback: false,
            },
        );
        AiPreparation::Reply {
            text,
            completion_id: Some(operation_id),
            diagnostics,
        }
    }

    fn prepare_youtube_media_command(
        &mut self,
        input: &AiConversationInput,
    ) -> Result<Option<AiPreparation>, String> {
        let operation_id = operation_id(input);
        let preparation = self.prepare_youtube(input, &operation_id)?;
        if !preparation.matched {
            return Ok(None);
        }
        if let Some(decision) = preparation
            .reserve_decision
            .as_ref()
            .filter(|decision| !decision.authorized)
        {
            return Ok(Some(Self::denied(input, decision)));
        }
        let segments = preparation.segments;
        let Some(transcript) = preparation
            .transcript
            .filter(|text| !text.trim().is_empty())
        else {
            let reply = AiPreparation::Reply {
                text: youtube_context_error(input.locale).to_owned(),
                completion_id: None,
                diagnostics: preparation.diagnostics,
            };
            if preparation.reserve_decision.is_some() {
                self.settle_immediately(
                    input,
                    &operation_id,
                    "youtube_transcript_unavailable_refund",
                )?;
                return Ok(Some(self.settled_reply(input, &operation_id, reply)));
            }
            return Ok(Some(reply));
        };
        let text = sanitize_summary_text(&transcript);
        if segments.is_empty() {
            let reply = AiPreparation::Reply {
                text,
                completion_id: None,
                diagnostics: preparation.diagnostics,
            };
            if preparation.reserve_decision.is_some() {
                self.settle_immediately(
                    input,
                    &operation_id,
                    "youtube_transcript_cache_hit_refund",
                )?;
                return Ok(Some(self.settled_reply(input, &operation_id, reply)));
            }
            return Ok(Some(reply));
        }
        Ok(Some(self.prepare_media_command_reply(
            input.clone(),
            operation_id,
            text,
            segments,
            preparation.diagnostics,
        )))
    }

    fn prepare_summary_command_transaction(
        &mut self,
        input: AiConversationInput,
        on_event: &mut dyn FnMut(AiStreamEvent) -> Result<(), String>,
    ) -> Result<AiPreparation, String> {
        let operation_id = summary_operation_id(&input);
        if let Some(saved) = self.saved_reply(&operation_id, &input) {
            return Ok(saved);
        }
        let model = self.chat_model(&input).1.to_owned();
        let model = model.as_str();
        let admission = vec![PromptMessage::text(PromptRole::User, "summary")];
        let base_amount = estimate_reserve(&admission, model, self.openrouter_pricing.as_deref())?;
        let base = self.reserve(
            &input,
            &operation_id,
            "summary_command_base",
            base_amount,
            admission.len(),
        )?;
        if !base.authorized {
            return Ok(Self::denied(&input, &base));
        }
        let memory = match self
            .state
            .load_summary_memory(&input.chat_id.0.to_string(), MAX_SUMMARY_MESSAGES)
        {
            Ok(memory) => memory,
            Err(error) => {
                self.settle_immediately(&input, &operation_id, "summary_preparation_failed")?;
                return Err(error);
            }
        };
        let ConversationMemory {
            summary,
            history,
            retrieved: _,
            compaction_plan: _,
            reply_target_is_latest: _,
        } = memory;
        if history.is_empty() {
            let text = summary.filter(|summary| !summary.is_empty()).map_or_else(
                || summary_empty(input.locale).to_owned(),
                |summary| sanitize_summary_text(&summary),
            );
            let segments = vec![internal_summary_cache_segment(&text)];
            self.pending.insert(
                operation_id.clone(),
                PendingConversation {
                    input,
                    text: text.clone(),
                    segments,
                    kind: PendingKind::SummaryCommand {
                        provider_failed: false,
                    },
                    compaction_plan: None,
                    compaction_payer: None,
                    tool_notes: Vec::new(),
                    tool_fallback: false,
                },
            );
            on_event(AiStreamEvent::FinalText(text.clone()))?;
            return Ok(AiPreparation::reply(text, Some(operation_id)));
        }

        let prompt = summary_prompt(&input.message_text, input.locale);
        let mut messages = vec![PromptMessage::text(PromptRole::System, &self.persona)];
        if let Some(summary) = summary.filter(|summary| !summary.is_empty()) {
            messages.push(PromptMessage::text(PromptRole::Assistant, summary));
        }
        messages.extend(
            history
                .into_iter()
                .map(|message| PromptMessage::text(message.role, message.text)),
        );
        messages.push(PromptMessage::text(PromptRole::User, prompt));
        let full_amount = estimate_reserve(&messages, model, self.openrouter_pricing.as_deref())?;
        if full_amount > base_amount {
            let extension = self.reserve(
                &input,
                &operation_id,
                "summary_command_context_extension",
                full_amount - base_amount,
                messages.len(),
            )?;
            if !extension.authorized {
                self.settle_immediately(
                    &input,
                    &operation_id,
                    "summary_reserve_adjustment_failed",
                )?;
                let denied = Self::denied(&input, &extension);
                return Ok(self.settled_reply(&input, &operation_id, denied));
            }
        }

        let (raw_text, mut segments, diagnostics, provider_failed) = match self
            .chat_model(&input)
            .0
            .stream_round_events(&messages, &[], &mut |event| {
                let event = match event {
                    ProviderStreamEvent::ReasoningDelta(text) => AiStreamEvent::Thought(text),
                    ProviderStreamEvent::TextDelta(text) => AiStreamEvent::FinalText(text),
                };
                on_event(event).map_err(bot_adapters::openrouter_chat::OpenRouterChatError::Stream)
            }) {
            Ok(result) => (
                result.text,
                result.billing_segment.into_iter().collect::<Vec<_>>(),
                Vec::new(),
                false,
            ),
            Err(error) => {
                let partial = *error.partial;
                (
                    partial.text,
                    partial.billing_segment.into_iter().collect::<Vec<_>>(),
                    vec![format!(
                        "summary provider stream ({model}): {}",
                        error.source
                    )],
                    true,
                )
            }
        };
        for segment in &mut segments {
            if let Some(segment) = segment.as_object_mut() {
                segment.insert("kind".to_owned(), json!("summary"));
            }
        }
        let cleaned = sanitize_summary_text(&raw_text);
        let text = if provider_failed || cleaned.is_empty() {
            summary_error(input.locale).to_owned()
        } else {
            cleaned
        };
        self.pending.insert(
            operation_id.clone(),
            PendingConversation {
                input,
                text: text.clone(),
                segments,
                kind: PendingKind::SummaryCommand { provider_failed },
                compaction_plan: None,
                compaction_payer: None,
                tool_notes: Vec::new(),
                tool_fallback: false,
            },
        );
        Ok(AiPreparation::Reply {
            text,
            completion_id: Some(operation_id),
            diagnostics,
        })
    }

    fn prepare_transaction(
        &mut self,
        input: AiConversationInput,
        on_event: &mut dyn FnMut(AiStreamEvent) -> Result<(), String>,
    ) -> Result<AiPreparation, String> {
        if let Some(saved) = self.saved_reply(&operation_id(&input), &input) {
            return Ok(saved);
        }
        self.state.record_incoming(&input)?;
        let task_command = matches!(
            input.command.as_str(),
            "/tarea" | "/tareas" | "/task" | "/tasks"
        ) && !input.message_text.trim().is_empty();
        let mut provider_input = input.clone();
        if task_command {
            let required = match crate::native_ai::estimate_task_reserve_credit_units(
                &input.message_text,
                match input.locale {
                    Locale::Es => "es",
                    Locale::En => "en",
                },
                input.chat_model,
                self.openrouter_pricing.as_deref(),
            ) {
                Ok(required) => required.max(1),
                Err(_) => {
                    return Ok(AiPreparation::reply(
                        crate::task_tools::task_cost_error(input.locale),
                        None,
                    ));
                }
            };
            match self.billing.personal_balance(input.sender_id.0) {
                Ok(Some(balance)) if balance < required => {
                    return Ok(AiPreparation::reply(
                        crate::task_tools::task_credit_insufficient(
                            balance,
                            required,
                            input.locale,
                        ),
                        None,
                    ));
                }
                Ok(Some(_)) => {}
                Ok(None) => {
                    return Ok(AiPreparation::reply(
                        bot_core::billing_commands::billing_unavailable(input.locale),
                        None,
                    ));
                }
                Err(_) => {
                    return Ok(AiPreparation::reply(
                        crate::task_tools::task_credit_check(input.locale),
                        None,
                    ));
                }
            }
            provider_input.message_text = match input.locale {
                Locale::Es => format!(
                    "creá una tarea programada para esta solicitud usando la herramienta task_set: {}",
                    input.message_text
                ),
                Locale::En => format!(
                    "create a scheduled task for this request using the task_set tool: {}",
                    input.message_text
                ),
            };
        }
        let operation_id = operation_id(&input);
        let model = self.chat_model(&input).1.to_owned();
        let model = model.as_str();
        let admission = vec![PromptMessage::text(
            PromptRole::User,
            &provider_input.message_text,
        )];
        let base_amount = estimate_reserve(&admission, model, self.openrouter_pricing.as_deref())?;
        let base = self.reserve(
            &input,
            &operation_id,
            "ai_response_base",
            base_amount,
            admission.len(),
        )?;
        if !base.authorized {
            return Ok(Self::denied(&input, &base));
        }
        if !input.spontaneous {
            // Only now is a reply certain enough to show a thinking status;
            // denied or spontaneous turns may still end silently.
            on_event(AiStreamEvent::Admitted)?;
        }

        let prepared_youtube = self.prepare_youtube(&input, &operation_id)?;
        if let Some(decision) = prepared_youtube
            .reserve_decision
            .as_ref()
            .filter(|decision| !decision.authorized)
        {
            self.settle_immediately(&input, &operation_id, "youtube_transcript_reserve_failed")?;
            let denied = Self::denied(&input, decision);
            return Ok(self.settled_reply(&input, &operation_id, denied));
        }
        let mut segments = prepared_youtube.segments;
        let mut diagnostics = prepared_youtube.diagnostics;
        if prepared_youtube.failed {
            if input.spontaneous {
                record_and_settle_with_actual(
                    &mut self.billing,
                    &input,
                    &operation_id,
                    &segments,
                    false,
                    "youtube_context_failed_refund",
                    Some(0),
                )?;
                return Ok(AiPreparation::Silent { diagnostics });
            }
            let text = youtube_context_error(input.locale).to_owned();
            self.pending.insert(
                operation_id.clone(),
                PendingConversation {
                    input,
                    text: text.clone(),
                    segments,
                    kind: PendingKind::Conversation {
                        provider_failed: true,
                    },
                    compaction_plan: None,
                    compaction_payer: None,
                    tool_notes: Vec::new(),
                    tool_fallback: false,
                },
            );
            return Ok(AiPreparation::Reply {
                text,
                completion_id: Some(operation_id),
                diagnostics,
            });
        }

        let prepared_media = self.prepare_media(&input, &operation_id)?;
        let image_note = link_image_note(
            &input.link_image,
            prepared_media.image.is_some(),
            input.locale,
        );
        segments.extend(prepared_media.segments);
        diagnostics.extend(prepared_media.diagnostics);
        if let Some(decision) = prepared_media
            .reserve_decision
            .as_ref()
            .filter(|decision| !decision.authorized)
        {
            self.settle_immediately(&input, &operation_id, "ai_response_media_reserve_failed")?;
            let denied = Self::denied(&input, decision);
            return Ok(self.settled_reply(&input, &operation_id, denied));
        }

        let PreparedPrompt {
            messages,
            mut tools,
            compaction_plan,
        } = match self.prompt(
            &provider_input,
            prepared_media.execution.as_ref(),
            prepared_media.image.as_ref(),
            merged_link_context(
                merged_link_context(
                    prepared_youtube.context.as_deref(),
                    input.link_context.as_deref(),
                )
                .as_deref(),
                image_note.as_deref(),
            )
            .as_deref(),
        ) {
            Ok(value) => value,
            Err(error) => {
                record_and_settle(
                    &mut self.billing,
                    &input,
                    &operation_id,
                    &segments,
                    false,
                    "ai_request_preparation_failed",
                )?;
                return Err(error);
            }
        };
        let full_amount = estimate_reserve(&messages, model, self.openrouter_pricing.as_deref())?;
        if full_amount > base_amount {
            let extension = self.reserve(
                &input,
                &operation_id,
                "ai_response_context_extension",
                full_amount - base_amount,
                messages.len(),
            )?;
            if !extension.authorized {
                record_and_settle(
                    &mut self.billing,
                    &input,
                    &operation_id,
                    &segments,
                    false,
                    "ai_response_reserve_adjustment_failed",
                )?;
                let denied = Self::denied(&input, &extension);
                return Ok(self.settled_reply(&input, &operation_id, denied));
            }
        }

        let loop_result = run_chat_tool_loop_events(
            &operation_id,
            self.chat_model(&input).0,
            &mut tools,
            &messages,
            self.max_tool_rounds,
            |event| {
                let event = match event {
                    ChatToolLoopEvent::ReasoningDelta(text) => AiStreamEvent::Thought(text),
                    ChatToolLoopEvent::ResetToTrace => AiStreamEvent::ResetToTrace,
                    ChatToolLoopEvent::ToolCall {
                        id,
                        name,
                        arguments,
                    } => AiStreamEvent::ToolCall {
                        id,
                        name,
                        arguments,
                    },
                    ChatToolLoopEvent::ToolResult { id, name, output } => {
                        AiStreamEvent::ToolResult { id, name, output }
                    }
                    ChatToolLoopEvent::FinalText(text) => AiStreamEvent::FinalText(text),
                };
                on_event(event).map_err(bot_adapters::openrouter_chat::OpenRouterChatError::Stream)
            },
        );
        let (
            raw_text,
            chat_segments,
            chat_diagnostics,
            provider_failed,
            failure_fallbacks,
            tool_notes,
        ) = match loop_result {
            Ok(mut result) => {
                if result.stopped_at_limit {
                    let diagnostic = tool_limit_diagnostic(
                        &operation_id,
                        result.provider_rounds,
                        result.tool_calls_executed,
                    );
                    eprintln!("{diagnostic}");
                    result.diagnostics.push(diagnostic);
                }
                // The loop already ran an answer round after the
                // limit, so only an empty reply needs the fallback.
                (
                    result.text,
                    result.billing_segments,
                    result.diagnostics,
                    false,
                    result.failure_fallbacks,
                    result.tool_notes,
                )
            }
            Err(error) => {
                eprintln!("{}", provider_failure_diagnostic(&operation_id, &error));
                partial_failure(error, model)
            }
        };
        segments.extend(chat_segments);
        diagnostics.extend(chat_diagnostics);
        let identity = user_identity(&input);
        let cleaned = cleanup_response(
            &raw_text,
            std::slice::from_ref(&input.reply_context),
            (!identity.is_empty()).then_some(identity.as_str()),
        )
        .final_text;
        // The user already watched a long partial answer stream in, so a
        // provider failure keeps it (marked as cut) instead of replacing it
        // with the generic error.
        let partial_kept =
            provider_failed && cleaned.trim().chars().count() >= MIN_KEPT_PARTIAL_REPLY_CHARS;
        let fallback = cleaned.trim().is_empty() || (provider_failed && !partial_kept);
        let has_failure_fallback = !failure_fallbacks.is_empty();
        let text = if fallback && has_failure_fallback {
            failure_fallbacks.join("\n")
        } else if fallback {
            Self::preparation_error(input.locale).to_owned()
        } else if partial_kept {
            format!("{}…", cleaned.trim_end())
        } else {
            cleaned
        };
        if input.spontaneous && fallback && !has_failure_fallback {
            let actual_credit_units = segments.is_empty().then_some(0);
            record_and_settle_with_actual(
                &mut self.billing,
                &input,
                &operation_id,
                &segments,
                false,
                if actual_credit_units.is_some() {
                    "ai_response_failed_refund"
                } else {
                    "ai_response_provider_usage_before_fallback"
                },
                actual_credit_units,
            )?;
            return Ok(AiPreparation::Silent { diagnostics });
        }
        self.pending.insert(
            operation_id.clone(),
            PendingConversation {
                input,
                text: text.clone(),
                segments,
                kind: PendingKind::Conversation {
                    provider_failed: fallback,
                },
                compaction_plan,
                compaction_payer: base.source,
                tool_notes,
                tool_fallback: fallback && has_failure_fallback,
            },
        );
        Ok(AiPreparation::Reply {
            text,
            completion_id: Some(operation_id),
            diagnostics,
        })
    }
}

/// Says which link the attached picture belongs to, or that a link's picture
/// is missing, so the model never takes a guess for what it shows.
#[must_use]
pub fn link_image_note(image: &LinkImage, attached: bool, locale: Locale) -> Option<String> {
    match (image, attached, locale) {
        (LinkImage::None, ..) => None,
        (LinkImage::Attached { source_url, .. }, true, Locale::Es) => Some(format!(
            "la imagen adjunta es la de este link: {source_url}. Usala para responder."
        )),
        (LinkImage::Attached { source_url, .. }, true, Locale::En) => Some(format!(
            "the attached image is the one from this link: {source_url}. Use it to answer."
        )),
        (
            LinkImage::Attached { source_url, .. } | LinkImage::Unavailable { source_url },
            _,
            Locale::Es,
        ) => Some(format!(
            "este link tiene una imagen que no pudiste ver: {source_url}. Si la respuesta depende de ella, decilo, no adivines qué muestra y no busques otros temas en su lugar."
        )),
        (
            LinkImage::Attached { source_url, .. } | LinkImage::Unavailable { source_url },
            _,
            Locale::En,
        ) => Some(format!(
            "this link has an image you could not see: {source_url}. If the answer depends on it, say so, do not guess what it shows and do not search for other topics instead."
        )),
    }
}

/// Joins the YouTube transcript context with link preview metadata so both
/// reach the prompt's single link-context slot.
fn merged_link_context(youtube: Option<&str>, previews: Option<&str>) -> Option<String> {
    let parts = [youtube, previews]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

impl<Provider, ToolFactory, State, Billing> AiConversationSource
    for NativeConversation<Provider, ToolFactory, State, Billing>
where
    Provider: ChatRoundStream,
    ToolFactory: ConversationToolFactory,
    State: ConversationState,
    Billing: ConversationBilling,
{
    fn reply_metadata(
        &mut self,
        chat_id: &str,
        message_id: &str,
    ) -> Result<Option<AiReplyMetadata>, String> {
        self.state.reply_metadata(chat_id, message_id)
    }

    fn prepare(&mut self, input: AiConversationInput) -> Result<AiPreparation, String> {
        let operation_id = operation_id(&input);
        let result = self.prepare_transaction(input, &mut |_event| Ok(()));
        self.finish_preparation(&operation_id, result)
    }

    fn prepare_streaming(
        &mut self,
        input: AiConversationInput,
        on_token: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<AiPreparation, String> {
        let mut on_event = |event: AiStreamEvent| match event {
            AiStreamEvent::FinalText(text) => on_token(&text),
            AiStreamEvent::Admitted
            | AiStreamEvent::Thought(_)
            | AiStreamEvent::ResetToTrace
            | AiStreamEvent::ToolCall { .. }
            | AiStreamEvent::ToolResult { .. } => Ok(()),
        };
        let operation_id = operation_id(&input);
        let result = self.prepare_transaction(input, &mut on_event);
        self.finish_preparation(&operation_id, result)
    }

    fn prepare_streaming_events(
        &mut self,
        input: AiConversationInput,
        on_event: &mut dyn FnMut(AiStreamEvent) -> Result<(), String>,
    ) -> Result<AiPreparation, String> {
        let operation_id = operation_id(&input);
        let result = self.prepare_transaction(input, on_event);
        self.finish_preparation(&operation_id, result)
    }

    fn prepare_media_command(
        &mut self,
        input: AiConversationInput,
    ) -> Result<Option<AiPreparation>, String> {
        if self.media.is_none() && self.youtube.is_none() {
            Ok(None)
        } else {
            let operation_id = operation_id(&input);
            let result = self.prepare_media_command_transaction(input).map(Some);
            self.finish_preparation(&operation_id, result)
        }
    }

    fn prepare_summary_command_streaming(
        &mut self,
        input: AiConversationInput,
        on_token: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<Option<AiPreparation>, String> {
        let mut on_event = |event: AiStreamEvent| match event {
            AiStreamEvent::FinalText(text) => on_token(&text),
            AiStreamEvent::Admitted
            | AiStreamEvent::Thought(_)
            | AiStreamEvent::ResetToTrace
            | AiStreamEvent::ToolCall { .. }
            | AiStreamEvent::ToolResult { .. } => Ok(()),
        };
        let operation_id = summary_operation_id(&input);
        let result = self
            .prepare_summary_command_transaction(input, &mut on_event)
            .map(Some);
        self.finish_preparation(&operation_id, result)
    }

    fn prepare_summary_command_streaming_events(
        &mut self,
        input: AiConversationInput,
        on_event: &mut dyn FnMut(AiStreamEvent) -> Result<(), String>,
    ) -> Result<Option<AiPreparation>, String> {
        let operation_id = summary_operation_id(&input);
        let result = self
            .prepare_summary_command_transaction(input, on_event)
            .map(Some);
        self.finish_preparation(&operation_id, result)
    }

    fn record_ignored(&mut self, input: AiConversationInput) -> Result<(), String> {
        self.state.record_incoming(&input)
    }

    fn complete_delivery(&mut self, delivery: AiDelivery) -> Result<(), String> {
        if let Some(redelivery) = self.redeliveries.remove(&delivery.completion_id) {
            return self.finish_redelivery(&delivery, &redelivery);
        }
        let Some(pending) = self.pending.remove(&delivery.completion_id) else {
            return Ok(());
        };
        let reason = match (
            pending.kind,
            delivery.delivered,
            pending.segments.is_empty(),
        ) {
            (
                PendingKind::Conversation {
                    provider_failed: true,
                },
                _,
                true,
            ) => "ai_response_failed_refund",
            (
                PendingKind::Conversation {
                    provider_failed: true,
                },
                _,
                false,
            ) => "ai_response_provider_usage_before_fallback",
            (
                PendingKind::Conversation {
                    provider_failed: false,
                },
                true,
                _,
            ) => "ai_response_success",
            (PendingKind::Conversation { .. }, false, true) => {
                "ai_response_delivery_failure_refund"
            }
            (PendingKind::Conversation { .. }, false, false) => {
                "ai_response_provider_usage_before_delivery_failure"
            }
            (PendingKind::MediaCommand, true, _) => "transcribe_command_success",
            (PendingKind::MediaCommand, false, true) => {
                "transcribe_command_delivery_failure_refund"
            }
            (PendingKind::MediaCommand, false, false) => {
                "transcribe_command_provider_usage_before_delivery_failure"
            }
            (
                PendingKind::SummaryCommand {
                    provider_failed: true,
                },
                _,
                _,
            ) => "summary_stream_failed_refund",
            (PendingKind::SummaryCommand { .. }, true, _) => "summary_command_stream_success",
            (PendingKind::SummaryCommand { .. }, false, true) => "summary_stream_failed",
            (PendingKind::SummaryCommand { .. }, false, false) => {
                "summary_stream_provider_usage_before_delivery_failure"
            }
        };
        let waive_charge = match pending.kind {
            PendingKind::Conversation {
                provider_failed: true,
            } => pending.segments.is_empty(),
            PendingKind::SummaryCommand {
                provider_failed: true,
            } => true,
            PendingKind::Conversation {
                provider_failed: false,
            }
            | PendingKind::MediaCommand
            | PendingKind::SummaryCommand {
                provider_failed: false,
            } => false,
        };
        let settled = record_and_settle_with_actual(
            &mut self.billing,
            &pending.input,
            &delivery.completion_id,
            &pending.segments,
            delivery.delivered,
            reason,
            waive_charge.then_some(0),
        );
        // Error and fallback replies stay out of the history, so the model
        // never reads them back as something it said. A tool's own
        // confirmation is the exception: it is true, and without it a later
        // message would not know the tool ran.
        let record = match pending.kind {
            PendingKind::Conversation { provider_failed } => {
                !provider_failed || pending.tool_fallback
            }
            PendingKind::MediaCommand | PendingKind::SummaryCommand { .. } => false,
        };
        if !delivery.delivered {
            if !delivery.retry {
                return settled;
            }
            // The update is retried, and the retry sends this reply instead
            // of running the model and its tools again. It is saved even when
            // billing failed, because a retry that runs again could repeat
            // tools such as polls.
            let saved = self.save_undelivered(
                &delivery.completion_id,
                &UndeliveredReply {
                    text: pending.text,
                    record,
                    tool_notes: pending.tool_notes,
                },
            );
            return settled.and(saved);
        }
        settled?;
        if record {
            self.state.record_outgoing(
                &pending.input,
                delivery.sent_message_id.map(|id| id.0),
                &pending.text,
                &pending.tool_notes,
            )?;
            if let (Some(plan), Some(scheduler)) =
                (pending.compaction_plan, self.compaction_scheduler.as_mut())
            {
                let _scheduled = scheduler.schedule(
                    plan,
                    CompactionScheduleContext {
                        user_id: pending.input.sender_id.0,
                        group_chat_id: group_chat_id(&pending.input),
                        origin_chat_id: pending.input.chat_id.0,
                        message_id: pending.input.message_id.0,
                        locale: pending.input.locale,
                        chat_model: pending.input.chat_model,
                        payer_source: pending.compaction_payer,
                    },
                );
            }
        }
        Ok(())
    }
}

fn media_prompt(kind: MediaKind, locale: Locale) -> &'static str {
    match (kind, locale) {
        (MediaKind::Image, Locale::Es) => {
            "describí lo que ves en esta imagen en detalle, en minúsculas, sin emojis, sin markdown, en lenguaje coloquial argentino"
        }
        (MediaKind::Image, Locale::En) => {
            "Describe this image in detail in English, without markdown or emojis."
        }
        (MediaKind::Audio, _) => "Transcribe this audio exactly as spoken.",
    }
}

fn sticker_prompt(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => {
            "describí lo que ves en este sticker en detalle, en minúsculas, sin emojis, sin markdown, en lenguaje coloquial argentino"
        }
        Locale::En => "Describe this sticker in detail in English, without markdown or emojis.",
    }
}

fn gif_prompt(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => {
            "describí lo que ves en este GIF en detalle, en minúsculas, sin emojis, sin markdown, en lenguaje coloquial argentino"
        }
        Locale::En => "Describe this GIF in detail in English, without markdown or emojis.",
    }
}

fn media_command_reply_required(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => {
            "Respondé a un audio, video, imagen, sticker, GIF o link de YouTube y te digo qué carajo hay ahí"
        }
        Locale::En => {
            "Reply to an audio, video, image, sticker, GIF or YouTube link and I will tell you what is in it"
        }
    }
}

fn media_command_none(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => {
            "Ese mensaje no tiene audio, video, imagen, sticker, GIF ni link de YouTube para laburar"
        }
        Locale::En => {
            "That message has no audio, video, image, sticker, GIF or YouTube link to process"
        }
    }
}

fn youtube_context_error(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No pude conseguir los subtítulos de ese video de YouTube. Probá más tarde",
        Locale::En => "I could not get captions for that YouTube video. Try again later",
    }
}

fn media_command_prepare_error(
    kind: MediaKind,
    visual_kind: Option<&str>,
    locale: Locale,
    error: &str,
) -> String {
    if error == MediaPipelineError::Download.to_string() {
        return match (kind, visual_kind, locale) {
            (MediaKind::Audio, _, Locale::Es) => {
                "No pude bajar el audio. Mandalo de nuevo".to_owned()
            }
            (MediaKind::Audio, _, Locale::En) => {
                "I could not download the audio. Send it again".to_owned()
            }
            (MediaKind::Image, Some("sticker"), Locale::Es) => {
                "No pude bajar el sticker. Mandalo de nuevo".to_owned()
            }
            (MediaKind::Image, Some("sticker"), Locale::En) => {
                "I could not download the sticker. Send it again".to_owned()
            }
            (MediaKind::Image, Some("animation"), Locale::Es) => {
                "No pude bajar el GIF. Mandalo de nuevo".to_owned()
            }
            (MediaKind::Image, Some("animation"), Locale::En) => {
                "I could not download the GIF. Send it again".to_owned()
            }
            (MediaKind::Image, _, Locale::Es) => {
                "No pude bajar la imagen. Mandala de nuevo".to_owned()
            }
            (MediaKind::Image, _, Locale::En) => {
                "I could not download the image. Send it again".to_owned()
            }
        };
    }
    if kind == MediaKind::Audio && error == MediaPipelineError::InvalidAudio.to_string() {
        return match locale {
            Locale::Es => "No pude medir la duración del audio".to_owned(),
            Locale::En => "I could not measure the audio duration".to_owned(),
        };
    }
    media_command_provider_error(kind, visual_kind, locale).to_owned()
}

fn media_command_provider_error(
    kind: MediaKind,
    visual_kind: Option<&str>,
    locale: Locale,
) -> &'static str {
    match (kind, visual_kind, locale) {
        (MediaKind::Audio, _, Locale::Es) => "No pude sacar nada de ese audio. Probá más tarde",
        (MediaKind::Audio, _, Locale::En) => "I could not transcribe that audio. Try again later",
        (MediaKind::Image, Some("sticker"), Locale::Es) => {
            "No pude sacar qué carajo tiene el sticker. Probá más tarde"
        }
        (MediaKind::Image, Some("sticker"), Locale::En) => {
            "I could not describe the sticker. Try again later"
        }
        (MediaKind::Image, Some("animation"), Locale::Es) => {
            "No pude sacar qué mierda tiene el GIF. Probá más tarde"
        }
        (MediaKind::Image, Some("animation"), Locale::En) => {
            "I could not describe the GIF. Try again later"
        }
        (MediaKind::Image, _, Locale::Es) => {
            "No pude sacar qué mierda tiene la imagen. Probá más tarde"
        }
        (MediaKind::Image, _, Locale::En) => "I could not describe the image. Try again later",
    }
}

fn summary_prompt(custom: &str, locale: Locale) -> String {
    let custom = custom.trim();
    let custom = custom
        .split_once(char::is_whitespace)
        .filter(|(first, _)| first.chars().all(|character| character.is_ascii_digit()))
        .map_or_else(
            || {
                (!custom.is_empty() && !custom.chars().all(|character| character.is_ascii_digit()))
                    .then_some(custom)
            },
            |(_, remaining)| Some(remaining.trim()),
        )
        .filter(|value| !value.is_empty());
    let base = match locale {
        Locale::Es => {
            "actualizá el resumen anterior con los mensajes nuevos. entre 10 y 20 items cortos y concretos si hay material suficiente, uno por línea. incluí solo hechos relevantes: tema, decisiones, pendientes y datos clave. evitá relleno, repetición, contexto innecesario y frases largas. NUNCA uses markdown: no negritas, no headers, no tablas. usá solo guiones (-) al inicio de cada item."
        }
        Locale::En => {
            "update the previous summary with the new messages. use 10 to 20 short, concrete items when there is enough material, one per line. include only relevant facts: topic, decisions, pending work, and key data. avoid filler, repetition, unnecessary context, and long sentences. NEVER use markdown: no bold text, headings, or tables. use only hyphens (-) at the start of each item."
        }
    };
    custom.map_or_else(|| base.to_owned(), |custom| format!("{custom}. {base}"))
}

fn summary_empty(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No hay mensajes para resumir todavía",
        Locale::En => "There are no messages to summarize yet",
    }
}

fn summary_error(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No pude generar el resumen. Probá de nuevo",
        Locale::En => "I could not generate the summary. Try again",
    }
}

fn internal_summary_cache_segment(text: &str) -> Value {
    json!({
        "kind": "summary",
        "text": text,
        "model": crate::native_ai::PRIMARY_CHAT_MODEL,
        "source": "cache",
        "cached": true,
        "metadata": {"pricing_basis": "internal_cache"}
    })
}

fn append_media_context(messages: &mut [PromptMessage], media: &MediaExecution, locale: Locale) {
    let context = match (media.kind, locale) {
        (MediaKind::Image, Locale::Es) => format!("[Imagen: {}]", media.text),
        (MediaKind::Image, Locale::En) => format!("[Image: {}]", media.text),
        (MediaKind::Audio, Locale::Es) => format!("[Transcripción de audio: {}]", media.text),
        (MediaKind::Audio, Locale::En) => format!("[Audio transcription: {}]", media.text),
    };
    let Some(last) = messages.last_mut() else {
        return;
    };
    match &mut last.content {
        PromptContent::Text(text) => text.push_str(&format!("\n\n{context}")),
        PromptContent::TextParts(parts) => parts.push(context),
        PromptContent::Image { text_parts, .. } => text_parts.push(context),
        PromptContent::Empty => last.content = PromptContent::Text(context),
    }
}

fn append_image_context(messages: &mut [PromptMessage], image: &PromptImage, locale: Locale) {
    let Some(last) = messages.last_mut() else {
        return;
    };
    let content = std::mem::replace(&mut last.content, PromptContent::Empty);
    let mut text_parts = match content {
        PromptContent::Text(text) => vec![text],
        PromptContent::TextParts(parts) => parts,
        PromptContent::Image { text_parts, .. } => text_parts,
        PromptContent::Empty => Vec::new(),
    };
    text_parts.push(match locale {
        Locale::Es => "[Imagen adjunta]".to_owned(),
        Locale::En => "[Attached image]".to_owned(),
    });
    last.content = PromptContent::Image {
        text_parts,
        image: image.clone(),
    };
}

fn partial_failure(
    error: ChatToolLoopError,
    model: &str,
) -> (
    String,
    Vec<Value>,
    Vec<String>,
    bool,
    Vec<String>,
    Vec<String>,
) {
    let mut diagnostics = error.partial.diagnostics.clone();
    diagnostics.push(format!("AI provider stream ({model}): {}", error.source));
    (
        error.partial.text.clone(),
        error.partial.billing_segments.clone(),
        diagnostics,
        true,
        error.partial.failure_fallbacks.clone(),
        error.partial.tool_notes.clone(),
    )
}

fn provider_failure_diagnostic(operation_id: &str, error: &ChatToolLoopError) -> String {
    let segment = error
        .failed_round
        .billing_segment
        .as_ref()
        .filter(|segment| {
            matches!(
                segment.get("source").and_then(Value::as_str),
                Some("openrouter" | VENICE_PROVIDER)
            )
        });
    let metadata = segment
        .and_then(|segment| segment.get("metadata"))
        .and_then(Value::as_object);
    let field = |value: Option<&str>| sanitize_log_field(value.unwrap_or("unknown"));
    let mut diagnostic = format!(
        "AI provider failure: operation_id={} provider_rounds={} error_kind={} generation_id={} model={} upstream_provider={}",
        sanitize_log_field(operation_id),
        error.provider_rounds,
        provider_error_kind(&error.source),
        field(
            metadata
                .and_then(|metadata| metadata.get("provider_generation_id"))
                .and_then(Value::as_str)
        ),
        field(
            segment
                .and_then(|segment| segment.get("model"))
                .and_then(Value::as_str)
        ),
        field(
            metadata
                .and_then(|metadata| metadata.get("upstream_provider"))
                .and_then(Value::as_str)
        ),
    );
    // Stream errors carry either the provider's in-band error message or the
    // Telegram delivery failure that stopped the consumer; transport errors
    // may include request details and stay out of the log.
    if let bot_adapters::openrouter_chat::OpenRouterChatError::Stream(message) = &error.source {
        let message = message.chars().take(300).collect::<String>();
        diagnostic.push_str(&format!(" detail={message:?}"));
    }
    diagnostic
}

fn tool_limit_diagnostic(
    operation_id: &str,
    provider_rounds: usize,
    tool_calls_executed: usize,
) -> String {
    format!(
        "AI tool loop limit reached: operation_id={} provider_rounds={provider_rounds} tool_calls_executed={tool_calls_executed}",
        sanitize_log_field(operation_id),
    )
}

fn sanitize_log_field(value: &str) -> String {
    value
        .chars()
        .take(128)
        .map(|character| {
            if character.is_ascii_alphanumeric() || "-._/:".contains(character) {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn operation_id(input: &AiConversationInput) -> String {
    format!(
        "ai:{}:{}:{}",
        input.chat_id.0, input.message_id.0, input.sender_id.0
    )
}

fn summary_operation_id(input: &AiConversationInput) -> String {
    format!(
        "summary:{}:{}:{}",
        input.chat_id.0, input.message_id.0, input.sender_id.0
    )
}

fn group_chat_id(input: &AiConversationInput) -> Option<i64> {
    matches!(input.chat_type.as_str(), "group" | "supergroup").then_some(input.chat_id.0)
}

fn user_identity(input: &AiConversationInput) -> String {
    if input.sender_username.is_empty() {
        input.sender_first_name.clone()
    } else if input.sender_first_name.is_empty() {
        format!("({})", input.sender_username)
    } else {
        format!("{} ({})", input.sender_first_name, input.sender_username)
    }
}

fn estimate_reserve(
    messages: &[PromptMessage],
    model: &str,
    pricing: Option<&OpenRouterPricingCache>,
) -> Result<i64, String> {
    let estimated = messages.iter().map(estimated_message).collect::<Vec<_>>();
    let pricing = crate::native_ai::reservation_pricing_for_model(model, pricing)?;
    estimate_chat_reserve_credit_units_with_pricing(
        None,
        &estimated,
        Some(chat_output_token_limit(model)),
        SYSTEM_CONTEXT_EXTRA_TOKENS_ESTIMATE,
        model,
        &pricing,
    )
    .map_err(error_text)
}

fn estimated_message(message: &PromptMessage) -> EstimatedMessage {
    EstimatedMessage {
        role: TokenEstimateValue::Text(
            match message.role {
                PromptRole::System => "system",
                PromptRole::User => "user",
                PromptRole::Assistant => "assistant",
                PromptRole::Tool => "tool",
            }
            .to_owned(),
        ),
        content: match &message.content {
            PromptContent::Text(text) => TokenEstimateValue::Text(text.clone()),
            PromptContent::TextParts(parts) => TokenEstimateValue::Sequence(
                parts
                    .iter()
                    .cloned()
                    .map(TokenEstimateValue::Text)
                    .collect(),
            ),
            PromptContent::Image { text_parts, image } => TokenEstimateValue::Sequence(vec![
                TokenEstimateValue::Sequence(
                    text_parts
                        .iter()
                        .cloned()
                        .map(TokenEstimateValue::Text)
                        .collect(),
                ),
                TokenEstimateValue::Image(image.bytes.len()),
            ]),
            PromptContent::Empty => TokenEstimateValue::Empty,
        },
        name: TokenEstimateValue::Empty,
    }
}

fn price_segments(segments: &[Value]) -> Result<i64, String> {
    calculate_billing_for_segments(&Value::Array(segments.to_vec()))
        .map_err(error_text)?
        .get("charged_credit_units")
        .and_then(Value::as_i64)
        .ok_or("AI pricing output omitted charged_credit_units")
        .map_err(str::to_owned)
}

#[allow(clippy::too_many_arguments)]
fn record_and_settle<Billing: ConversationBilling>(
    billing: &mut Billing,
    input: &AiConversationInput,
    operation_id: &str,
    segments: &[Value],
    delivered: bool,
    reason: &str,
) -> Result<(), String> {
    record_and_settle_with_actual(
        billing,
        input,
        operation_id,
        segments,
        delivered,
        reason,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_and_settle_with_actual<Billing: ConversationBilling>(
    billing: &mut Billing,
    input: &AiConversationInput,
    operation_id: &str,
    segments: &[Value],
    delivered: bool,
    reason: &str,
    actual_credit_units: Option<i64>,
) -> Result<(), String> {
    let priced_credit_units = match price_segments(segments) {
        Ok(actual_credit_units) => actual_credit_units,
        Err(error) => {
            billing.release_operation(operation_id);
            return Err(error);
        }
    };
    let actual_credit_units = actual_credit_units.unwrap_or(priced_credit_units);
    let mut segment_error = None;
    for segment in segments {
        if let Err(error) = billing.record_segment(ProviderSegmentRequest {
            user_id: input.sender_id.0,
            chat_id: group_chat_id(input),
            operation_id: operation_id.to_owned(),
            segment_id: stable_provider_segment_id(segment),
            segment: segment.clone(),
        }) {
            segment_error.get_or_insert(error);
        }
    }
    let settlement = billing.settle(SettlementRequest {
        user_id: input.sender_id.0,
        chat_id: group_chat_id(input),
        operation_id: operation_id.to_owned(),
        actual_credit_units,
        delivered,
        reason: reason.to_owned(),
        billing_segments: segments.to_vec(),
    });
    match (segment_error, settlement) {
        (Some(segment_error), Err(settlement_error)) => Err(format!(
            "provider usage recording failed: {segment_error}; settlement failed: {settlement_error}"
        )),
        (Some(error), Ok(())) => Err(format!("provider usage recording failed: {error}")),
        (None, result) => result,
    }
}

fn formatted_date(timestamp: i64, timezone_offset_hours: i64, locale: Locale) -> String {
    format_date(
        shifted_time(timestamp, timezone_offset_hours).date_naive(),
        locale,
    )
}

fn formatted_time(timestamp: i64, timezone_offset_hours: i64) -> String {
    shifted_time(timestamp, timezone_offset_hours)
        .format("%H:%M")
        .to_string()
}

fn shifted_time(timestamp: i64, timezone_offset_hours: i64) -> DateTime<FixedOffset> {
    let utc = DateTime::<Utc>::from_timestamp(timestamp, 0).unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    let seconds = timezone_offset_hours.clamp(-23, 23).saturating_mul(3_600) as i32;
    let offset = FixedOffset::east_opt(seconds).unwrap_or(Utc.fix());
    utc.with_timezone(&offset)
}

fn format_credit_units(units: i64) -> String {
    let units = units.max(0);
    bot_core::output_format::readable_number(&format!("{}.{:02}", units / 100, units % 100))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::convert::Infallible;
    use std::rc::Rc;
    use std::sync::Arc;

    use bot_adapters::openrouter_chat::{OpenRouterChatError, OpenRouterPricingCache};
    use bot_core::provider_pricing::{
        DEEPSEEK_FLASH_MODEL, DEEPSEEK_MODEL, VENICE_UNCENSORED_MODEL,
    };
    use bot_core::provider_stream_policy::StreamToolCall;
    use bot_core::telegram_input::{ChatId, MessageId, UserId};

    use crate::chat_provider::{ChatRoundError, ChatRoundResult};
    use crate::chat_tool_loop::{ChatRoundStream, NativeToolRuntime, ToolExecutionResult};
    use crate::youtube::YoutubePreparation;

    use super::*;

    struct Scheduler(Rc<RefCell<Vec<(MemoryCompactionPlan, CompactionScheduleContext)>>>);

    impl MemoryCompactionScheduler for Scheduler {
        fn schedule(
            &mut self,
            plan: MemoryCompactionPlan,
            context: CompactionScheduleContext,
        ) -> Result<bool, String> {
            self.0.borrow_mut().push((plan, context));
            Ok(true)
        }
    }

    struct Provider {
        rounds: RefCell<VecDeque<Result<ChatRoundResult, ChatRoundError>>>,
        prompts: RefCell<Vec<Vec<PromptMessage>>>,
    }

    impl ChatRoundStream for Provider {
        fn stream_round(
            &self,
            messages: &[PromptMessage],
            _tools: &[Value],
            on_text: &mut dyn FnMut(&str) -> Result<(), OpenRouterChatError>,
        ) -> Result<ChatRoundResult, ChatRoundError> {
            self.prompts.borrow_mut().push(messages.to_vec());
            let Some(round) = self.rounds.borrow_mut().pop_front() else {
                return Err(ChatRoundError {
                    source: OpenRouterChatError::IncompleteStream,
                    partial: Box::new(round("", None)),
                });
            };
            let round = round?;
            on_text(&round.text).map_err(|source| ChatRoundError {
                source,
                partial: Box::new(round.clone()),
            })?;
            Ok(round)
        }

        /// Streams the queued round's reasoning before its text, as the
        /// OpenRouter streamer does.
        fn stream_round_events(
            &self,
            messages: &[PromptMessage],
            tools: &[Value],
            on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<(), OpenRouterChatError>,
        ) -> Result<ChatRoundResult, ChatRoundError> {
            let reasoning = self
                .rounds
                .borrow()
                .front()
                .and_then(|round| round.as_ref().ok())
                .map(|round| round.reasoning.clone())
                .unwrap_or_default();
            if !reasoning.is_empty() {
                on_event(ProviderStreamEvent::ReasoningDelta(reasoning)).map_err(|source| {
                    ChatRoundError {
                        source,
                        partial: Box::new(round("", None)),
                    }
                })?;
            }
            self.stream_round(messages, tools, &mut |text| {
                on_event(ProviderStreamEvent::TextDelta(text.to_owned()))
            })
        }
    }

    fn round(text: &str, cost: Option<&str>) -> ChatRoundResult {
        ChatRoundResult {
            text: text.to_owned(),
            reasoning: String::new(),
            reasoning_details: Vec::new(),
            tool_calls: Vec::<StreamToolCall>::new(),
            finish_reason: Some("stop".to_owned()),
            billing_segment: Some(json!({
                "kind": "chat",
                "model": "synthetic/model",
                "usage": {"cost": cost.unwrap_or("0.0001")},
                "source": "openrouter",
                "metadata": {"provider": "openrouter", "provider_generation_id": "generation-1"}
            })),
        }
    }

    /// Tool runtime exposing at most one tool; confirmed tools end the turn
    /// with their own confirmation, like `task_set`.
    struct FakeTools {
        name: Option<&'static str>,
        confirmed: bool,
    }

    impl NativeToolRuntime for FakeTools {
        fn schemas(&self) -> Vec<Value> {
            self.name
                .map(|name| vec![json!({"type": "function", "function": {"name": name}})])
                .unwrap_or_default()
        }

        fn contains(&self, name: &str) -> bool {
            self.name == Some(name)
        }

        fn execute(
            &mut self,
            _name: &str,
            _arguments: &Value,
            _tool_call_id: &str,
        ) -> ToolExecutionResult {
            if self.confirmed {
                ToolExecutionResult::confirmed_output("synthetic task confirmation")
            } else {
                ToolExecutionResult::output("synthetic lookup result")
            }
        }
    }

    /// The single tool factory type every test uses, so each generic
    /// conversation function has one instantiation.
    #[derive(Default)]
    struct Tools {
        name: Option<&'static str>,
        confirmed: bool,
        fail: bool,
    }

    impl Tools {
        /// Answers every lookup call, so a provider that keeps calling it runs
        /// into the tool round limit.
        fn lookup() -> Self {
            Self {
                name: Some("synthetic_lookup"),
                ..Self::default()
            }
        }

        fn confirming() -> Self {
            Self {
                name: Some("task_set"),
                confirmed: true,
                fail: false,
            }
        }
    }

    impl ConversationToolFactory for Tools {
        type Tools = FakeTools;

        fn create(&mut self, _input: &AiConversationInput) -> Result<Self::Tools, String> {
            if self.fail {
                return Err("synthetic tool factory failure".to_owned());
            }
            Ok(FakeTools {
                name: self.name,
                confirmed: self.confirmed,
            })
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum YoutubeOutcome {
        Transcript,
        /// The transcript was cached after the reservation was estimated.
        CacheHit,
        CaptionFailure,
        Unavailable,
        RuntimeError,
        EstimateError,
    }

    struct Youtube {
        outcome: YoutubeOutcome,
        cached: bool,
    }

    impl YoutubeContextRuntime for Youtube {
        fn reserve_credit_units(
            &mut self,
            message_text: &str,
            reply_context: Option<&str>,
        ) -> Result<Option<i64>, String> {
            let has_youtube = message_text.contains("youtu")
                || reply_context.is_some_and(|context| context.contains("youtu"));
            if self.outcome == YoutubeOutcome::EstimateError {
                return Err("synthetic YouTube estimate failure".to_owned());
            }
            Ok(has_youtube.then_some(if self.cached { 0 } else { 60 }))
        }

        fn prepare(
            &mut self,
            message_text: &str,
            reply_context: Option<&str>,
        ) -> Result<Option<YoutubePreparation>, String> {
            let has_youtube = message_text.contains("youtu")
                || reply_context.is_some_and(|context| context.contains("youtu"));
            let fail = self.outcome == YoutubeOutcome::CaptionFailure;
            match self.outcome {
                YoutubeOutcome::RuntimeError | YoutubeOutcome::EstimateError => {
                    Err("synthetic YouTube runtime failure".to_owned())
                }
                YoutubeOutcome::Unavailable => Ok(None),
                YoutubeOutcome::Transcript
                | YoutubeOutcome::CacheHit
                | YoutubeOutcome::CaptionFailure => Ok(has_youtube.then(|| YoutubePreparation {
                    context: (!fail)
                        .then(|| "YOUTUBE VIDEO TRANSCRIPT:\nsynthetic transcript".to_owned()),
                    transcript: (!fail).then(|| "synthetic transcript".to_owned()),
                    billing_segment: (self.outcome == YoutubeOutcome::Transcript && !self.cached)
                        .then(|| {
                            json!({
                                "kind": "youtube_transcript",
                                "source": "supadata",
                                "metadata": {"provider": "supadata"}
                            })
                        }),
                    diagnostics: if fail {
                        vec!["synthetic YouTube failure".to_owned()]
                    } else {
                        Vec::new()
                    },
                    failed: fail,
                })),
            }
        }
    }

    /// Configurable media runtime. Uncached preparations carry the configured
    /// estimate as their reserve, like the native pipeline does.
    #[derive(Default)]
    struct FakeMedia {
        reserve_credit_units: i64,
        prepare_error: Option<String>,
        execute_error: Option<String>,
        cached: bool,
        direct_image: bool,
        text: &'static str,
        expected_prompt: Option<&'static str>,
    }

    impl FakeMedia {
        fn transcriber() -> Self {
            Self {
                reserve_credit_units: 7,
                text: "synthetic transcript",
                ..Self::default()
            }
        }

        fn describer(reserve_credit_units: i64) -> Self {
            Self {
                reserve_credit_units,
                text: "synthetic media result",
                ..Self::default()
            }
        }

        fn cached(text: &'static str, expected_prompt: &'static str) -> Self {
            Self {
                cached: true,
                text,
                expected_prompt: Some(expected_prompt),
                ..Self::default()
            }
        }
    }

    impl MediaRuntime for FakeMedia {
        fn estimate_reserve_credit_units(
            &mut self,
            _kind: MediaKind,
            _duration_hint_seconds: Option<f64>,
        ) -> Result<i64, String> {
            Ok(self.reserve_credit_units)
        }

        fn prepare(
            &mut self,
            kind: MediaKind,
            file_id: &str,
            duration_hint_seconds: Option<f64>,
        ) -> Result<crate::media::PreparedMedia, String> {
            if let Some(error) = &self.prepare_error {
                return Err(error.clone());
            }
            if self.cached {
                return Ok(crate::media::PreparedMedia::Cached {
                    kind,
                    file_id: file_id.to_owned(),
                    text: self.text.to_owned(),
                });
            }
            let reserve_credit_units =
                self.estimate_reserve_credit_units(kind, duration_hint_seconds)?;
            Ok(match kind {
                MediaKind::Image => crate::media::PreparedMedia::Image {
                    file_id: file_id.to_owned(),
                    bytes: b"synthetic image".to_vec(),
                    mime: "image/png".to_owned(),
                    reserve_credit_units,
                },
                MediaKind::Audio => crate::media::PreparedMedia::Audio {
                    file_id: file_id.to_owned(),
                    bytes: b"synthetic audio".to_vec(),
                    duration_seconds: duration_hint_seconds.unwrap_or(1.0),
                    reserve_credit_units,
                },
            })
        }

        fn prepare_image_for_prompt(
            &mut self,
            file_id: &str,
        ) -> Result<Option<crate::media::PreparedImagePrompt>, String> {
            Ok(self
                .direct_image
                .then(|| crate::media::PreparedImagePrompt {
                    bytes: Arc::from(format!("direct image {file_id}").into_bytes()),
                    mime: "image/png".to_owned(),
                }))
        }

        fn prepare_image_bytes_for_prompt(
            &mut self,
            bytes: &[u8],
        ) -> Result<crate::media::PreparedImagePrompt, String> {
            if bytes == b"undecodable" {
                return Err("invalid image".to_owned());
            }
            Ok(crate::media::PreparedImagePrompt {
                bytes: Arc::from(bytes),
                mime: "image/webp".to_owned(),
            })
        }

        fn execute(
            &mut self,
            prepared: crate::media::PreparedMedia,
            prompt: &str,
        ) -> Result<MediaExecution, String> {
            if let Some(expected) = self.expected_prompt {
                assert!(prompt.starts_with(expected), "unexpected prompt: {prompt}");
            }
            if let Some(error) = &self.execute_error {
                return Err(error.clone());
            }
            let kind = prepared.kind();
            let cached = matches!(prepared, crate::media::PreparedMedia::Cached { .. });
            Ok(MediaExecution {
                kind,
                file_id: "synthetic-media".to_owned(),
                text: self.text.to_owned(),
                billing_segment: (!cached).then(|| match kind {
                    MediaKind::Audio => json!({
                        "kind": "transcribe",
                        "model": "microsoft/mai-transcribe-2",
                        "usage": {"seconds": 4.5, "cost": "0.000125"},
                        "audio_seconds": 4.5,
                        "source": "openrouter",
                        "metadata": {"provider": "openrouter"}
                    }),
                    MediaKind::Image => json!({
                        "kind": "vision",
                        "model": "synthetic/model",
                        "usage": {"cost": "0.0001"},
                        "source": "openrouter",
                        "metadata": {"provider": "openrouter"}
                    }),
                }),
                cached,
            })
        }
    }

    #[derive(Default)]
    struct State {
        memory: ConversationMemory,
        memory_error: Option<String>,
        /// Search text, reply target, and current message of each memory load.
        memory_lookups: Vec<(String, Option<String>, Option<String>)>,
        incoming: Vec<AiConversationInput>,
        outgoing: Vec<(AiConversationInput, Option<i64>, String)>,
        outgoing_notes: Vec<Vec<String>>,
        outgoing_error: Option<String>,
        undelivered: HashMap<String, String>,
        undelivered_error: Option<String>,
        clear_error: Option<String>,
    }

    impl ConversationState for State {
        fn reply_metadata(
            &mut self,
            _chat_id: &str,
            _message_id: &str,
        ) -> Result<Option<AiReplyMetadata>, String> {
            Ok(None)
        }

        fn load_memory(
            &mut self,
            _chat_id: &str,
            search_text: &str,
            reply_to_message_id: Option<&str>,
            current_message_id: Option<&str>,
            _max_history_messages: usize,
        ) -> Result<ConversationMemory, String> {
            self.memory_lookups.push((
                search_text.to_owned(),
                reply_to_message_id.map(str::to_owned),
                current_message_id.map(str::to_owned),
            ));
            self.memory_error
                .clone()
                .map_or_else(|| Ok(self.memory.clone()), Err)
        }

        fn record_incoming(&mut self, input: &AiConversationInput) -> Result<(), String> {
            self.incoming.push(input.clone());
            Ok(())
        }

        fn record_outgoing(
            &mut self,
            input: &AiConversationInput,
            sent_message_id: Option<i64>,
            text: &str,
            tool_notes: &[String],
        ) -> Result<(), String> {
            self.outgoing
                .push((input.clone(), sent_message_id, text.to_owned()));
            self.outgoing_notes.push(tool_notes.to_vec());
            self.outgoing_error.clone().map_or(Ok(()), Err)
        }

        fn save_undelivered_reply(
            &mut self,
            operation_id: &str,
            reply: &str,
        ) -> Result<(), String> {
            if let Some(error) = &self.undelivered_error {
                return Err(error.clone());
            }
            self.undelivered
                .insert(operation_id.to_owned(), reply.to_owned());
            Ok(())
        }

        fn load_undelivered_reply(&mut self, operation_id: &str) -> Result<Option<String>, String> {
            if let Some(error) = &self.undelivered_error {
                return Err(error.clone());
            }
            Ok(self.undelivered.get(operation_id).cloned())
        }

        fn clear_undelivered_reply(&mut self, operation_id: &str) -> Result<(), String> {
            if let Some(error) = &self.clear_error {
                return Err(error.clone());
            }
            self.undelivered.remove(operation_id);
            Ok(())
        }
    }

    #[derive(Default)]
    struct Billing {
        decisions: VecDeque<ReserveDecision>,
        reserves: Vec<ReserveRequest>,
        reserve_error: Option<String>,
        /// Reservations that succeed before `reserve_error` applies.
        reserve_error_after: usize,
        segments: Vec<ProviderSegmentRequest>,
        settlements: Vec<SettlementRequest>,
        released_operations: Vec<String>,
        personal_balance: Option<i64>,
        personal_balance_error: Option<String>,
        record_failure: bool,
        settlement_failure: bool,
        abort_failure: bool,
    }

    impl ConversationBilling for Billing {
        fn reserve(&mut self, request: ReserveRequest) -> Result<ReserveDecision, String> {
            self.reserves.push(request);
            if let Some(error) = &self.reserve_error
                && self.reserves.len() > self.reserve_error_after
            {
                return Err(error.clone());
            }
            Ok(self.decisions.pop_front().unwrap_or(ReserveDecision {
                authorized: true,
                user_balance: 1_000,
                chat_balance: 0,
                source: Some(PayerSource::User),
                denial: None,
            }))
        }

        fn record_segment(&mut self, request: ProviderSegmentRequest) -> Result<(), String> {
            self.segments.push(request);
            if self.record_failure {
                Err("synthetic segment failure".to_owned())
            } else {
                Ok(())
            }
        }

        fn settle(&mut self, request: SettlementRequest) -> Result<(), String> {
            self.settlements.push(request);
            if self.settlement_failure {
                Err("synthetic settlement failure".to_owned())
            } else {
                Ok(())
            }
        }

        fn abort_operation(&mut self, operation_id: &str) -> Result<(), String> {
            self.released_operations.push(operation_id.to_owned());
            if self.abort_failure {
                Err("synthetic abort failure".to_owned())
            } else {
                Ok(())
            }
        }

        fn release_operation(&mut self, operation_id: &str) {
            self.released_operations.push(operation_id.to_owned());
        }

        fn personal_balance(&mut self, _user_id: i64) -> Result<Option<i64>, String> {
            if let Some(error) = &self.personal_balance_error {
                Err(error.clone())
            } else {
                Ok(self.personal_balance)
            }
        }
    }

    fn input() -> AiConversationInput {
        AiConversationInput {
            chat_id: ChatId(42),
            message_id: MessageId(7),
            chat_type: "private".to_owned(),
            chat_title: String::new(),
            sender_id: UserId(88),
            sender_first_name: "Synthetic".to_owned(),
            sender_username: "tester".to_owned(),
            sender_is_bot: false,
            message_text: "what happened?".to_owned(),
            command: "what".to_owned(),
            reply_to_message_id: None,
            reply_context: None,
            has_reply: false,
            visual_media_kind: None,
            audio_media_kind: None,
            photo_file_id: None,
            audio_file_id: None,
            audio_duration_seconds: None,
            locale: Locale::En,
            timezone_offset_hours: -3,
            creditless_limit: CreditlessLimit::Group(5),
            group_pays_first: false,
            chat_model: ChatModel::Standard,
            image_models: bot_core::image_model::SelectedImageModels::default(),
            timestamp: 1_672_531_200,
            spontaneous: false,
            link_context: None,
            link_image: LinkImage::None,
        }
    }

    #[test]
    fn tools_hold_credits_under_the_reply_through_a_shared_billing() -> Result<(), String> {
        let shared = Arc::new(Mutex::new(Billing {
            personal_balance: Some(5),
            ..Billing::default()
        }));
        let mut group = input();
        group.chat_id = ChatId(-100);
        group.chat_type = "supergroup".to_owned();
        group.group_pays_first = true;
        let mut credits = ReplyCredits::new(Arc::clone(&shared), &group);
        assert!(credits.hold("image_generation", 1_000)?.authorized);
        credits.hold("image_generation", 20)?;

        let mut handle = Arc::clone(&shared);
        handle.record_segment(ProviderSegmentRequest {
            user_id: 88,
            chat_id: Some(-100),
            operation_id: "op".to_owned(),
            segment_id: "segment".to_owned(),
            segment: json!({}),
        })?;
        handle.settle(SettlementRequest {
            user_id: 88,
            chat_id: Some(-100),
            operation_id: "op".to_owned(),
            actual_credit_units: 3,
            delivered: true,
            reason: "done".to_owned(),
            billing_segments: Vec::new(),
        })?;
        handle.abort_operation("aborted")?;
        handle.release_operation("released");
        assert_eq!(handle.personal_balance(88)?, Some(5));

        let billing = shared.lock().map_err(|error| error.to_string())?;
        let first = &billing.reserves[0];
        assert_eq!(first.user_id, 88);
        assert_eq!(first.chat_id, Some(-100));
        assert_eq!(first.operation_id, "ai:-100:7:88");
        assert_eq!(first.reservation_id, "ai:-100:7:88:image_generation:1");
        assert_eq!(first.amount, 1_000);
        assert_eq!(first.creditless_user_hourly_limit, 5);
        assert!(first.group_pays_first);
        assert_eq!(first.metadata["usage_tag"], "image_generation");
        assert_eq!(first.metadata["reserved_credit_units"], 1_000);
        assert_eq!(first.metadata["origin_chat_id"], -100);
        assert_eq!(first.metadata["message_id"], 7);
        assert_eq!(first.metadata["credit_scale"], 100);
        assert_eq!(
            billing.reserves[1].reservation_id,
            "ai:-100:7:88:image_generation:2"
        );
        assert_eq!(billing.segments.len(), 1);
        assert_eq!(billing.settlements.len(), 1);
        assert_eq!(billing.released_operations, ["aborted", "released"]);
        Ok(())
    }

    #[test]
    fn insufficient_credit_messages_cover_locale_chat_and_hourly_cap_contexts() {
        let denied = ReserveDecision {
            authorized: false,
            user_balance: 125,
            chat_balance: 250,
            source: None,
            denial: None,
        };
        let mut private = input();
        assert!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::En,
                &private,
                &denied,
            )
            .contains("out of AI credits")
        );
        private.locale = Locale::Es;
        assert!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::Es,
                &private,
                &denied,
            )
            .contains("Te quedaste seco")
        );
        private.chat_type = "supergroup".to_owned();
        // Same balance labels as /balance.
        assert_eq!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::En,
                &private,
                &denied,
            ),
            "This group is out of AI credits\n\nYour personal balance: 1.25\nGroup balance: 2.50\n\nUse /topup in private and /transfer <amount> to fund the group. Use /balance to see the balances"
        );
        assert_eq!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::Es,
                &private,
                &denied,
            ),
            "Se quedaron secos de créditos de IA en este grupo, boludo\n\nTu saldo personal: 1.25\nSaldo del grupo: 2.50\n\nMetele /topup por privado y, si querés, pasale saldo al grupo con /transfer <monto>. Para ver bien la miseria, mandá /balance"
        );
        let capped = ReserveDecision {
            denial: Some(ReserveDenial::CreditlessHourlyCap { limit: 5 }),
            ..denied
        };
        assert!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::Es,
                &private,
                &capped,
            )
            .contains("5 mensajes")
        );
        assert_eq!(
            NativeConversation::<Provider, Tools, State, Billing>::preparation_error(Locale::En),
            "I could not answer. Try again"
        );
    }

    fn conversation(
        rounds: Vec<Result<ChatRoundResult, ChatRoundError>>,
        billing: Billing,
    ) -> NativeConversation<Provider, Tools, State, Billing> {
        NativeConversation::new(
            Provider {
                rounds: RefCell::new(rounds.into()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            State {
                memory: ConversationMemory {
                    summary: Some("prior summary".to_owned()),
                    history: vec![HistoryMessage {
                        role: PromptRole::Assistant,
                        text: "prior answer".to_owned(),
                        tool_notes: Vec::new(),
                    }],
                    retrieved: Vec::new(),
                    compaction_plan: None,
                    reply_target_is_latest: false,
                },
                ..State::default()
            },
            billing,
            "synthetic persona",
            DEEPSEEK_MODEL,
            5,
        )
    }

    /// Unwraps values a test has already established, without a separate
    /// failure branch.
    trait Must<T> {
        fn must(self) -> T;
    }

    impl<T, E> Must<T> for Result<T, E> {
        fn must(self) -> T {
            let Ok(value) = self else { unreachable!() };
            value
        }
    }

    impl<T> Must<T> for Option<T> {
        fn must(self) -> T {
            let Some(value) = self else { unreachable!() };
            value
        }
    }

    fn ignore_token(_token: &str) -> Result<(), String> {
        Ok(())
    }

    /// Splits a reply into text, completion id, and diagnostics; silent turns
    /// have none.
    fn reply_parts(preparation: AiPreparation) -> Option<(String, Option<String>, Vec<String>)> {
        match preparation {
            AiPreparation::Reply {
                text,
                completion_id,
                diagnostics,
            } => Some((text, completion_id, diagnostics)),
            AiPreparation::Silent { .. } => None,
        }
    }

    fn reply(preparation: Result<AiPreparation, String>) -> (String, Option<String>, Vec<String>) {
        reply_parts(preparation.must()).must()
    }

    fn command_reply(
        preparation: Result<Option<AiPreparation>, String>,
    ) -> (String, Option<String>, Vec<String>) {
        reply_parts(preparation.must().must()).must()
    }

    /// Requires a reply that still waits for its delivery outcome.
    fn pending(
        (text, completion_id, diagnostics): (String, Option<String>, Vec<String>),
    ) -> (String, String, Vec<String>) {
        (text, completion_id.must(), diagnostics)
    }

    fn prepare_with_events(
        service: &mut NativeConversation<Provider, Tools, State, Billing>,
        request: AiConversationInput,
    ) -> (Result<AiPreparation, String>, Vec<AiStreamEvent>) {
        let mut events = Vec::new();
        let preparation = service.prepare_streaming_events(request, &mut |event| {
            events.push(event);
            Ok(())
        });
        (preparation, events)
    }

    fn prompt_text(messages: &[PromptMessage]) -> String {
        messages
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                PromptContent::TextParts(_)
                | PromptContent::Image { .. }
                | PromptContent::Empty => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn denied() -> ReserveDecision {
        ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        }
    }

    fn authorized() -> ReserveDecision {
        ReserveDecision {
            authorized: true,
            user_balance: 1_000,
            chat_balance: 0,
            source: Some(PayerSource::User),
            denial: None,
        }
    }

    fn deliver(completion_id: String, delivered: bool) -> AiDelivery {
        AiDelivery {
            completion_id,
            delivered,
            sent_message_id: delivered.then_some(MessageId(99)),
            retry: !delivered,
        }
    }

    #[test]
    fn successful_turn_reserves_context_then_settles_only_after_delivery() {
        let mut service = conversation(
            vec![Ok(round("Gordo: **answer**", None))],
            Billing::default(),
        );
        let preparation = service.prepare(input());
        let (text, completion_id, _) = pending(reply(preparation));
        assert_eq!(text, "answer");
        assert!(!service.billing.reserves.is_empty());
        assert!(service.billing.settlements.is_empty());
        assert_eq!(service.state.incoming.len(), 1);
        assert!(service.state.outgoing.is_empty());
        assert_eq!(service.provider.prompts.borrow().len(), 1);

        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id: completion_id.clone(),
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.segments.len(), 1);
        assert_eq!(service.billing.settlements.len(), 1);
        assert!(service.billing.settlements[0].delivered);
        assert_eq!(service.billing.settlements[0].actual_credit_units, 2);
        assert_eq!(service.state.outgoing[0].1, Some(99));
        assert_eq!(service.state.outgoing[0].2, "answer");

        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.settlements.len(), 1);
    }

    #[test]
    fn completed_tool_confirmation_replaces_failed_and_empty_followups_for_every_route() {
        let failed_round = || {
            Err(ChatRoundError {
                source: OpenRouterChatError::IncompleteStream,
                partial: Box::new(ChatRoundResult {
                    text: String::new(),
                    reasoning: String::new(),
                    reasoning_details: Vec::new(),
                    tool_calls: Vec::new(),
                    finish_reason: None,
                    billing_segment: Some(json!({
                        "kind": "chat",
                        "model": "synthetic/model",
                        "usage": {},
                        "source": "openrouter",
                        "metadata": {
                            "provider_generation_id": "synthetic-generation",
                            "upstream_provider": "Synthetic"
                        }
                    })),
                }),
            })
        };
        let first_round = ChatRoundResult {
            text: String::new(),
            reasoning: String::new(),
            reasoning_details: Vec::new(),
            tool_calls: vec![StreamToolCall {
                index: 0,
                id: "synthetic-call".to_owned(),
                call_type: "function".to_owned(),
                name: "task_set".to_owned(),
                arguments: r#"{"text":"synthetic task","delay_seconds":3600}"#.to_owned(),
            }],
            finish_reason: Some("tool_calls".to_owned()),
            billing_segment: Some(json!({
                "kind": "chat",
                "model": "synthetic/model",
                "usage": {"cost": "0.0001"},
                "source": "openrouter"
            })),
        };
        for (spontaneous, empty_success) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut rounds = vec![Ok(first_round.clone())];
            if empty_success {
                // The empty reply and the answer round that follows it.
                rounds.extend([Ok(round("", None)), Ok(round("", None))]);
            } else {
                rounds.extend([failed_round(), failed_round(), failed_round()]);
            }
            let mut service = NativeConversation::new(
                Provider {
                    rounds: RefCell::new(rounds.into()),
                    prompts: RefCell::new(Vec::new()),
                },
                Tools::confirming(),
                State::default(),
                Billing::default(),
                "synthetic persona",
                DEEPSEEK_MODEL,
                5,
            );
            let mut request = input();
            request.spontaneous = spontaneous;

            let preparation = service.prepare(request.clone());

            assert!(matches!(
                preparation,
                Ok(AiPreparation::Reply {
                    ref text,
                    completion_id: Some(_),
                    ref diagnostics,
                }) if text == "synthetic task confirmation"
                    && diagnostics.iter().filter(|value| value.contains("AI provider retry")).count()
                        == if empty_success { 0 } else { 2 }
            ));
            assert_eq!(
                service.provider.prompts.borrow().len(),
                if empty_success { 3 } else { 4 }
            );

            // The confirmation is true, so the history keeps it and the call
            // behind it even though the model never answered. That holds
            // for a confirmation resent after a failed delivery too.
            let (_, completion_id, _) = pending(reply(preparation));
            assert_eq!(
                service.complete_delivery(deliver(completion_id, false)),
                Ok(())
            );
            let (_, completion_id, _) = pending(reply(service.prepare(request)));
            assert_eq!(
                service.complete_delivery(AiDelivery {
                    completion_id,
                    delivered: true,
                    sent_message_id: Some(MessageId(77)),
                    retry: false,
                }),
                Ok(())
            );
            assert_eq!(service.state.outgoing[0].2, "synthetic task confirmation");
            assert_eq!(
                service.state.outgoing_notes,
                [vec![
                    r#"task_set {"delay_seconds":3600,"text":"synthetic task"} → synthetic task confirmation"#
                        .to_owned()
                ]]
            );
        }
    }

    #[test]
    fn denied_youtube_reservation_stops_before_provider_io() {
        let mut service = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([ReserveDecision {
                    authorized: false,
                    user_balance: 0,
                    chat_balance: 0,
                    source: None,
                    denial: None,
                }]),
                ..Billing::default()
            },
        )
        .with_youtube(Box::new(Youtube {
            outcome: YoutubeOutcome::Transcript,
            cached: false,
        }));
        let mut request = input();
        request.message_text = "https://youtu.be/synthetic-video".to_owned();
        let preparation = service
            .prepare_youtube(&request, "synthetic-operation")
            .must();

        assert!(preparation.matched);
        assert!(
            preparation
                .reserve_decision
                .is_some_and(|decision| !decision.authorized)
        );
        assert!(service.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn youtube_reply_context_reserves_and_charges_caption_context() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_youtube(Box::new(Youtube {
            outcome: YoutubeOutcome::Transcript,
            cached: false,
        }));
        let mut request = input();
        request.reply_context = Some("https://youtube.com/live/synthetic-video".to_owned());
        request.has_reply = true;
        let preparation = service.prepare(request);
        let (_, completion_id, _) = pending(reply(preparation));
        let prompt = service.provider.prompts.borrow()[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prompt.contains("YOUTUBE VIDEO TRANSCRIPT:\nsynthetic transcript"));
        assert_eq!(service.billing.reserves.len(), 3);
        assert_eq!(
            service.billing.reserves[0].metadata["usage_tag"],
            "ai_response_base"
        );
        assert_eq!(
            service.billing.reserves[1].metadata["usage_tag"],
            "youtube_transcript"
        );
        assert_eq!(service.billing.reserves[1].amount, 60);
        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id,
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_ok()
        );
        assert_eq!(service.billing.segments.len(), 2);
        assert_eq!(
            service.billing.segments[0].segment["kind"],
            "youtube_transcript"
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 62);
    }

    #[test]
    fn youtube_caption_failure_is_specific_silent_when_spontaneous_and_free() {
        for spontaneous in [false, true] {
            let mut service =
                conversation(Vec::new(), Billing::default()).with_youtube(Box::new(Youtube {
                    outcome: YoutubeOutcome::CaptionFailure,
                    cached: false,
                }));
            let mut request = input();
            request.reply_context = Some("https://youtu.be/synthetic-video".to_owned());
            request.spontaneous = spontaneous;
            let preparation = service.prepare(request);
            if spontaneous {
                assert!(matches!(preparation, Ok(AiPreparation::Silent { .. })));
                assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
                assert!(service.billing.segments.is_empty());
            } else {
                let (text, completion_id, diagnostics) = pending(reply(preparation));
                assert!(text.contains("YouTube video"));
                assert!(diagnostics[0].contains("synthetic YouTube failure"));
                assert!(
                    service
                        .complete_delivery(AiDelivery {
                            completion_id,
                            delivered: true,
                            sent_message_id: Some(MessageId(99)),
                            retry: false,
                        })
                        .is_ok()
                );
                assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
                assert!(service.billing.segments.is_empty());
                assert_eq!(
                    service.billing.settlements[0].reason,
                    "ai_response_failed_refund"
                );
            }
            assert!(service.provider.prompts.borrow().is_empty());
        }
    }

    #[test]
    fn provider_failure_logs_only_sanitized_identifiers() {
        let error = ChatToolLoopError {
            source: OpenRouterChatError::Transport("secret transport detail".to_owned()),
            provider_rounds: 3,
            failed_round: Box::new(ChatRoundResult {
                text: String::new(),
                reasoning: String::new(),
                reasoning_details: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: None,
                billing_segment: Some(json!({
                    "kind": "chat",
                    "model": "synthetic/model\nunsafe",
                    "source": "openrouter",
                    "metadata": {
                        "provider_generation_id": "generation\nunsafe",
                        "upstream_provider": "Synthetic Provider"
                    }
                })),
            }),
            partial: Box::new(crate::chat_tool_loop::ChatToolLoopResult {
                text: String::new(),
                messages: Vec::new(),
                billing_segments: vec![json!({
                    "kind": "chat",
                    "model": "previous/model",
                    "source": "openrouter",
                    "metadata": {
                        "provider_generation_id": "previous-generation",
                        "upstream_provider": "Previous Provider"
                    }
                })],
                provider_rounds: 3,
                tool_calls_executed: 0,
                diagnostics: Vec::new(),
                failure_fallbacks: Vec::new(),
                tool_notes: Vec::new(),
                stopped_at_limit: false,
            }),
        };

        let diagnostic = provider_failure_diagnostic("ai:1:2:3", &error);

        assert!(diagnostic.contains("operation_id=ai:1:2:3"));
        assert!(diagnostic.contains("error_kind=transport"));
        assert!(diagnostic.contains("generation_id=generation_unsafe"));
        assert!(diagnostic.contains("model=synthetic/model_unsafe"));
        assert!(diagnostic.contains("upstream_provider=Synthetic_Provider"));
        assert!(!diagnostic.contains("previous-generation"));
        assert!(!diagnostic.contains("secret transport detail"));
        assert!(!diagnostic.contains('\n'));
        assert!(!diagnostic.contains("detail="));

        let mut stream_error = ChatToolLoopError {
            source: OpenRouterChatError::Stream(
                "Telegram rejected the streamed response:\nBad Request".to_owned(),
            ),
            ..error
        };
        let diagnostic = provider_failure_diagnostic("ai:1:2:3", &stream_error);
        assert!(diagnostic.contains("error_kind=stream_consumer_or_provider"));
        assert!(
            diagnostic
                .contains(r#"detail="Telegram rejected the streamed response:\nBad Request""#)
        );
        assert!(!diagnostic.contains('\n'));

        for (source, generation) in [("venice", "chatcmpl-1"), ("firecrawl", "unknown")] {
            stream_error.failed_round.billing_segment = Some(json!({
                "source": source,
                "metadata": {"provider_generation_id": "chatcmpl-1"}
            }));
            let diagnostic = provider_failure_diagnostic("ai:1:2:3", &stream_error);
            let expected = format!("generation_id={generation} ");
            assert!(diagnostic.contains(&expected), "{diagnostic}");
        }

        let limit = tool_limit_diagnostic("ai:1:2:\n3", 5, 4);
        assert_eq!(
            limit,
            "AI tool loop limit reached: operation_id=ai:1:2:_3 provider_rounds=5 tool_calls_executed=4"
        );
    }

    #[test]
    fn delivery_finalization_releases_pending_state_after_attempting_failed_segments() {
        let mut service = conversation(
            vec![Ok(round("answer", None))],
            Billing {
                record_failure: true,
                ..Billing::default()
            },
        );
        let (_, completion_id, _) = pending(reply(service.prepare(input())));

        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id: completion_id.clone(),
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_err()
        );
        assert_eq!(service.billing.settlements.len(), 1);
        assert!(!service.pending.contains_key(&completion_id));

        service.billing.record_failure = false;
        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id: completion_id.clone(),
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_ok()
        );
        assert_eq!(service.billing.settlements.len(), 1);
        assert!(!service.pending.contains_key(&completion_id));
    }

    #[test]
    fn malformed_delivery_pricing_releases_the_active_operation() {
        let mut service = conversation(vec![Ok(round("answer", None))], Billing::default());
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        service.pending.get_mut(&completion_id).must().segments = vec![json!("invalid segment")];

        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id: completion_id.clone(),
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_err()
        );
        assert!(!service.pending.contains_key(&completion_id));
        assert_eq!(service.billing.released_operations, [completion_id]);
        assert!(service.billing.settlements.is_empty());
    }

    #[test]
    fn schedules_background_compaction_only_after_successful_delivery() -> Result<(), String> {
        let scheduled = Rc::new(RefCell::new(Vec::new()));
        let mut service = conversation(vec![Ok(round("answer", None))], Billing::default())
            .with_compaction_scheduler(Box::new(Scheduler(Rc::clone(&scheduled))));
        service.state.memory.compaction_plan = Some(MemoryCompactionPlan {
            chat_id: "42".to_owned(),
            messages: vec![json!({"id":"1","role":"user","text":"old"})],
            prior_summary: Some("prior summary".to_owned()),
            expected_marker: Some("0".to_owned()),
            target_marker: "1".to_owned(),
        });
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        assert!(scheduled.borrow().is_empty());
        service.complete_delivery(AiDelivery {
            completion_id,
            delivered: true,
            sent_message_id: Some(MessageId(99)),
            retry: false,
        })?;
        let scheduled = scheduled.borrow();
        assert_eq!(scheduled.len(), 1);
        assert_eq!(scheduled[0].0.target_marker, "1");
        assert_eq!(scheduled[0].1.user_id, 88);
        assert_eq!(scheduled[0].1.origin_chat_id, 42);
        assert_eq!(scheduled[0].1.group_chat_id, None);
        assert_eq!(scheduled[0].1.message_id, 7);
        assert_eq!(scheduled[0].1.payer_source, Some(PayerSource::User));
        assert_eq!(scheduled[0].1.chat_model, ChatModel::Standard);
        Ok(())
    }

    #[test]
    fn direct_task_command_checks_future_credits_and_prompts_the_task_tool() -> Result<(), String> {
        let mut task_input = input();
        task_input.command = "/task".to_owned();
        task_input.message_text = "remind me tomorrow at nine".to_owned();
        let mut service = conversation(
            vec![Ok(round("task scheduled", None))],
            Billing {
                personal_balance: Some(10_000),
                ..Billing::default()
            },
        );
        let prepared = service.prepare(task_input.clone())?;
        assert!(matches!(prepared, AiPreparation::Reply { .. }));
        let prompts = service.provider.prompts.borrow();
        let prompt_text = prompts[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(prompt_text.iter().any(|text| {
            text.contains(
                "create a scheduled task for this request using the task_set tool: remind me tomorrow at nine",
            )
        }));
        drop(prompts);
        assert_eq!(
            service.state.incoming[0].message_text,
            task_input.message_text
        );

        let mut denied = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                personal_balance: Some(0),
                ..Billing::default()
            },
        );
        let denied_reply = denied.prepare(task_input)?;
        assert!(matches!(
            denied_reply,
            AiPreparation::Reply { ref text, completion_id: None, .. }
                if text.starts_with("Not enough personal credits")
        ));
        assert!(denied.provider.prompts.borrow().is_empty());
        assert!(denied.billing.reserves.is_empty());
        Ok(())
    }

    #[test]
    fn successful_turn_forwards_provider_text_before_returning_cleaned_output() {
        let mut service = conversation(
            vec![Ok(round("Gordo: **answer**", None))],
            Billing::default(),
        );
        let mut streamed = String::new();
        let preparation = service.prepare_streaming(input(), &mut |token| {
            streamed.push_str(token);
            Ok(())
        });

        assert_eq!(streamed, "Gordo: **answer**");
        assert!(matches!(
            preparation,
            Ok(AiPreparation::Reply { text, .. }) if text == "answer"
        ));
        assert!(service.billing.settlements.is_empty());
    }

    #[test]
    fn audio_is_reserved_transcribed_added_to_context_and_settled_with_chat_usage() {
        let mut service = conversation(vec![Ok(round("answer", None))], Billing::default())
            .with_media(Box::new(FakeMedia::transcriber()));
        let mut request = input();
        request.audio_file_id = Some("audio-1".to_owned());
        request.audio_duration_seconds = Some(4.5);
        let preparation = service.prepare(request);
        let (_, completion_id, _) = pending(reply(preparation));
        assert!(
            service
                .billing
                .reserves
                .iter()
                .any(|reserve| reserve.metadata["usage_tag"] == "auto_audio_media")
        );
        let prompts = service.provider.prompts.borrow();
        let prompt_text = prompts[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                PromptContent::TextParts(_)
                | PromptContent::Image { .. }
                | PromptContent::Empty => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prompt_text.contains("[Audio transcription: synthetic transcript]"));
        drop(prompts);

        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.segments.len(), 2);
        assert_eq!(service.billing.segments[0].segment["kind"], "transcribe");
        assert_eq!(service.billing.segments[1].segment["kind"], "chat");
    }

    #[test]
    fn explicit_media_command_transcribes_and_settles_only_after_delivery() {
        let mut service = conversation(Vec::new(), Billing::default())
            .with_media(Box::new(FakeMedia::transcriber()));
        let mut request = input();
        request.command = "/transcribe".to_owned();
        request.has_reply = true;
        request.audio_media_kind = Some("voice".to_owned());
        request.audio_file_id = Some("audio-1".to_owned());
        request.audio_duration_seconds = Some(4.5);
        let preparation = service.prepare_media_command(request);
        let (text, completion_id, _) = pending(command_reply(preparation));
        assert_eq!(text, "synthetic transcript");
        assert_eq!(
            service.billing.reserves[0].metadata["usage_tag"],
            "transcribe_command_media"
        );
        assert!(service.billing.settlements.is_empty());

        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.segments.len(), 1);
        assert_eq!(
            service.billing.settlements[0].reason,
            "transcribe_command_success"
        );
        assert!(service.state.incoming.is_empty());
        assert!(service.state.outgoing.is_empty());
    }

    #[test]
    fn explicit_media_command_accepts_media_attached_to_the_command_message() {
        let mut service = conversation(Vec::new(), Billing::default())
            .with_media(Box::new(FakeMedia::transcriber()));
        let mut request = input();
        request.command = "/transcribe".to_owned();
        request.has_reply = false;
        request.audio_media_kind = Some("voice".to_owned());
        request.audio_file_id = Some("attached-audio".to_owned());
        request.audio_duration_seconds = Some(4.5);

        assert!(matches!(
            service.prepare_media_command(request),
            Ok(Some(AiPreparation::Reply { ref text, .. }))
                if text == "synthetic transcript"
        ));
    }

    #[test]
    fn transcript_alias_charges_direct_and_replied_youtube_links_without_ai_calls() {
        for (message_text, reply_context) in [
            ("https://youtu.be/synthetic-video", None),
            (
                "",
                Some("Synthetic: https://www.youtube.com/watch?v=synthetic-video".to_owned()),
            ),
        ] {
            let mut service = conversation(Vec::new(), Billing::default())
                .with_media(Box::new(FakeMedia::transcriber()))
                .with_youtube(Box::new(Youtube {
                    outcome: YoutubeOutcome::Transcript,
                    cached: false,
                }));
            let mut request = input();
            request.command = "/transcript".to_owned();
            request.message_text = message_text.to_owned();
            request.reply_context = reply_context;

            let (text, completion_id, _) =
                pending(command_reply(service.prepare_media_command(request)));
            assert_eq!(text, "synthetic transcript");
            assert_eq!(service.billing.reserves.len(), 1);
            assert_eq!(service.billing.reserves[0].amount, 60);
            assert_eq!(
                service.billing.reserves[0].metadata["usage_tag"],
                "youtube_transcript"
            );
            assert!(
                service
                    .complete_delivery(AiDelivery {
                        completion_id,
                        delivered: true,
                        sent_message_id: Some(MessageId(99)),
                        retry: false,
                    })
                    .is_ok()
            );
            assert_eq!(service.billing.segments.len(), 1);
            assert_eq!(service.billing.settlements[0].actual_credit_units, 60);
            assert!(service.provider.prompts.borrow().is_empty());
        }
    }

    #[test]
    fn youtube_command_cache_hits_are_free_and_failures_refund() {
        let mut request = input();
        request.command = "/transcript".to_owned();
        request.message_text = "https://youtu.be/synthetic-video".to_owned();

        let mut cached =
            conversation(Vec::new(), Billing::default()).with_youtube(Box::new(Youtube {
                outcome: YoutubeOutcome::Transcript,
                cached: true,
            }));
        assert!(matches!(
            cached.prepare_media_command(request.clone()),
            Ok(Some(AiPreparation::Reply {
                completion_id: None,
                ..
            }))
        ));
        assert!(cached.billing.reserves.is_empty());
        assert!(cached.billing.settlements.is_empty());

        let mut failed =
            conversation(Vec::new(), Billing::default()).with_youtube(Box::new(Youtube {
                outcome: YoutubeOutcome::CaptionFailure,
                cached: false,
            }));
        assert!(matches!(
            failed.prepare_media_command(request),
            Ok(Some(AiPreparation::Reply {
                completion_id: Some(_),
                ..
            }))
        ));
        assert_eq!(failed.billing.reserves[0].amount, 60);
        assert_eq!(failed.billing.settlements[0].actual_credit_units, 0);
        assert_eq!(
            failed.billing.settlements[0].reason,
            "youtube_transcript_unavailable_refund"
        );
    }

    #[test]
    fn transcript_alias_describes_telegram_gifs() {
        let mut service = conversation(Vec::new(), Billing::default()).with_media(Box::new(
            FakeMedia::cached("synthetic GIF description", "Describe this GIF"),
        ));
        let mut request = input();
        request.command = "/transcript".to_owned();
        request.visual_media_kind = Some("animation".to_owned());
        request.photo_file_id = Some("synthetic-gif".to_owned());

        assert!(matches!(
            service.prepare_media_command(request),
            Ok(Some(AiPreparation::Reply { ref text, .. }))
                if text == "synthetic GIF description"
        ));
    }

    #[test]
    fn explicit_media_command_without_media_returns_reply_help_without_reserving() {
        let mut service = conversation(Vec::new(), Billing::default())
            .with_media(Box::new(FakeMedia::transcriber()));
        let preparation = service.prepare_media_command(input());
        let (text, completion_id, _) = command_reply(preparation);
        assert_eq!(completion_id, None);
        assert_eq!(text, media_command_reply_required(Locale::En));
        assert!(service.billing.reserves.is_empty());
        assert!(service.billing.settlements.is_empty());
    }

    #[test]
    fn explicit_sticker_command_uses_sticker_copy_and_sanitizes_cached_text() {
        let mut service =
            conversation(Vec::new(), Billing::default()).with_media(Box::new(FakeMedia::cached(
                "**synthetic** [sticker](https://example.test)",
                "Describe this sticker",
            )));
        let mut request = input();
        request.command = "/describe".to_owned();
        request.has_reply = true;
        request.visual_media_kind = Some("sticker".to_owned());
        request.photo_file_id = Some("sticker-1".to_owned());
        let preparation = service.prepare_media_command(request.clone());
        assert!(matches!(
            preparation,
            Ok(Some(AiPreparation::Reply { ref text, .. }))
                if text == "synthetic sticker"
        ));

        let mut failed =
            conversation(Vec::new(), Billing::default()).with_media(Box::new(FakeMedia {
                execute_error: Some("synthetic cached media failure".to_owned()),
                ..FakeMedia::cached("ignored", "Describe this sticker")
            }));
        let preparation = failed.prepare_media_command(request).must().must();
        assert!(matches!(
            preparation,
            AiPreparation::Reply {
                completion_id: None,
                ref diagnostics,
                ..
            } if diagnostics.iter().any(|value| value.contains("synthetic cached media failure"))
        ));
        assert!(failed.billing.reserves.is_empty());
        assert!(failed.billing.settlements.is_empty());
    }

    #[test]
    fn explicit_media_download_failure_is_localized_without_reserving() {
        let mut service =
            conversation(Vec::new(), Billing::default()).with_media(Box::new(FakeMedia {
                prepare_error: Some(MediaPipelineError::Download.to_string()),
                ..FakeMedia::transcriber()
            }));
        let mut request = input();
        request.command = "/transcribe".to_owned();
        request.has_reply = true;
        request.audio_file_id = Some("voice-1".to_owned());
        request.audio_duration_seconds = Some(2.0);
        let preparation = service.prepare_media_command(request);
        let (text, completion_id, diagnostics) = command_reply(preparation);
        assert_eq!(completion_id, None);
        assert_eq!(text, "I could not download the audio. Send it again");
        assert_eq!(diagnostics.len(), 1);
        assert!(service.billing.reserves.is_empty());
        assert!(service.billing.settlements.is_empty());
    }

    #[test]
    fn automatic_image_failures_remain_diagnostic_and_credit_safe() {
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());

        let mut preparation_failure = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: Some("synthetic preparation failure".to_owned()),
            execute_error: None,
            ..FakeMedia::describer(5)
        }));
        let result = preparation_failure.prepare(request.clone()).must();
        assert!(
            matches!(result, AiPreparation::Reply { diagnostics, .. } if diagnostics.iter().any(|value| value.contains("synthetic preparation failure")))
        );

        let denied = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        };
        let mut reserve_failure = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([
                    ReserveDecision {
                        authorized: true,
                        user_balance: 1_000,
                        chat_balance: 0,
                        source: Some(PayerSource::User),
                        denial: None,
                    },
                    denied,
                ]),
                ..Billing::default()
            },
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: None,
            ..FakeMedia::describer(5)
        }));
        let result = reserve_failure.prepare(request.clone()).must();
        assert!(matches!(
            result,
            AiPreparation::Reply {
                completion_id: Some(_),
                ..
            }
        ));
        assert_eq!(
            reserve_failure.billing.settlements[0].reason,
            "ai_response_media_reserve_failed"
        );
        assert!(reserve_failure.provider.prompts.borrow().is_empty());

        let mut provider_failure = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: Some("synthetic media provider failure".to_owned()),
            ..FakeMedia::describer(5)
        }));
        let result = provider_failure.prepare(request).must();
        assert!(
            matches!(result, AiPreparation::Reply { diagnostics, .. } if diagnostics.iter().any(|value| value.contains("synthetic media provider failure")))
        );
    }

    #[test]
    fn explicit_media_denials_and_provider_failures_settle_the_admission() {
        let denied = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        };
        let mut admission_denied = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([denied.clone()]),
                ..Billing::default()
            },
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: None,
            ..FakeMedia::describer(5)
        }));
        let mut denied_input = input();
        denied_input.audio_file_id = Some("synthetic-audio".to_owned());
        denied_input.audio_duration_seconds = Some(1.0);
        assert!(matches!(
            admission_denied.prepare_media_command(denied_input),
            Ok(Some(AiPreparation::Reply {
                completion_id: None,
                ..
            }))
        ));

        let mut reserve_failure = conversation(
            Vec::new(),
            Billing {
                reserve_error: Some("synthetic reserve failure".to_owned()),
                ..Billing::default()
            },
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: None,
            ..FakeMedia::describer(5)
        }));
        let mut reserve_input = input();
        reserve_input.audio_file_id = Some("synthetic-audio".to_owned());
        reserve_input.audio_duration_seconds = Some(1.0);
        assert!(
            reserve_failure
                .prepare_media_command(reserve_input)
                .is_err_and(|error| error == "synthetic reserve failure")
        );
        assert_eq!(
            reserve_failure.billing.released_operations,
            vec!["ai:42:7:88"]
        );

        let mut provider_failure =
            conversation(Vec::new(), Billing::default()).with_media(Box::new(FakeMedia {
                prepare_error: None,
                execute_error: Some("synthetic provider failure".to_owned()),
                ..FakeMedia::describer(1)
            }));
        let mut audio = input();
        audio.audio_file_id = Some("synthetic-audio".to_owned());
        audio.audio_duration_seconds = Some(1.0);
        let result = provider_failure.prepare_media_command(audio).must().must();
        let (_, completion_id, diagnostics) = pending(reply(Ok(result)));
        assert!(diagnostics[0].contains("synthetic provider failure"));
        assert!(
            provider_failure
                .complete_delivery(AiDelivery {
                    completion_id,
                    delivered: false,
                    sent_message_id: None,
                    retry: false,
                })
                .is_ok()
        );
        assert_eq!(
            provider_failure.billing.settlements[0].reason,
            "transcribe_command_delivery_failure_refund"
        );
    }

    fn link_image_prompt(
        link_image: LinkImage,
        photo_file_id: Option<&str>,
    ) -> (Vec<String>, Option<PromptImage>, Vec<String>) {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            direct_image: true,
            ..FakeMedia::default()
        }));
        let mut request = input();
        request.link_image = link_image;
        request.photo_file_id = photo_file_id.map(str::to_owned);
        let result = service.prepare(request).must();
        let (_, _, diagnostics) = pending(reply(Ok(result)));
        let prompts = service.provider.prompts.borrow();
        match &prompts[0].last().must().content {
            PromptContent::Image { text_parts, image } => {
                (text_parts.clone(), Some(image.clone()), diagnostics)
            }
            other => (vec![format!("{other:?}")], None, diagnostics),
        }
    }

    fn attached(bytes: &[u8]) -> LinkImage {
        LinkImage::Attached {
            bytes: Arc::from(bytes),
            source_url: "https://x.com/a/status/1".to_owned(),
        }
    }

    #[test]
    fn a_link_image_reaches_the_prompt_and_says_which_link_it_is_from() {
        let (text, image, diagnostics) = link_image_prompt(attached(b"tweet photo"), None);
        let image = image.must();
        assert_eq!(image.bytes.as_ref(), b"tweet photo");
        assert_eq!(image.mime, "image/webp");
        assert!(text.iter().any(|part| {
            part.contains("the attached image is the one from this link: https://x.com/a/status/1")
        }));
        assert_eq!(diagnostics, Vec::<String>::new());
    }

    #[test]
    fn a_link_image_that_wont_decode_costs_the_picture_not_the_answer() {
        let (text, image, diagnostics) = link_image_prompt(attached(b"undecodable"), None);
        assert_eq!(image, None);
        assert!(text.iter().any(|part| {
            part.contains("this link has an image you could not see: https://x.com/a/status/1")
        }));
        assert_eq!(diagnostics, vec!["AI link image: invalid image".to_owned()]);
    }

    #[test]
    fn a_link_image_with_no_media_runtime_to_prepare_it_is_announced_as_missing() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        );
        let mut request = input();
        request.link_image = attached(b"tweet photo");
        assert!(service.prepare(request).is_ok());
        let prompts = service.provider.prompts.borrow();
        let last = format!("{:?}", prompts[0].last().must().content);
        assert!(last.contains("this link has an image you could not see"));
        assert!(!last.contains("Attached image"));
    }

    #[test]
    fn a_link_image_the_model_cant_get_is_announced_without_an_attachment() {
        let unavailable = LinkImage::Unavailable {
            source_url: "https://x.com/a/status/1".to_owned(),
        };
        let (text, image, _) = link_image_prompt(unavailable.clone(), None);
        assert_eq!(image, None);
        assert!(text.iter().any(|part| part.contains("could not see")));
        assert!(!text.iter().any(|part| part.contains("Attached image")));

        // The sender's own photo keeps the slot, and the note still holds.
        let (text, image, _) = link_image_prompt(unavailable, Some("synthetic-image"));
        assert_eq!(image.must().bytes.as_ref(), b"direct image synthetic-image");
        assert!(text.iter().any(|part| part.contains("could not see")));
    }

    #[test]
    fn turns_without_a_link_image_get_no_note() {
        let (text, image, _) = link_image_prompt(LinkImage::None, None);
        assert_eq!(image, None);
        assert!(!text.iter().any(|part| part.contains("this link")));
    }

    #[test]
    fn link_image_notes_are_localized() {
        let source_url = "https://x.com/a/status/1".to_owned();
        let image = LinkImage::Unavailable {
            source_url: source_url.clone(),
        };
        assert!(
            link_image_note(&image, false, Locale::Es)
                .must()
                .starts_with("este link tiene una imagen que no pudiste ver")
        );
        assert!(
            link_image_note(&attached(b"x"), true, Locale::Es)
                .must()
                .starts_with("la imagen adjunta es la de este link")
        );
        assert_eq!(link_image_note(&LinkImage::None, true, Locale::Es), None);
    }

    #[test]
    fn successful_configurable_image_is_added_to_the_prompt_and_billing() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: None,
            ..FakeMedia::describer(5)
        }));
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());
        let result = service.prepare(request).must();
        let (_, completion_id, _) = pending(reply(Ok(result)));
        let prompts = service.provider.prompts.borrow();
        let prompt = prompts[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prompt.contains("[Image: synthetic media result]"));
        drop(prompts);
        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id,
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_ok()
        );
        assert_eq!(service.billing.segments.len(), 2);
    }

    #[test]
    fn normal_images_are_sent_to_the_chat_model_as_one_multimodal_request() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            direct_image: true,
            ..FakeMedia::default()
        }));
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());

        let result = service.prepare(request).must();
        let (_, completion_id, _) = pending(reply(Ok(result)));

        let prompts = service.provider.prompts.borrow();
        assert!(matches!(
            prompts[0].last().map(|message| &message.content),
            Some(PromptContent::Image { text_parts, image })
                if text_parts.iter().any(|part| part.contains("MESSAGE:"))
                    && text_parts.iter().any(|part| part.contains("Attached image"))
                    && image.mime == "image/png"
                    && image.bytes.as_ref() == b"direct image synthetic-image"
        ));
        drop(prompts);

        assert!(
            service
                .complete_delivery(AiDelivery {
                    completion_id,
                    delivered: true,
                    sent_message_id: Some(MessageId(99)),
                    retry: false,
                })
                .is_ok()
        );
        assert_eq!(service.billing.segments.len(), 1);
        assert_eq!(service.billing.segments[0].segment["kind"], "chat");
    }

    #[test]
    fn delivery_reasons_cover_conversation_media_and_summary_outcomes() {
        let segment = round("synthetic", None).billing_segment.must();
        let cases = [
            (
                PendingKind::Conversation {
                    provider_failed: true,
                },
                true,
                vec![segment.clone()],
                "ai_response_provider_usage_before_fallback",
            ),
            (
                PendingKind::Conversation {
                    provider_failed: false,
                },
                false,
                Vec::new(),
                "ai_response_delivery_failure_refund",
            ),
            (
                PendingKind::Conversation {
                    provider_failed: false,
                },
                false,
                vec![segment.clone()],
                "ai_response_provider_usage_before_delivery_failure",
            ),
            (
                PendingKind::MediaCommand,
                false,
                vec![segment.clone()],
                "transcribe_command_provider_usage_before_delivery_failure",
            ),
            (
                PendingKind::SummaryCommand {
                    provider_failed: true,
                },
                true,
                vec![segment.clone()],
                "summary_stream_failed_refund",
            ),
            (
                PendingKind::SummaryCommand {
                    provider_failed: false,
                },
                false,
                Vec::new(),
                "summary_stream_failed",
            ),
            (
                PendingKind::SummaryCommand {
                    provider_failed: false,
                },
                false,
                vec![segment],
                "summary_stream_provider_usage_before_delivery_failure",
            ),
        ];
        for (index, (kind, delivered, segments, expected_reason)) in cases.into_iter().enumerate() {
            let mut service = conversation(Vec::new(), Billing::default());
            let completion_id = format!("synthetic-completion-{index}");
            service.pending.insert(
                completion_id.clone(),
                PendingConversation {
                    input: input(),
                    text: "synthetic output".to_owned(),
                    segments,
                    kind,
                    compaction_plan: None,
                    compaction_payer: None,
                    tool_notes: Vec::new(),
                    tool_fallback: false,
                },
            );
            assert!(
                service
                    .complete_delivery(AiDelivery {
                        completion_id: completion_id.clone(),
                        delivered,
                        sent_message_id: Some(MessageId(99)),
                        retry: !delivered,
                    })
                    .is_ok()
            );
            assert_eq!(service.billing.settlements[0].reason, expected_reason);
            // An undelivered reply is kept for the retry. Only a chat reply
            // joins the history once it is resent.
            let saved = service.state.undelivered.get(&completion_id);
            assert_eq!(saved.is_some(), !delivered);
            if let Some(saved) = saved {
                let saved: UndeliveredReply = serde_json::from_str(saved).must();
                assert_eq!(saved.text, "synthetic output");
                assert_eq!(
                    saved.record,
                    matches!(kind, PendingKind::Conversation { .. })
                );
            }
            if matches!(
                kind,
                PendingKind::SummaryCommand {
                    provider_failed: true
                }
            ) {
                assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
                assert_eq!(service.billing.segments.len(), 1);
            } else if matches!(
                kind,
                PendingKind::Conversation {
                    provider_failed: true
                }
            ) {
                assert!(service.billing.settlements[0].actual_credit_units > 0);
                assert_eq!(service.billing.segments.len(), 1);
            }
        }
    }

    #[test]
    fn ordinary_context_extension_denial_and_spontaneous_fallback_settle_immediately() {
        let authorized = ReserveDecision {
            authorized: true,
            user_balance: 1_000,
            chat_balance: 0,
            source: Some(PayerSource::User),
            denial: None,
        };
        let denied = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        };
        let mut extension_denied = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([authorized, denied]),
                ..Billing::default()
            },
        );
        extension_denied.state.memory.history = vec![HistoryMessage {
            role: PromptRole::User,
            text: "synthetic context ".repeat(1_000),
            tool_notes: Vec::new(),
        }];
        assert!(matches!(
            extension_denied.prepare(input()),
            Ok(AiPreparation::Reply {
                completion_id: Some(_),
                ..
            })
        ));
        assert_eq!(
            extension_denied.billing.settlements[0].reason,
            "ai_response_reserve_adjustment_failed"
        );

        let mut spontaneous_input = input();
        spontaneous_input.spontaneous = true;
        let mut fallback = conversation(
            vec![Err(ChatRoundError {
                source: OpenRouterChatError::IncompleteStream,
                partial: Box::new(round("", None)),
            })],
            Billing::default(),
        );
        assert!(matches!(
            fallback.prepare(spontaneous_input),
            Ok(AiPreparation::Silent { .. })
        ));
        assert_eq!(
            fallback.billing.settlements[0].reason,
            "ai_response_provider_usage_before_fallback"
        );
        assert_eq!(fallback.billing.settlements[0].actual_credit_units, 2);

        let mut missing_round = conversation(Vec::new(), Billing::default());
        assert!(matches!(
            missing_round.prepare(input()),
            Ok(AiPreparation::Reply { ref diagnostics, .. })
                if diagnostics.iter().any(|value| value.contains("AI provider stream"))
        ));

        let mut media_without_attachment = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia {
            prepare_error: None,
            execute_error: None,
            ..FakeMedia::describer(0)
        }));
        assert!(matches!(
            media_without_attachment.prepare(input()),
            Ok(AiPreparation::Reply { .. })
        ));
    }

    #[test]
    fn task_billing_unavailability_and_state_forwarding_are_explicit() {
        let mut task = input();
        task.command = "/tarea".to_owned();
        task.message_text = "recordá el resultado sintético".to_owned();
        task.locale = Locale::Es;

        let mut unavailable = conversation(Vec::new(), Billing::default());
        assert!(matches!(
            unavailable.prepare(task.clone()),
            Ok(AiPreparation::Reply { ref text, completion_id: None, .. })
                if text.contains("créditos de IA no están disponibles")
        ));

        let mut failed = conversation(
            Vec::new(),
            Billing {
                personal_balance_error: Some("synthetic billing failure".to_owned()),
                ..Billing::default()
            },
        );
        assert_eq!(
            failed.prepare(task.clone()),
            Ok(AiPreparation::reply(
                crate::task_tools::task_credit_check(Locale::Es),
                None,
            ))
        );

        let mut successful = conversation(
            vec![Ok(round("respuesta sintética", None))],
            Billing {
                personal_balance: Some(i64::MAX),
                ..Billing::default()
            },
        );
        assert!(matches!(
            successful.prepare(task.clone()),
            Ok(AiPreparation::Reply { .. })
        ));
        let prompts = successful.provider.prompts.borrow();
        let prompt = prompts[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prompt.contains("creá una tarea programada"));
        drop(prompts);

        assert_eq!(successful.reply_metadata("42", "7"), Ok(None));
        assert!(successful.record_ignored(task).is_ok());
        assert_eq!(successful.state.incoming.len(), 2);

        let mut no_media = conversation(Vec::new(), Billing::default());
        assert_eq!(no_media.prepare_media_command(input()), Ok(None));
        let mut configured = conversation(Vec::new(), Billing::default())
            .with_media(Box::new(FakeMedia {
                prepare_error: None,
                execute_error: None,
                ..FakeMedia::describer(0)
            }))
            .with_openrouter_pricing(Arc::new(
                OpenRouterPricingCache::new("synthetic-key", "not-a-url").must(),
            ));
        let mut replied_without_media = input();
        replied_without_media.has_reply = true;
        assert!(matches!(
            configured.prepare_media_command(replied_without_media),
            Ok(Some(AiPreparation::Reply { ref text, .. }))
                if text == media_command_none(Locale::En)
        ));
        assert!(configured.billing.reserves.is_empty());
        assert!(configured.billing.settlements.is_empty());
    }

    #[test]
    fn abort_and_settlement_failures_keep_both_diagnostics() {
        let mut preparation = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools {
                fail: true,
                ..Tools::default()
            },
            State::default(),
            Billing {
                abort_failure: true,
                ..Billing::default()
            },
            "synthetic persona",
            DEEPSEEK_MODEL,
            5,
        );
        let error = preparation.prepare(input()).err().unwrap_or_default();
        assert!(error.contains("synthetic tool factory failure"));
        assert!(error.contains("synthetic abort failure"));

        let mut delivery = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing {
                record_failure: true,
                settlement_failure: true,
                ..Billing::default()
            },
        );
        let (_, completion_id, _) = pending(reply(Ok(delivery.prepare(input()).must())));
        let error = delivery
            .complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            })
            .err()
            .unwrap_or_default();
        assert!(error.contains("provider usage recording failed"));
        assert!(error.contains("settlement failed"));
    }

    #[test]
    fn a_retry_resends_an_undelivered_reply_without_running_the_model_again() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        );
        let (text, completion_id, _) = pending(reply(service.prepare(input())));
        let reserves = service.billing.reserves.len();
        assert!(
            service
                .complete_delivery(deliver(completion_id.clone(), false))
                .is_ok()
        );
        // The provider has no rounds left, so running the model again fails.
        let (resent, resent_id, diagnostics) = pending(reply(service.prepare(input())));
        assert_eq!(
            (resent.as_str(), resent_id.as_str()),
            (text.as_str(), "ai:42:7:88")
        );
        assert_eq!(completion_id, resent_id);
        assert_eq!(
            diagnostics,
            ["AI reply resent from an earlier attempt operation=ai:42:7:88"]
        );
        assert_eq!(service.provider.prompts.borrow().len(), 1);
        assert_eq!(service.billing.reserves.len(), reserves);
        // A resend that fails again is kept for the next retry.
        assert!(service.complete_delivery(deliver(resent_id, false)).is_ok());
        let (_, again_id, _) = pending(reply(service.prepare(input())));
        assert!(service.state.outgoing.is_empty());
        assert!(service.complete_delivery(deliver(again_id, true)).is_ok());
        // Once delivered, it joins the history once and billing is untouched.
        assert_eq!(service.state.outgoing.len(), 1);
        assert_eq!(service.state.outgoing[0].1, Some(99));
        assert_eq!(service.state.outgoing[0].2, text);
        assert_eq!(service.state.incoming.len(), 1);
        assert!(service.state.undelivered.is_empty());
        assert_eq!(service.billing.settlements.len(), 1);
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_provider_usage_before_delivery_failure"
        );
    }

    #[test]
    fn a_refusal_after_an_early_refund_is_saved_and_resent() {
        let mut service = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                ..Billing::default()
            },
        );
        service.state.memory.history = vec![HistoryMessage {
            role: PromptRole::User,
            text: "synthetic context ".repeat(1_000),
            tool_notes: Vec::new(),
        }];
        let (text, completion_id, _) = pending(reply(service.prepare(input())));
        assert!(text.contains("out of AI credits"));
        assert_eq!(completion_id, "ai:42:7:88");
        assert_eq!(service.billing.settlements.len(), 1);
        // The extension refusal settled the operation, so a retry would end
        // silently without the saved reply.
        assert!(
            service
                .complete_delivery(deliver(completion_id, false))
                .is_ok()
        );
        let saved: UndeliveredReply =
            serde_json::from_str(&service.state.undelivered["ai:42:7:88"]).must();
        assert_eq!(saved.text, text);
        assert!(!saved.record);
        let reserves = service.billing.reserves.len();
        let (resent, resent_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(resent, text);
        assert_eq!(service.billing.reserves.len(), reserves);
        assert!(service.provider.prompts.borrow().is_empty());
        assert!(service.complete_delivery(deliver(resent_id, true)).is_ok());
        assert!(service.state.undelivered.is_empty());
        assert!(service.state.outgoing.is_empty());
        assert_eq!(service.billing.settlements.len(), 1);
    }

    #[test]
    fn commands_resend_undelivered_replies_and_keep_them_out_of_the_history() {
        let saved = serde_json::to_string(&UndeliveredReply {
            text: "saved transcript".to_owned(),
            record: false,
            tool_notes: Vec::new(),
        })
        .must();
        let mut service =
            conversation(Vec::new(), Billing::default()).with_media(Box::new(FakeMedia::default()));
        service
            .state
            .undelivered
            .insert("ai:42:7:88".to_owned(), saved.clone());
        service
            .state
            .undelivered
            .insert("summary:42:7:88".to_owned(), saved);
        let (text, completion_id, _) =
            pending(command_reply(service.prepare_media_command(input())));
        assert_eq!(text, "saved transcript");
        assert!(
            service
                .complete_delivery(deliver(completion_id, true))
                .is_ok()
        );
        let mut summary = input();
        summary.command = "/summary".to_owned();
        let (text, completion_id, _) = pending(command_reply(
            service.prepare_summary_command_streaming(summary, &mut |_| Ok(())),
        ));
        assert_eq!(text, "saved transcript");
        assert!(
            service
                .complete_delivery(deliver(completion_id, true))
                .is_ok()
        );
        assert!(service.state.outgoing.is_empty());
        assert!(service.billing.reserves.is_empty());
    }

    #[test]
    fn a_broken_reply_store_falls_back_to_answering_again() {
        // A reply that cannot be saved reports the store failure.
        let mut service = conversation(
            vec![
                Ok(round("synthetic answer", None)),
                Ok(round("second answer", None)),
            ],
            Billing::default(),
        );
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        service.state.undelivered_error = Some("synthetic store failure".to_owned());
        assert_eq!(
            service.complete_delivery(deliver(completion_id, false)),
            Err("synthetic store failure".to_owned())
        );
        // A store that cannot be read, or a saved value that does not
        // parse, runs the normal path.
        let (text, _, _) = pending(reply(service.prepare(input())));
        assert_eq!(text, "second answer");
        service.state.undelivered_error = None;
        service
            .state
            .undelivered
            .insert("ai:42:7:88".to_owned(), "not json".to_owned());
        let _fallback = service.prepare(input());
        assert!(service.state.undelivered.is_empty());
        assert_eq!(service.provider.prompts.borrow().len(), 3);
    }

    #[test]
    fn a_send_that_is_not_retried_keeps_no_reply() {
        // Telegram took the send but gave no message id. Nothing retries the
        // update, so a saved reply would only wait to be sent twice.
        let unconfirmed = |completion_id| AiDelivery {
            completion_id,
            delivered: false,
            sent_message_id: None,
            retry: false,
        };
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        );
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(
            service.complete_delivery(unconfirmed(completion_id)),
            Ok(())
        );
        assert!(service.state.undelivered.is_empty());
        assert_eq!(service.billing.settlements.len(), 1);

        let saved = serde_json::to_string(&UndeliveredReply {
            text: "saved answer".to_owned(),
            record: true,
            tool_notes: Vec::new(),
        })
        .must();
        service
            .state
            .undelivered
            .insert("ai:42:7:88".to_owned(), saved.clone());
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(
            service.complete_delivery(unconfirmed(completion_id)),
            Ok(())
        );
        assert!(service.state.undelivered.is_empty());
        assert!(service.state.outgoing.is_empty());

        // A delivered resend that cannot clear its saved copy reports it and
        // stays out of the history, so a replay cannot add it twice.
        service
            .state
            .undelivered
            .insert("ai:42:7:88".to_owned(), saved);
        service.state.clear_error = Some("synthetic clear failure".to_owned());
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Err("synthetic clear failure".to_owned())
        );
        assert!(service.state.outgoing.is_empty());
    }

    #[test]
    fn a_reply_is_saved_even_when_its_billing_fails() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing {
                settlement_failure: true,
                ..Billing::default()
            },
        );
        let (text, completion_id, _) = pending(reply(service.prepare(input())));
        assert!(
            service
                .complete_delivery(deliver(completion_id, false))
                .is_err()
        );
        // The retry resends the reply instead of running the model and its
        // tools again.
        let (resent, _, _) = pending(reply(service.prepare(input())));
        assert_eq!(resent, text);
        assert_eq!(service.provider.prompts.borrow().len(), 1);
    }

    #[test]
    fn an_already_settled_retry_ends_silently_instead_of_reporting_no_credits() {
        let settled = ReserveDecision {
            authorized: false,
            user_balance: 787_414,
            chat_balance: 8_211,
            source: None,
            denial: Some(ReserveDenial::AlreadySettled),
        };
        let mut service = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([settled]),
                ..Billing::default()
            },
        );
        let mut group = input();
        group.chat_type = "supergroup".to_owned();
        assert_eq!(
            service.prepare(group).must(),
            AiPreparation::Silent {
                diagnostics: vec![
                    "AI message 7 was already settled; the retry sends nothing".to_owned()
                ],
            }
        );
        assert!(service.provider.prompts.borrow().is_empty());
        assert_eq!(ReserveDenial::AlreadySettled.hourly_limit(), None);
        assert_eq!(
            ReserveDenial::CreditlessHourlyCap { limit: 3 }.hourly_limit(),
            Some(3)
        );
    }

    #[test]
    fn summary_command_streams_custom_prompt_and_settles_summary_usage() {
        let mut service = conversation(
            vec![Ok(round("**synthetic summary**", None))],
            Billing::default(),
        );
        let mut request = input();
        request.command = "/summary".to_owned();
        request.message_text = "25 focus on decisions".to_owned();
        let mut streamed = String::new();
        let preparation = service.prepare_summary_command_streaming(request, &mut |token| {
            streamed.push_str(token);
            Ok(())
        });
        let (text, completion_id, _) = pending(command_reply(preparation));
        assert_eq!(streamed, "**synthetic summary**");
        assert_eq!(text, "synthetic summary");
        let prompts = service.provider.prompts.borrow();
        assert!(matches!(
            prompts[0].last().map(|message| &message.content),
            Some(PromptContent::Text(prompt))
                if prompt.starts_with("focus on decisions. update the previous summary")
        ));
        drop(prompts);

        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.segments[0].segment["kind"], "summary");
        assert_eq!(
            service.billing.settlements[0].reason,
            "summary_command_stream_success"
        );
        assert!(service.state.outgoing.is_empty());
    }

    #[test]
    fn summary_preparation_preserves_a_null_usage_segment() {
        let mut provider_round = round("synthetic summary", None);
        provider_round.billing_segment = Some(Value::Null);
        let mut service = conversation(vec![Ok(provider_round)], Billing::default());
        let mut request = input();
        request.command = "/summary".to_owned();
        request.message_text = "25 focus on decisions".to_owned();
        let (text, completion_id, _) = pending(command_reply(
            service.prepare_summary_command_streaming(request, &mut |_| Ok(())),
        ));
        assert_eq!(text, "synthetic summary");
        assert_eq!(
            service
                .pending
                .get(&completion_id)
                .map(|pending| pending.segments.as_slice()),
            Some([Value::Null].as_slice())
        );
    }

    #[test]
    fn summary_command_returns_cached_or_empty_text_without_provider_io() {
        let mut cached = conversation(Vec::new(), Billing::default());
        cached.state.memory.history.clear();
        cached.state.memory.summary = Some("**cached summary**".to_owned());
        let mut cached_tokens = String::new();
        let cached_result = cached.prepare_summary_command_streaming(input(), &mut |token| {
            cached_tokens.push_str(token);
            Ok(())
        });
        let (text, completion_id, _) = pending(command_reply(cached_result));
        assert_eq!(text, "cached summary");
        assert_eq!(cached_tokens, "cached summary");
        assert!(cached.provider.prompts.borrow().is_empty());
        assert_eq!(
            cached.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(cached.billing.settlements[0].actual_credit_units, 0);

        let mut empty = conversation(Vec::new(), Billing::default());
        empty.state.memory.history.clear();
        empty.state.memory.summary = None;
        let empty_result = empty.prepare_summary_command_streaming(input(), &mut ignore_token);
        assert!(matches!(
            empty_result,
            Ok(Some(AiPreparation::Reply { ref text, .. }))
                if text == "There are no messages to summarize yet"
        ));
        assert!(empty.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn summary_provider_failure_refunds_empty_usage_after_delivery() {
        let mut service = conversation(
            vec![Err(ChatRoundError {
                source: OpenRouterChatError::IncompleteStream,
                partial: Box::new(ChatRoundResult {
                    text: String::new(),
                    reasoning: String::new(),
                    reasoning_details: Vec::new(),
                    tool_calls: Vec::new(),
                    finish_reason: None,
                    billing_segment: None,
                }),
            })],
            Billing::default(),
        );
        let preparation = service.prepare_summary_command_streaming(input(), &mut ignore_token);
        let (text, completion_id, _) = pending(command_reply(preparation));
        assert_eq!(text, "I could not generate the summary. Try again");
        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: true,
                sent_message_id: Some(MessageId(99)),
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
        assert_eq!(
            service.billing.settlements[0].reason,
            "summary_stream_failed_refund"
        );
    }

    #[test]
    fn denied_and_spontaneous_turns_never_call_the_provider() {
        let denied = ReserveDecision {
            authorized: false,
            user_balance: 25,
            chat_balance: 50,
            source: None,
            denial: None,
        };
        let mut explicit = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([denied.clone()]),
                ..Billing::default()
            },
        );
        let (text, completion_id, _) = reply(explicit.prepare(input()));
        assert!(text.contains("Balance: 0.25"));
        assert_eq!(completion_id, None);
        assert!(explicit.provider.prompts.borrow().is_empty());

        let mut spontaneous_input = input();
        spontaneous_input.spontaneous = true;
        let mut spontaneous = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([denied]),
                ..Billing::default()
            },
        );
        assert_eq!(
            spontaneous.prepare(spontaneous_input).map(reply_parts),
            Ok(None)
        );
        assert!(spontaneous.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn admitted_event_follows_the_credit_check_and_previews_reach_the_prompt() {
        let mut service = conversation(vec![Ok(round("answer", None))], Billing::default());
        let mut request = input();
        request.link_context =
            Some("LINKS DEL MENSAJE:\n1. https://example.com/nota\ntitulo: nota".to_owned());
        let (preparation, events) = prepare_with_events(&mut service, request);
        assert!(matches!(preparation, Ok(AiPreparation::Reply { .. })));
        assert_eq!(events.first(), Some(&AiStreamEvent::Admitted));
        let prompt = service.provider.prompts.borrow()[0]
            .iter()
            .filter_map(|message| match &message.content {
                PromptContent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prompt.contains("titulo: nota"));

        let denied = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        };
        for spontaneous in [false, true] {
            let mut request = input();
            request.spontaneous = spontaneous;
            let mut service = conversation(
                vec![Ok(round("must not run", None))],
                Billing {
                    decisions: VecDeque::from([denied.clone()]),
                    ..Billing::default()
                },
            );
            let (preparation, events) = prepare_with_events(&mut service, request);
            assert!(matches!(
                preparation.map(reply_parts),
                Ok(parts) if parts.is_some() != spontaneous
            ));
            assert!(events.is_empty());
        }

        let mut spontaneous_input = input();
        spontaneous_input.spontaneous = true;
        let mut spontaneous = conversation(vec![Ok(round("answer", None))], Billing::default());
        let (_, events) = prepare_with_events(&mut spontaneous, spontaneous_input);
        assert!(!events.contains(&AiStreamEvent::Admitted));
        assert_eq!(events, [AiStreamEvent::FinalText("answer".to_owned())]);
    }

    #[test]
    fn merged_link_context_joins_non_empty_parts() {
        assert_eq!(merged_link_context(None, Some("  ")), None);
        assert_eq!(
            merged_link_context(Some("transcript"), None).as_deref(),
            Some("transcript")
        );
        assert_eq!(
            merged_link_context(Some("transcript"), Some("previews")).as_deref(),
            Some("transcript\n\npreviews")
        );
    }

    #[test]
    fn creditless_hourly_cap_denial_uses_the_specific_localized_reply() {
        let denial = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 5_000,
            source: Some(PayerSource::Chat),
            denial: Some(ReserveDenial::CreditlessHourlyCap { limit: 3 }),
        };
        let mut service = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([denial]),
                ..Billing::default()
            },
        );
        let mut request = input();
        request.chat_type = "supergroup".to_owned();
        assert_eq!(
            service.prepare(request),
            Ok(AiPreparation::reply(
                "You reached the limit of 3 group-funded AI messages per hour. Use /topup to keep going",
                None,
            ))
        );
        assert!(service.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn creditless_hourly_cap_of_one_reads_in_singular() {
        for (locale, expected) in [
            (
                Locale::Es,
                "Llegaste al límite de 1 mensaje de IA por hora que paga el grupo, boludo. Cargá créditos con /topup si querés seguir",
            ),
            (
                Locale::En,
                "You reached the limit of 1 group-funded AI message per hour. Use /topup to keep going",
            ),
        ] {
            let denial = ReserveDecision {
                authorized: false,
                user_balance: 0,
                chat_balance: 5_000,
                source: Some(PayerSource::Chat),
                denial: Some(ReserveDenial::CreditlessHourlyCap { limit: 1 }),
            };
            let mut service = conversation(
                vec![Ok(round("must not run", None))],
                Billing {
                    decisions: VecDeque::from([denial]),
                    ..Billing::default()
                },
            );
            let mut request = input();
            request.chat_type = "supergroup".to_owned();
            request.locale = locale;
            assert_eq!(
                service.prepare(request),
                Ok(AiPreparation::reply(expected, None))
            );
        }
    }

    #[test]
    fn zero_creditless_limit_denial_says_the_group_does_not_pay() {
        for (locale, expected) in [
            (
                Locale::Es,
                "El grupo no te paga mensajes de IA, boludo. Cargá créditos con /topup si querés seguir",
            ),
            (
                Locale::En,
                "The group doesn't pay for your AI messages. Use /topup to keep going",
            ),
        ] {
            let denial = ReserveDecision {
                authorized: false,
                user_balance: 0,
                chat_balance: 5_000,
                source: Some(PayerSource::Chat),
                denial: Some(ReserveDenial::CreditlessHourlyCap { limit: 0 }),
            };
            let mut service = conversation(
                vec![Ok(round("must not run", None))],
                Billing {
                    decisions: VecDeque::from([denial]),
                    ..Billing::default()
                },
            );
            let mut request = input();
            request.chat_type = "supergroup".to_owned();
            request.locale = locale;
            assert_eq!(
                service.prepare(request),
                Ok(AiPreparation::reply(expected, None))
            );
            assert!(service.provider.prompts.borrow().is_empty());
        }
    }

    #[test]
    fn own_creditless_limit_denial_says_an_admin_set_it() {
        for (limit, locale, expected) in [
            (
                0,
                Locale::Es,
                "Un admin hizo que el grupo no te pague mensajes de IA, boludo. Cargá créditos con /topup si querés seguir",
            ),
            (
                0,
                Locale::En,
                "An admin stopped the group from paying for your AI messages. Use /topup to keep going",
            ),
            (
                1,
                Locale::Es,
                "Un admin te limitó a 1 mensaje de IA por hora pagado por el grupo, boludo. Cargá créditos con /topup si querés seguir",
            ),
            (
                1,
                Locale::En,
                "An admin limited you to 1 group-funded AI message per hour. Use /topup to keep going",
            ),
            (
                3,
                Locale::Es,
                "Un admin te limitó a 3 mensajes de IA por hora pagados por el grupo, boludo. Cargá créditos con /topup si querés seguir",
            ),
            (
                3,
                Locale::En,
                "An admin limited you to 3 group-funded AI messages per hour. Use /topup to keep going",
            ),
        ] {
            let denial = ReserveDecision {
                authorized: false,
                user_balance: 0,
                chat_balance: 5_000,
                source: Some(PayerSource::Chat),
                denial: Some(ReserveDenial::CreditlessHourlyCap { limit }),
            };
            let mut service = conversation(
                vec![Ok(round("must not run", None))],
                Billing {
                    decisions: VecDeque::from([denial]),
                    ..Billing::default()
                },
            );
            let mut request = input();
            request.chat_type = "supergroup".to_owned();
            request.locale = locale;
            request.creditless_limit = CreditlessLimit::Member(limit);
            assert_eq!(
                service.prepare(request),
                Ok(AiPreparation::reply(expected, None))
            );
            assert!(service.provider.prompts.borrow().is_empty());
        }
    }

    #[test]
    fn interrupted_usage_is_billed_on_failed_delivery_but_empty_calls_refund() {
        let partial = ChatRoundResult {
            text: "partial".to_owned(),
            reasoning: String::new(),
            reasoning_details: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            billing_segment: Some(json!({
                "kind": "chat",
                "model": "synthetic/model",
                "usage": {"cost": "0.00005"},
                "source": "openrouter",
                "metadata": {"provider": "openrouter", "provider_generation_id": "generation-2"}
            })),
        };
        let mut service = conversation(
            vec![Err(ChatRoundError {
                source: OpenRouterChatError::IncompleteStream,
                partial: Box::new(partial),
            })],
            Billing::default(),
        );
        let (_, completion_id, diagnostics) = pending(reply(service.prepare(input())));
        assert!(
            diagnostics
                .iter()
                .any(|value| value.contains("AI provider stream"))
        );
        assert_eq!(
            service.complete_delivery(AiDelivery {
                completion_id,
                delivered: false,
                sent_message_id: None,
                retry: false,
            }),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 1);
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_provider_usage_before_fallback"
        );
        assert!(service.state.outgoing.is_empty());
    }

    #[test]
    fn localized_media_summary_and_prompt_helpers_cover_supported_shapes() {
        assert!(
            NativeConversation::<Provider, Tools, State, Billing>::preparation_error(Locale::Es)
                .contains("Probá")
        );
        for (kind, locale) in [
            (MediaKind::Image, Locale::Es),
            (MediaKind::Image, Locale::En),
            (MediaKind::Audio, Locale::Es),
            (MediaKind::Audio, Locale::En),
        ] {
            assert!(!media_prompt(kind, locale).is_empty());
        }
        assert!(!sticker_prompt(Locale::Es).is_empty());
        assert!(!sticker_prompt(Locale::En).is_empty());
        assert!(!media_command_reply_required(Locale::Es).is_empty());
        assert!(!media_command_reply_required(Locale::En).is_empty());
        assert!(!media_command_none(Locale::Es).is_empty());
        assert!(!media_command_none(Locale::En).is_empty());

        for (kind, visual_kind, locale) in [
            (MediaKind::Audio, None, Locale::Es),
            (MediaKind::Audio, None, Locale::En),
            (MediaKind::Image, Some("sticker"), Locale::Es),
            (MediaKind::Image, Some("sticker"), Locale::En),
            (MediaKind::Image, None, Locale::Es),
            (MediaKind::Image, None, Locale::En),
        ] {
            assert!(
                !media_command_prepare_error(
                    kind,
                    visual_kind,
                    locale,
                    &MediaPipelineError::Download.to_string(),
                )
                .is_empty()
            );
            assert!(!media_command_provider_error(kind, visual_kind, locale).is_empty());
        }
        assert_eq!(sanitize_summary_text("**synthetic**"), "synthetic");
        assert!(
            !media_command_prepare_error(
                MediaKind::Audio,
                None,
                Locale::Es,
                &MediaPipelineError::InvalidAudio.to_string(),
            )
            .is_empty()
        );
        assert!(
            !media_command_prepare_error(
                MediaKind::Audio,
                None,
                Locale::En,
                &MediaPipelineError::InvalidAudio.to_string(),
            )
            .is_empty()
        );
        assert!(
            !media_command_prepare_error(
                MediaKind::Image,
                None,
                Locale::En,
                "synthetic provider failure",
            )
            .is_empty()
        );

        for custom in ["", "25", "25 synthetic focus", "synthetic focus"] {
            assert!(!summary_prompt(custom, Locale::Es).is_empty());
            assert!(!summary_prompt(custom, Locale::En).is_empty());
        }
        assert!(!summary_empty(Locale::Es).is_empty());
        assert!(!summary_error(Locale::Es).is_empty());

        let image = MediaExecution {
            kind: MediaKind::Image,
            file_id: "synthetic-image".to_owned(),
            text: "synthetic visual context".to_owned(),
            billing_segment: None,
            cached: true,
        };
        let audio = MediaExecution {
            kind: MediaKind::Audio,
            file_id: "synthetic-audio".to_owned(),
            text: "synthetic audio context".to_owned(),
            billing_segment: None,
            cached: true,
        };
        let mut empty_messages = Vec::new();
        append_media_context(&mut empty_messages, &image, Locale::Es);
        let mut parts = vec![PromptMessage {
            role: PromptRole::User,
            content: PromptContent::TextParts(vec!["synthetic".to_owned()]),
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        }];
        append_media_context(&mut parts, &image, Locale::Es);
        append_media_context(&mut parts, &image, Locale::En);
        assert!(matches!(&parts[0].content, PromptContent::TextParts(values) if values.len() == 3));
        let mut empty = vec![PromptMessage {
            role: PromptRole::User,
            content: PromptContent::Empty,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        }];
        append_media_context(&mut empty, &audio, Locale::Es);
        assert!(
            matches!(&empty[0].content, PromptContent::Text(value) if value.contains("Transcripción"))
        );

        let mut identity = input();
        identity.sender_username.clear();
        assert_eq!(user_identity(&identity), "Synthetic");
        identity.sender_first_name.clear();
        identity.sender_username = "synthetic_user".to_owned();
        assert_eq!(user_identity(&identity), "(synthetic_user)");
        assert_eq!(group_chat_id(&identity), None);
        identity.chat_type = "group".to_owned();
        assert_eq!(group_chat_id(&identity), Some(42));

        let tool_message = PromptMessage {
            role: PromptRole::Tool,
            content: PromptContent::TextParts(vec!["one".to_owned(), "two".to_owned()]),
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        };
        assert!(matches!(
            estimated_message(&tool_message).content,
            TokenEstimateValue::Sequence(_)
        ));
        let empty_message = PromptMessage {
            role: PromptRole::Assistant,
            content: PromptContent::Empty,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        };
        assert_eq!(
            estimated_message(&empty_message).content,
            TokenEstimateValue::Empty
        );
        assert!(!formatted_date(i64::MAX, i64::MAX, Locale::En).is_empty());
        assert_eq!(format_credit_units(-1), "0.00");
        assert_eq!(format_credit_units(123_456), "1,234.56");

        let mut spanish_group = input();
        spanish_group.chat_type = "supergroup".to_owned();
        assert!(
            NativeConversation::<Provider, Tools, State, Billing>::insufficient(
                Locale::Es,
                &spanish_group,
                &ReserveDecision {
                    authorized: false,
                    user_balance: 1,
                    chat_balance: 2,
                    source: None,
                    denial: None,
                },
            )
            .contains("grupo")
        );
    }

    #[test]
    fn summary_credit_and_memory_failures_are_finalized_without_provider_io() {
        let denied = ReserveDecision {
            authorized: false,
            user_balance: 0,
            chat_balance: 0,
            source: None,
            denial: None,
        };
        let mut service = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([denied.clone()]),
                ..Billing::default()
            },
        );
        assert!(matches!(
            service.prepare_summary_command_streaming(input(), &mut ignore_token),
            Ok(Some(AiPreparation::Reply {
                completion_id: None,
                ..
            }))
        ));

        let mut failing = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            State {
                memory_error: Some("synthetic memory failure".to_owned()),
                ..State::default()
            },
            Billing::default(),
            "synthetic persona",
            DEEPSEEK_MODEL,
            5,
        );
        assert_eq!(
            failing.prepare_summary_command_streaming(input(), &mut ignore_token),
            Err("synthetic memory failure".to_owned())
        );
        assert_eq!(
            failing.billing.settlements[0].reason,
            "summary_preparation_failed"
        );
        assert_eq!(failing.reply_metadata("42", "7"), Ok(None));
        assert!(failing.record_ignored(input()).is_ok());

        let mut extension_denied = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([
                    ReserveDecision {
                        authorized: true,
                        user_balance: 1_000,
                        chat_balance: 0,
                        source: Some(PayerSource::User),
                        denial: None,
                    },
                    denied,
                ]),
                ..Billing::default()
            },
        );
        extension_denied.state.memory.history = vec![HistoryMessage {
            role: PromptRole::User,
            text: "synthetic context ".repeat(1_000),
            tool_notes: Vec::new(),
        }];
        assert!(matches!(
            extension_denied.prepare_summary_command_streaming(input(), &mut ignore_token),
            Ok(Some(AiPreparation::Reply {
                completion_id: Some(_),
                ..
            }))
        ));
        assert_eq!(
            extension_denied.billing.settlements[0].reason,
            "summary_reserve_adjustment_failed"
        );
    }

    fn youtube_conversation(
        outcome: YoutubeOutcome,
        billing: Billing,
    ) -> NativeConversation<Provider, Tools, State, Billing> {
        conversation(vec![Ok(round("synthetic answer", None))], billing).with_youtube(Box::new(
            Youtube {
                outcome,
                cached: false,
            },
        ))
    }

    fn youtube_request(command: &str) -> AiConversationInput {
        let mut request = input();
        request.command = command.to_owned();
        request.message_text = "https://youtu.be/synthetic-video".to_owned();
        request
    }

    #[test]
    fn memory_lookup_searches_the_message_and_includes_the_replied_message() {
        let mut service = conversation(vec![Ok(round("answer", None))], Billing::default());
        let mut request = input();
        request.reply_to_message_id = Some(MessageId(5));
        let (text, _, _) = pending(reply(service.prepare(request)));
        assert_eq!(text, "answer");
        assert_eq!(
            service.state.memory_lookups,
            [(
                "what happened?".to_owned(),
                Some("5".to_owned()),
                Some("7".to_owned())
            )]
        );
    }

    #[test]
    fn memory_failures_settle_the_admission_and_abort_the_operation() {
        let failing_state = || State {
            memory_error: Some("synthetic memory failure".to_owned()),
            ..State::default()
        };
        let mut service = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            failing_state(),
            Billing::default(),
            "synthetic persona",
            DEEPSEEK_MODEL,
            5,
        );
        assert_eq!(
            service.prepare(input()),
            Err("synthetic memory failure".to_owned())
        );
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_request_preparation_failed"
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
        assert_eq!(service.billing.released_operations, ["ai:42:7:88"]);
        assert!(service.provider.prompts.borrow().is_empty());

        let mut unsettled = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            failing_state(),
            Billing {
                settlement_failure: true,
                ..Billing::default()
            },
            "synthetic persona",
            DEEPSEEK_MODEL,
            5,
        );
        assert_eq!(
            unsettled.prepare(input()),
            Err("synthetic settlement failure".to_owned())
        );
        assert_eq!(unsettled.billing.released_operations, ["ai:42:7:88"]);
    }

    #[test]
    fn reservation_failures_abort_before_any_provider_io() {
        let mut base = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                reserve_error: Some("synthetic reserve failure".to_owned()),
                ..Billing::default()
            },
        );
        assert_eq!(
            base.prepare(input()),
            Err("synthetic reserve failure".to_owned())
        );
        assert_eq!(base.billing.reserves.len(), 1);
        assert_eq!(base.billing.released_operations, ["ai:42:7:88"]);
        assert!(base.provider.prompts.borrow().is_empty());

        let mut extension = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                reserve_error: Some("synthetic extension failure".to_owned()),
                reserve_error_after: 1,
                ..Billing::default()
            },
        );
        assert_eq!(
            extension.prepare(input()),
            Err("synthetic extension failure".to_owned())
        );
        assert_eq!(
            extension.billing.reserves[1].metadata["usage_tag"],
            "ai_response_context_extension"
        );
        assert_eq!(extension.billing.released_operations, ["ai:42:7:88"]);
        assert!(extension.provider.prompts.borrow().is_empty());

        let mut summary = conversation(
            Vec::new(),
            Billing {
                reserve_error: Some("synthetic summary reserve failure".to_owned()),
                ..Billing::default()
            },
        );
        assert_eq!(
            summary.prepare_summary_command_streaming(input(), &mut ignore_token),
            Err("synthetic summary reserve failure".to_owned())
        );
        assert_eq!(summary.billing.released_operations, ["summary:42:7:88"]);

        let mut summary_extension = conversation(
            Vec::new(),
            Billing {
                reserve_error: Some("synthetic summary extension failure".to_owned()),
                reserve_error_after: 1,
                ..Billing::default()
            },
        );
        assert_eq!(
            summary_extension.prepare_summary_command_streaming(input(), &mut ignore_token),
            Err("synthetic summary extension failure".to_owned())
        );
        assert_eq!(
            summary_extension.billing.reserves[1].metadata["usage_tag"],
            "summary_command_context_extension"
        );
        assert!(summary_extension.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn denied_extensions_report_settlement_failures_and_stay_silent_when_spontaneous() {
        let long_history = || {
            vec![HistoryMessage {
                role: PromptRole::User,
                text: "synthetic context ".repeat(1_000),
                tool_notes: Vec::new(),
            }]
        };
        let mut unsettled = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                settlement_failure: true,
                ..Billing::default()
            },
        );
        unsettled.state.memory.history = long_history();
        assert_eq!(
            unsettled.prepare(input()),
            Err("synthetic settlement failure".to_owned())
        );
        assert_eq!(
            unsettled.billing.settlements[0].reason,
            "ai_response_reserve_adjustment_failed"
        );

        let mut spontaneous_input = input();
        spontaneous_input.spontaneous = true;
        let mut spontaneous = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                ..Billing::default()
            },
        );
        spontaneous.state.memory.history = long_history();
        assert_eq!(
            spontaneous.prepare(spontaneous_input),
            Ok(AiPreparation::silent())
        );
        assert_eq!(
            spontaneous.billing.settlements[0].reason,
            "ai_response_reserve_adjustment_failed"
        );
        assert!(spontaneous.provider.prompts.borrow().is_empty());

        let mut summary = conversation(
            Vec::new(),
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                settlement_failure: true,
                ..Billing::default()
            },
        );
        summary.state.memory.history = long_history();
        assert_eq!(
            summary.prepare_summary_command_streaming(input(), &mut ignore_token),
            Err("synthetic settlement failure".to_owned())
        );
        assert_eq!(
            summary.billing.settlements[0].reason,
            "summary_reserve_adjustment_failed"
        );
    }

    #[test]
    fn prompts_that_fit_the_base_reservation_skip_the_context_extension() {
        let mut service = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            State::default(),
            Billing::default(),
            "synthetic persona",
            DEEPSEEK_FLASH_MODEL,
            5,
        );
        // The admission reserve only prices the message itself; pad it until
        // the full prompt rounds to the same credit units.
        let mut request = input();
        let fitting = (0..4_000).find_map(|padding| {
            request.message_text = format!("hello{}", " x".repeat(padding));
            let base = estimate_reserve(
                &[PromptMessage::text(PromptRole::User, &request.message_text)],
                DEEPSEEK_FLASH_MODEL,
                None,
            )
            .ok()?;
            let full = service.prompt(&request, None, None, None).ok()?;
            let full = estimate_reserve(&full.messages, DEEPSEEK_FLASH_MODEL, None).ok()?;
            (full <= base).then(|| request.clone())
        });
        let request = fitting.must();
        service
            .provider
            .rounds
            .borrow_mut()
            .push_back(Ok(round("synthetic answer", None)));

        let (text, _, _) = pending(reply(service.prepare(request)));

        assert_eq!(text, "synthetic answer");
        assert_eq!(service.billing.reserves.len(), 1);
        assert_eq!(
            service.billing.reserves[0].metadata["usage_tag"],
            "ai_response_base"
        );

        let mut summary = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::from([Ok(round("- synthetic item", None))])),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            State {
                memory: ConversationMemory {
                    history: vec![HistoryMessage {
                        role: PromptRole::User,
                        text: "hi".to_owned(),
                        tool_notes: Vec::new(),
                    }],
                    ..ConversationMemory::default()
                },
                ..State::default()
            },
            Billing::default(),
            "p",
            DEEPSEEK_FLASH_MODEL,
            5,
        );
        let (text, _, _) = pending(command_reply(
            summary.prepare_summary_command_streaming(input(), &mut ignore_token),
        ));
        assert_eq!(text, "- synthetic item");
        assert_eq!(summary.billing.reserves.len(), 1);
        assert_eq!(
            summary.billing.reserves[0].metadata["usage_tag"],
            "summary_command_base"
        );
    }

    #[test]
    fn reasoning_is_streamed_as_thoughts_before_the_answer() {
        let thinking_round = |text: &str| {
            Ok(ChatRoundResult {
                reasoning: "synthetic reasoning".to_owned(),
                ..round(text, None)
            })
        };
        let mut service =
            conversation(vec![thinking_round("synthetic answer")], Billing::default());
        let (preparation, events) = prepare_with_events(&mut service, input());
        let (text, _, _) = pending(reply(preparation));
        assert_eq!(text, "synthetic answer");
        assert_eq!(
            events,
            [
                AiStreamEvent::Admitted,
                AiStreamEvent::Thought("synthetic reasoning".to_owned()),
                AiStreamEvent::FinalText("synthetic answer".to_owned()),
            ]
        );

        let mut summary =
            conversation(vec![thinking_round("- synthetic item")], Billing::default());
        let mut events = Vec::new();
        let (text, completion_id, _) = pending(command_reply(
            summary.prepare_summary_command_streaming_events(input(), &mut |event| {
                events.push(event);
                Ok(())
            }),
        ));
        assert_eq!(text, "- synthetic item");
        assert_eq!(
            events,
            [
                AiStreamEvent::Thought("synthetic reasoning".to_owned()),
                AiStreamEvent::FinalText("- synthetic item".to_owned()),
            ]
        );
        assert_eq!(
            summary.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            summary.billing.settlements[0].reason,
            "summary_command_stream_success"
        );

        let mut tokens_only =
            conversation(vec![thinking_round("- synthetic item")], Billing::default());
        let mut tokens = Vec::new();
        let (text, _, _) = pending(command_reply(
            tokens_only.prepare_summary_command_streaming(input(), &mut |token| {
                tokens.push(token.to_owned());
                Ok(())
            }),
        ));
        assert_eq!(text, "- synthetic item");
        assert_eq!(tokens, ["- synthetic item"]);
    }

    fn venice_round(text: &str) -> ChatRoundResult {
        ChatRoundResult {
            billing_segment: Some(json!({
                "kind": "chat",
                "model": VENICE_UNCENSORED_MODEL,
                "usage": {"cost": "0.0002"},
                "source": "venice",
                "metadata": {"provider": "venice", "provider_generation_id": "chatcmpl-1"}
            })),
            ..round(text, None)
        }
    }

    /// A conversation whose standard provider would answer "standard".
    fn uncensored_conversation(
        rounds: Vec<Result<ChatRoundResult, ChatRoundError>>,
    ) -> NativeConversation<Provider, Tools, State, Billing> {
        conversation(vec![Ok(round("standard", None))], Billing::default()).with_uncensored_model(
            Provider {
                rounds: RefCell::new(rounds.into()),
                prompts: RefCell::new(Vec::new()),
            },
        )
    }

    /// A catalog nobody answers: the standard model has no price then, so a
    /// turn only works if every hold is sized for the uncensored one.
    fn unreachable_catalog() -> Arc<OpenRouterPricingCache> {
        Arc::new(OpenRouterPricingCache::new("synthetic-key", "not-a-url").must())
    }

    fn uncensored_input() -> AiConversationInput {
        AiConversationInput {
            chat_model: ChatModel::Uncensored,
            ..input()
        }
    }

    #[test]
    fn a_chat_that_picked_the_uncensored_model_is_answered_and_billed_with_it() {
        let mut service = uncensored_conversation(vec![Ok(venice_round("uncensored"))])
            .with_openrouter_pricing(unreachable_catalog());
        let (text, completion_id, _) = pending(reply(service.prepare(uncensored_input())));
        assert_eq!(text, "uncensored");
        assert!(service.provider.prompts.borrow().is_empty());
        for reserve in &service.billing.reserves {
            assert_eq!(reserve.metadata["model"], VENICE_UNCENSORED_MODEL);
        }
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 4);

        // The other chats keep the standard model.
        let mut service = uncensored_conversation(vec![Ok(venice_round("uncensored"))]);
        let (text, ..) = reply(service.prepare(input()));
        assert_eq!(text, "standard");
        assert_eq!(
            service.billing.reserves[0].metadata["model"],
            DEEPSEEK_MODEL
        );

        // So do all of them when the bot has no uncensored provider.
        let mut service = conversation(vec![Ok(round("standard", None))], Billing::default());
        let (text, ..) = reply(service.prepare(uncensored_input()));
        assert_eq!(text, "standard");
        assert_eq!(
            service.billing.reserves[0].metadata["model"],
            DEEPSEEK_MODEL
        );
    }

    #[test]
    fn summaries_use_the_model_the_chat_picked() {
        let mut service = uncensored_conversation(vec![Ok(venice_round("- uncensored item"))])
            .with_openrouter_pricing(unreachable_catalog());
        let (text, completion_id, _) = pending(command_reply(
            service.prepare_summary_command_streaming(uncensored_input(), &mut ignore_token),
        ));
        assert_eq!(text, "- uncensored item");
        assert!(service.provider.prompts.borrow().is_empty());
        for reserve in &service.billing.reserves {
            assert_eq!(reserve.metadata["model"], VENICE_UNCENSORED_MODEL);
        }
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 4);
    }

    #[test]
    fn images_are_described_by_the_model_the_chat_picked() {
        let described = |with_uncensored: bool, chat_model| {
            let mut service = conversation(Vec::new(), Billing::default()).with_media(Box::new(
                FakeMedia::cached("standard description", "Describe"),
            ));
            if with_uncensored {
                service = service.with_uncensored_media(Box::new(FakeMedia::cached(
                    "uncensored description",
                    "Describe",
                )));
            }
            let request = AiConversationInput {
                command: "/describe".to_owned(),
                has_reply: true,
                photo_file_id: Some("synthetic-photo".to_owned()),
                chat_model,
                ..input()
            };
            command_reply(service.prepare_media_command(request)).0
        };
        for (with_uncensored, chat_model, expected) in [
            (true, ChatModel::Uncensored, "uncensored description"),
            (true, ChatModel::Standard, "standard description"),
            (false, ChatModel::Uncensored, "standard description"),
        ] {
            assert_eq!(described(with_uncensored, chat_model), expected);
        }
    }

    #[test]
    fn task_commands_check_credits_for_the_model_the_chat_picked() {
        let mut service = uncensored_conversation(vec![Ok(venice_round("uncensored"))])
            .with_openrouter_pricing(unreachable_catalog());
        service.billing.personal_balance = Some(1_000);
        let (text, ..) = reply(service.prepare(AiConversationInput {
            command: "/task".to_owned(),
            message_text: "synthetic reminder".to_owned(),
            ..uncensored_input()
        }));
        assert_eq!(text, "uncensored");
    }

    #[test]
    fn a_failed_uncensored_reply_is_refunded_and_never_answered_by_the_standard_model() {
        let failed = || {
            Err(ChatRoundError {
                source: OpenRouterChatError::Http {
                    status_code: 402,
                    message: "Insufficient balance".to_owned(),
                },
                partial: Box::new(ChatRoundResult {
                    billing_segment: None,
                    ..round("", None)
                }),
            })
        };
        let mut service = uncensored_conversation(vec![failed(), failed(), failed()]);
        let (text, completion_id, diagnostics) =
            pending(reply(service.prepare(uncensored_input())));
        assert_eq!(text, "I could not answer. Try again");
        assert!(service.provider.prompts.borrow().is_empty());
        assert_eq!(
            diagnostics.last().map(String::as_str),
            Some(
                "AI provider stream (deepseek-v4-1-flash-1214-unrestricted): AI provider returned HTTP 402: Insufficient balance"
            )
        );
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
    }

    #[test]
    fn rejected_stream_consumers_fail_the_turn_with_a_refundable_fallback() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        );
        let (text, completion_id, diagnostics) =
            pending(reply(service.prepare_streaming(input(), &mut |_token| {
                Err("synthetic Telegram rejection".to_owned())
            })));
        assert_eq!(text, "I could not answer. Try again");
        assert!(
            diagnostics
                .iter()
                .any(|value| value.contains("synthetic Telegram rejection"))
        );
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_provider_usage_before_fallback"
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 2);

        let mut summary = conversation(
            vec![Ok(ChatRoundResult {
                reasoning: "synthetic reasoning".to_owned(),
                ..round("- synthetic item", None)
            })],
            Billing::default(),
        );
        let (text, completion_id, diagnostics) = pending(command_reply(
            summary.prepare_summary_command_streaming_events(input(), &mut |event| {
                Err(format!("synthetic rejection of {event:?}"))
            }),
        ));
        assert_eq!(text, "I could not generate the summary. Try again");
        assert_eq!(
            diagnostics,
            [
                r#"summary provider stream (deepseek/deepseek-v4.1-flash-1214): AI provider stream returned an error: synthetic rejection of Thought("synthetic reasoning")"#
            ]
        );
        assert_eq!(
            summary.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            summary.billing.settlements[0].reason,
            "summary_stream_failed_refund"
        );
        assert_eq!(summary.billing.settlements[0].actual_credit_units, 0);
    }

    #[test]
    fn tool_round_limit_answers_with_what_the_tools_found() {
        let tool_round = ChatRoundResult {
            tool_calls: vec![StreamToolCall {
                index: 0,
                id: "synthetic-call".to_owned(),
                call_type: "function".to_owned(),
                name: "synthetic_lookup".to_owned(),
                arguments: "{}".to_owned(),
            }],
            finish_reason: Some("tool_calls".to_owned()),
            ..round("", None)
        };
        let mut service = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::from([
                    Ok(tool_round),
                    Ok(round("synthetic answer from the lookup", None)),
                ])),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::lookup(),
            State::default(),
            Billing::default(),
            "synthetic persona",
            DEEPSEEK_MODEL,
            1,
        );
        let (preparation, events) = prepare_with_events(&mut service, input());
        let (text, completion_id, diagnostics) = pending(reply(preparation));
        assert_eq!(text, "synthetic answer from the lookup");
        assert!(diagnostics.contains(
            &"AI tool loop limit reached: operation_id=ai:42:7:88 provider_rounds=2 tool_calls_executed=1"
                .to_owned()
        ));
        assert!(events.contains(&AiStreamEvent::ToolResult {
            id: "synthetic-call".to_owned(),
            name: "synthetic_lookup".to_owned(),
            output: "synthetic lookup result".to_owned(),
        }));
        assert!(events.contains(&AiStreamEvent::FinalText(
            "synthetic answer from the lookup".to_owned()
        )));
        let prompts = service.provider.prompts.borrow();
        let answer_prompt = prompts.last().map(Vec::as_slice).unwrap_or_default();
        assert_eq!(
            answer_prompt.last().map(|message| message.role),
            Some(PromptRole::System)
        );
        assert_eq!(
            answer_prompt
                .iter()
                .rev()
                .nth(1)
                .map(|message| message.role),
            Some(PromptRole::Tool)
        );
        drop(prompts);
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(service.billing.settlements[0].reason, "ai_response_success");
        assert!(service.billing.settlements[0].actual_credit_units > 0);
    }

    #[test]
    fn tool_round_limit_falls_back_when_the_answer_round_is_empty() {
        let tool_round = ChatRoundResult {
            tool_calls: vec![StreamToolCall {
                index: 0,
                id: "synthetic-call".to_owned(),
                call_type: "function".to_owned(),
                name: "synthetic_lookup".to_owned(),
                arguments: "{}".to_owned(),
            }],
            finish_reason: Some("tool_calls".to_owned()),
            ..round("", None)
        };
        let mut service = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::from([Ok(tool_round), Ok(round(" ", None))])),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::lookup(),
            State::default(),
            Billing::default(),
            "synthetic persona",
            DEEPSEEK_MODEL,
            1,
        );
        let (preparation, _events) = prepare_with_events(&mut service, input());
        let (text, completion_id, _diagnostics) = pending(reply(preparation));
        assert_eq!(text, "I could not answer. Try again");
        assert_eq!(service.provider.prompts.borrow().len(), 2);
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_provider_usage_before_fallback"
        );
        assert!(service.billing.settlements[0].actual_credit_units > 0);
    }

    #[test]
    fn a_cut_stream_keeps_a_long_partial_answer_and_hides_errors_from_history() {
        let long = "la privatización arrancó en 1993 y el contrato prometía inversiones que nunca llegaron del todo";
        let cut = |text: &str| {
            vec![Err(ChatRoundError {
                source: OpenRouterChatError::Stream("synthetic cut".to_owned()),
                partial: Box::new(round(text, None)),
            })]
        };

        let mut kept = conversation(cut(long), Billing::default());
        let (text, completion_id, _diagnostics) = pending(reply(kept.prepare(input())));
        assert_eq!(text, format!("{long}…"));
        assert_eq!(kept.complete_delivery(deliver(completion_id, true)), Ok(()));
        assert_eq!(kept.billing.settlements[0].reason, "ai_response_success");
        assert_eq!(kept.state.outgoing.len(), 1);

        // A short fragment is not worth keeping; the error is not remembered.
        let mut replaced = conversation(cut("la privatización"), Billing::default());
        let (text, completion_id, _diagnostics) = pending(reply(replaced.prepare(input())));
        assert_eq!(text, "I could not answer. Try again");
        assert_eq!(
            replaced.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            replaced.billing.settlements[0].reason,
            "ai_response_provider_usage_before_fallback"
        );
        assert!(replaced.state.outgoing.is_empty());

        for (length, expected_kept) in [(79, false), (80, true)] {
            let partial = "a".repeat(length);
            let mut service = conversation(cut(&partial), Billing::default());
            let (text, _completion_id, _diagnostics) = pending(reply(service.prepare(input())));
            assert_eq!(text.ends_with('…'), expected_kept, "{length}");
        }
    }

    #[test]
    fn spontaneous_failures_without_usage_are_refunded_silently() {
        let unbilled_failure = || {
            vec![Err(ChatRoundError {
                source: OpenRouterChatError::Stream("synthetic provider failure".to_owned()),
                partial: Box::new(ChatRoundResult {
                    billing_segment: None,
                    ..round("partial", None)
                }),
            })]
        };
        let mut request = input();
        request.spontaneous = true;
        let mut service = conversation(unbilled_failure(), Billing::default());
        assert!(matches!(
            service.prepare(request.clone()),
            Ok(AiPreparation::Silent { ref diagnostics })
                if diagnostics.iter().any(|value| value.contains("synthetic provider failure"))
        ));
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_failed_refund"
        );
        assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
        assert!(service.billing.segments.is_empty());

        let mut unsettled = conversation(
            unbilled_failure(),
            Billing {
                settlement_failure: true,
                ..Billing::default()
            },
        );
        assert_eq!(
            unsettled.prepare(request),
            Err("synthetic settlement failure".to_owned())
        );
        assert_eq!(unsettled.billing.released_operations, ["ai:42:7:88"]);
    }

    #[test]
    fn youtube_estimate_errors_reach_the_preparation_without_authorizing_usage() {
        let mut service = youtube_conversation(YoutubeOutcome::EstimateError, Billing::default());
        let request = youtube_request("what");
        let result = service.prepare_youtube(&request, "youtube-estimate-error");
        assert!(matches!(result, Err(error) if error == "synthetic YouTube estimate failure"));
        assert!(service.billing.reserves.is_empty());
    }

    #[test]
    fn youtube_runtime_gaps_keep_the_turn_and_refund_what_was_not_used() {
        let mut unavailable = youtube_conversation(YoutubeOutcome::Unavailable, Billing::default());
        let (text, completion_id, _) = pending(reply(unavailable.prepare(youtube_request("what"))));
        assert_eq!(text, "synthetic answer");
        assert!(
            !prompt_text(&unavailable.provider.prompts.borrow()[0])
                .contains("YOUTUBE VIDEO TRANSCRIPT")
        );
        assert_eq!(
            unavailable.billing.reserves[1].metadata["usage_tag"],
            "youtube_transcript"
        );
        assert_eq!(
            unavailable.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(unavailable.billing.segments.len(), 1);
        assert_eq!(unavailable.billing.segments[0].segment["kind"], "chat");

        let mut failing = youtube_conversation(YoutubeOutcome::RuntimeError, Billing::default());
        let (text, completion_id, diagnostics) =
            pending(reply(failing.prepare(youtube_request("what"))));
        assert_eq!(
            text,
            "I could not get captions for that YouTube video. Try again later"
        );
        assert_eq!(
            diagnostics,
            ["YouTube transcript preparation failed: synthetic YouTube runtime failure"]
        );
        assert!(failing.provider.prompts.borrow().is_empty());
        assert_eq!(
            failing.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(
            failing.billing.settlements[0].reason,
            "ai_response_failed_refund"
        );
        assert_eq!(failing.billing.settlements[0].actual_credit_units, 0);

        let mut spontaneous_request = youtube_request("what");
        spontaneous_request.spontaneous = true;
        let mut unsettled = youtube_conversation(
            YoutubeOutcome::CaptionFailure,
            Billing {
                settlement_failure: true,
                ..Billing::default()
            },
        );
        assert_eq!(
            unsettled.prepare(spontaneous_request),
            Err("synthetic settlement failure".to_owned())
        );
    }

    #[test]
    fn denied_youtube_context_settles_the_admission_before_any_provider_io() {
        for spontaneous in [false, true] {
            let mut service = youtube_conversation(
                YoutubeOutcome::Transcript,
                Billing {
                    decisions: VecDeque::from([authorized(), denied()]),
                    ..Billing::default()
                },
            );
            let mut request = youtube_request("what");
            request.spontaneous = spontaneous;
            let preparation = service.prepare(request);
            if spontaneous {
                assert_eq!(preparation, Ok(AiPreparation::silent()));
            } else {
                let (text, completion_id, _) = reply(preparation);
                assert!(text.contains("out of AI credits"));
                assert_eq!(completion_id.as_deref(), Some("ai:42:7:88"));
            }
            assert_eq!(
                service.billing.settlements[0].reason,
                "youtube_transcript_reserve_failed"
            );
            assert_eq!(service.billing.settlements[0].actual_credit_units, 0);
            assert!(service.provider.prompts.borrow().is_empty());
        }
    }

    #[test]
    fn youtube_commands_refund_unused_reservations_and_report_settlement_failures() {
        let mut denied_command = youtube_conversation(
            YoutubeOutcome::Transcript,
            Billing {
                decisions: VecDeque::from([denied()]),
                ..Billing::default()
            },
        );
        let (text, completion_id, _) =
            command_reply(denied_command.prepare_media_command(youtube_request("/transcript")));
        assert!(text.contains("out of AI credits"));
        assert_eq!(completion_id, None);
        assert!(denied_command.billing.settlements.is_empty());

        for (outcome, reason, expected_text) in [
            (
                YoutubeOutcome::Unavailable,
                "youtube_transcript_unavailable_refund",
                "I could not get captions for that YouTube video. Try again later",
            ),
            (
                YoutubeOutcome::CacheHit,
                "youtube_transcript_cache_hit_refund",
                "synthetic transcript",
            ),
        ] {
            let mut service = youtube_conversation(outcome, Billing::default());
            let (text, completion_id, _) =
                command_reply(service.prepare_media_command(youtube_request("/transcript")));
            assert_eq!(text, expected_text);
            assert!(completion_id.is_some());
            assert_eq!(service.billing.settlements[0].reason, reason);
            assert_eq!(service.billing.settlements[0].actual_credit_units, 0);

            let mut unsettled = youtube_conversation(
                outcome,
                Billing {
                    settlement_failure: true,
                    ..Billing::default()
                },
            );
            assert_eq!(
                unsettled.prepare_media_command(youtube_request("/transcript")),
                Err("synthetic settlement failure".to_owned())
            );
            assert_eq!(unsettled.billing.released_operations, ["ai:42:7:88"]);
        }

        let mut free_failure =
            conversation(Vec::new(), Billing::default()).with_youtube(Box::new(Youtube {
                outcome: YoutubeOutcome::CaptionFailure,
                cached: true,
            }));
        let (text, completion_id, diagnostics) =
            command_reply(free_failure.prepare_media_command(youtube_request("/transcript")));
        assert_eq!(
            text,
            "I could not get captions for that YouTube video. Try again later"
        );
        assert_eq!(completion_id, None);
        assert_eq!(diagnostics, ["synthetic YouTube failure"]);
        assert!(free_failure.billing.reserves.is_empty());
        assert!(free_failure.billing.settlements.is_empty());
    }

    #[test]
    fn free_automatic_images_skip_the_media_reservation() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        )
        .with_media(Box::new(FakeMedia::describer(0)));
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());
        let (_, completion_id, _) = pending(reply(service.prepare(request)));
        assert!(
            prompt_text(&service.provider.prompts.borrow()[0])
                .contains("[Image: synthetic media result]")
        );
        assert!(
            service
                .billing
                .reserves
                .iter()
                .all(|reserve| reserve.metadata["usage_tag"] != "image_context_media")
        );
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Ok(())
        );
        assert_eq!(service.billing.segments[0].segment["kind"], "vision");
        assert_eq!(service.billing.segments[1].segment["kind"], "chat");
    }

    #[test]
    fn denied_media_reservations_report_settlement_failures() {
        let mut service = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                settlement_failure: true,
                ..Billing::default()
            },
        )
        .with_media(Box::new(FakeMedia::describer(5)));
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());
        assert_eq!(
            service.prepare(request),
            Err("synthetic settlement failure".to_owned())
        );
        assert_eq!(
            service.billing.settlements[0].reason,
            "ai_response_media_reserve_failed"
        );
        assert!(service.provider.prompts.borrow().is_empty());

        let mut spontaneous = conversation(
            vec![Ok(round("must not run", None))],
            Billing {
                decisions: VecDeque::from([authorized(), denied()]),
                ..Billing::default()
            },
        )
        .with_media(Box::new(FakeMedia::describer(5)));
        let mut request = input();
        request.photo_file_id = Some("synthetic-image".to_owned());
        request.spontaneous = true;
        assert_eq!(spontaneous.prepare(request), Ok(AiPreparation::silent()));
        assert_eq!(
            spontaneous.billing.settlements[0].reason,
            "ai_response_media_reserve_failed"
        );
        assert!(spontaneous.provider.prompts.borrow().is_empty());
    }

    #[test]
    fn task_commands_without_a_priced_estimate_are_rejected_before_billing() {
        let mut service = conversation(vec![Ok(round("must not run", None))], Billing::default())
            .with_openrouter_pricing(Arc::new(
                OpenRouterPricingCache::new("", "https://openrouter.invalid").must(),
            ));
        let mut task = input();
        task.command = "/tasks".to_owned();
        task.message_text = "remind me tomorrow".to_owned();
        assert_eq!(
            service.prepare(task),
            Ok(AiPreparation::reply(
                "I could not calculate the task cost. Try again",
                None
            ))
        );
        assert!(service.billing.reserves.is_empty());
        assert!(service.provider.prompts.borrow().is_empty());
        assert_eq!(service.state.incoming.len(), 1);
    }

    #[test]
    fn outgoing_history_failures_surface_after_settlement() {
        let mut service = conversation(
            vec![Ok(round("synthetic answer", None))],
            Billing::default(),
        );
        service.state.outgoing_error = Some("synthetic history failure".to_owned());
        let (_, completion_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Err("synthetic history failure".to_owned())
        );
        assert_eq!(service.billing.settlements[0].reason, "ai_response_success");
        assert_eq!(service.state.outgoing.len(), 1);

        // A resent reply reports the same failure without touching billing.
        let saved = serde_json::to_string(&UndeliveredReply {
            text: "saved answer".to_owned(),
            record: true,
            tool_notes: Vec::new(),
        })
        .must();
        service
            .state
            .undelivered
            .insert("ai:42:7:88".to_owned(), saved);
        let (text, completion_id, _) = pending(reply(service.prepare(input())));
        assert_eq!(text, "saved answer");
        assert_eq!(
            service.complete_delivery(deliver(completion_id, true)),
            Err("synthetic history failure".to_owned())
        );
        assert_eq!(service.billing.settlements.len(), 1);
        assert_eq!(service.state.outgoing.len(), 2);
    }

    #[test]
    fn localized_gif_youtube_and_attachment_copy() {
        assert!(gif_prompt(Locale::Es).contains("este GIF"));
        assert_eq!(
            youtube_context_error(Locale::Es),
            "No pude conseguir los subtítulos de ese video de YouTube. Probá más tarde"
        );
        let download = MediaPipelineError::Download.to_string();
        assert_eq!(
            media_command_prepare_error(MediaKind::Image, Some("animation"), Locale::Es, &download),
            "No pude bajar el GIF. Mandalo de nuevo"
        );
        assert_eq!(
            media_command_prepare_error(MediaKind::Image, Some("animation"), Locale::En, &download),
            "I could not download the GIF. Send it again"
        );
        assert_eq!(
            media_command_provider_error(MediaKind::Image, Some("animation"), Locale::Es),
            "No pude sacar qué mierda tiene el GIF. Probá más tarde"
        );
        assert_eq!(
            media_command_provider_error(MediaKind::Image, Some("animation"), Locale::En),
            "I could not describe the GIF. Try again later"
        );

        let image = PromptImage {
            bytes: Arc::from(b"synthetic".to_vec()),
            mime: "image/png".to_owned(),
        };
        let message = |content| PromptMessage {
            role: PromptRole::User,
            content,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        };
        let mut none = Vec::new();
        append_image_context(&mut none, &image, Locale::Es);
        assert!(none.is_empty());

        let mut messages = vec![
            message(PromptContent::TextParts(vec!["uno".to_owned()])),
            message(PromptContent::Empty),
        ];
        append_image_context(&mut messages[..1], &image, Locale::Es);
        append_image_context(&mut messages, &image, Locale::En);
        assert!(matches!(
            &messages[0].content,
            PromptContent::Image { text_parts, .. } if text_parts == &["uno", "[Imagen adjunta]"]
        ));
        assert!(matches!(
            &messages[1].content,
            PromptContent::Image { text_parts, .. } if text_parts == &["[Attached image]"]
        ));

        append_image_context(&mut messages[..1], &image, Locale::En);
        let audio = MediaExecution {
            kind: MediaKind::Audio,
            file_id: "synthetic-audio".to_owned(),
            text: "hola".to_owned(),
            billing_segment: None,
            cached: true,
        };
        append_media_context(&mut messages[..1], &audio, Locale::En);
        assert!(matches!(
            &messages[0].content,
            PromptContent::Image { text_parts, .. }
                if text_parts == &[
                    "uno",
                    "[Imagen adjunta]",
                    "[Attached image]",
                    "[Audio transcription: hola]",
                ]
        ));
    }

    #[test]
    fn type_signatures_remain_infallible_for_no_tool_execution() {
        let _: Result<(), Infallible> = Ok(());
    }

    #[test]
    fn missing_media_runtime_is_reported() {
        let mut service = NativeConversation::new(
            Provider {
                rounds: RefCell::new(VecDeque::new()),
                prompts: RefCell::new(Vec::new()),
            },
            Tools::default(),
            State::default(),
            Billing::default(),
            "system",
            "model",
            1,
        );
        assert_eq!(
            service.media_for(&input()).err().as_deref(),
            Some("native media runtime disappeared")
        );
    }
}
