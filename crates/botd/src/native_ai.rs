//! Concrete native AI and billing adapters for scheduled task execution.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use bot_adapters::openrouter_chat::{
    ChatCompletion, ChatCompletionRequest, ChatGateway, ChatMessage, ChatRole, OpenRouterChatError,
    OpenRouterPricingCache, OpenRouterTransport, complete_with,
};
use bot_core::ai_pricing::calculate_billing_for_segments;
use bot_core::ai_prompt::build_system_prompt;
use bot_core::ai_reserve::{
    EstimatedMessage, ReserveEstimateError, TokenEstimateValue, chat_output_token_limit,
    estimate_chat_reserve_credit_units_with_pricing, estimate_firecrawl_reserve_credit_units,
};
use bot_core::ai_usage::stable_provider_segment_id;
use bot_core::chat_model::ChatModel;
use bot_core::credit_units::{CreditUnits, display_credit_units};
use bot_core::image_model::ChatModels;
use bot_core::locale::{Locale, format_date};
use bot_core::polls::PollRequest;
#[cfg(test)]
use bot_core::provider_pricing::DEEPSEEK_FLASH_MODEL;
use bot_core::provider_pricing::{
    DEEPSEEK_MODEL, TokenPricing, VENICE_UNCENSORED_MODEL, VENICE_UNCENSORED_PRICING,
};
use bot_core::scheduled_tasks::{ScheduledTask, TaskSchedule};
use bot_core::telegram_actions::{SendMessage, TelegramAction};
use bot_core::telegram_input::ChatId;
use chrono::{DateTime, FixedOffset, Offset, Utc};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::conversation::{CreditHold, ReserveDecision};
use crate::dispatcher::ActionSink;
use crate::firecrawl_tool::ScheduledWebSearch;
use crate::native_tools::{NativeTool, tool_schema};
use crate::poll_tools::ScheduledPollDelivery;
use crate::task_executor::{
    TaskAiProvider, TaskBilling, TaskMessenger, TaskPollDeliveryError, TaskPromptMessage,
    TaskProviderFailure, TaskProviderReply, TaskReserveOutcome, build_task_messages,
};
use crate::task_payer::{
    TaskFunds, TaskPayer, TaskPayerPolicy, TaskShortfall, group_chat_id, task_shortfall_message,
};
use crate::tool_requests::{ExternalToolRequest, validate_request};
use crate::venice::VeniceOptions;

pub const PRIMARY_CHAT_MODEL: &str = DEEPSEEK_MODEL;
pub const VISION_MODEL: &str = DEEPSEEK_MODEL;
pub const OPENROUTER_TRANSCRIPTION_MODEL: &str =
    bot_core::provider_pricing::OPENROUTER_TRANSCRIPTION_MODEL;
const SYSTEM_CONTEXT_EXTRA_TOKENS_ESTIMATE: i64 = 4_000;
const TASK_WEB_SEARCH_MAX_USES: usize = 3;
/// Lets a recurring task end itself once its stop condition is met.
pub const FINISH_TASK_TOOL: &str = "finish_task";

/// Builds the tools of one scheduled-task run. They are the tools a message
/// reply gets, except `web_search` and `create_poll`: the task runs those
/// itself, so it can bill the searches and deliver the poll after billing.
pub trait TaskToolFactory: Send {
    /// Builds the tools for a run that uses `models`.
    fn create(
        &mut self,
        task: &ScheduledTask,
        models: ChatModels,
        execution_id: &str,
    ) -> Result<Box<dyn crate::chat_tool_loop::NativeToolRuntime>, String>;

    /// Whether an earlier attempt of this run already used a tool that acts
    /// (see [`NativeTool::acts`]). A retried run must not post or charge
    /// twice.
    fn acted(&mut self, execution_id: &str) -> Result<bool, String>;

    /// Records that this run acts. It runs before the first such tool, so a
    /// crash during the tool still counts.
    fn mark_acted(&mut self, execution_id: &str) -> Result<(), String>;
}

pub fn reservation_pricing_for_model(
    model: &str,
    pricing: Option<&OpenRouterPricingCache>,
) -> Result<TokenPricing, String> {
    if model == VENICE_UNCENSORED_MODEL {
        return Ok(VENICE_UNCENSORED_PRICING);
    }
    if let Some(pricing) = pricing {
        return pricing
            .pricing(model)
            .map_err(|error| format!("OpenRouter pricing lookup failed: {error}"))?
            .ok_or_else(|| format!("OpenRouter catalog has no pricing for {model}"));
    }
    #[cfg(test)]
    if model.split(':').next() == Some(DEEPSEEK_MODEL) {
        return Ok(TokenPricing {
            input_per_million: 300_000,
            cached_input_per_million: Some(6_000),
            cache_write_per_million: None,
            audio_input_per_million: None,
            output_per_million: 1_200_000,
        });
    }
    #[cfg(test)]
    if model.split(':').next() == Some(DEEPSEEK_FLASH_MODEL) {
        return Ok(TokenPricing {
            input_per_million: 67_900,
            cached_input_per_million: Some(16_800),
            cache_write_per_million: None,
            audio_input_per_million: None,
            output_per_million: 168_000,
        });
    }
    Err(format!("OpenRouter pricing is unavailable for {model}"))
}

pub fn estimate_task_reserve_credit_units(
    text: &str,
    locale: &str,
    model: ChatModel,
    pricing: Option<&OpenRouterPricingCache>,
) -> Result<i64, String> {
    let estimated_messages = build_task_messages(text, locale)
        .into_iter()
        .map(|message| EstimatedMessage {
            role: TokenEstimateValue::Text(message.role.to_owned()),
            content: TokenEstimateValue::Text(message.content),
            name: TokenEstimateValue::Empty,
        })
        .collect::<Vec<_>>();
    let model = model.id();
    let pricing = reservation_pricing_for_model(model, pricing)?;
    estimate_chat_reserve_credit_units_with_pricing(
        None,
        &estimated_messages,
        Some(chat_output_token_limit(model)),
        SYSTEM_CONTEXT_EXTRA_TOKENS_ESTIMATE,
        model,
        &pricing,
    )
    .map_err(|error| error.to_string())
}

fn add_task_web_search_reserve(chat: i64) -> Result<i64, ReserveEstimateError> {
    let search = estimate_firecrawl_reserve_credit_units()?;
    let searches = search
        .checked_mul(TASK_WEB_SEARCH_MAX_USES as i64)
        .ok_or(ReserveEstimateError::Overflow)?;
    chat.checked_add(searches)
        .ok_or(ReserveEstimateError::Overflow)
}

/// A model and the API that serves it.
#[derive(Clone)]
struct ModelEndpoint {
    gateway: ChatGateway,
    api_key: String,
    base_url: String,
    model: String,
}

pub struct OpenRouterTaskProvider<Transport> {
    transport: Transport,
    endpoint: ModelEndpoint,
    /// Where the uncensored model runs.
    uncensored: Option<ModelEndpoint>,
    persona: String,
    pricing: Option<Arc<OpenRouterPricingCache>>,
    web_search: Option<Box<dyn ScheduledWebSearch>>,
    tools: Option<Box<dyn TaskToolFactory>>,
}

impl<Transport> OpenRouterTaskProvider<Transport> {
    #[must_use]
    pub fn new(
        transport: Transport,
        api_key: &str,
        base_url: &str,
        model: &str,
        persona: &str,
    ) -> Self {
        Self {
            transport,
            endpoint: ModelEndpoint {
                gateway: ChatGateway::OpenRouter,
                api_key: api_key.to_owned(),
                base_url: base_url.to_owned(),
                model: model.to_owned(),
            },
            uncensored: None,
            persona: persona.to_owned(),
            pricing: None,
            web_search: None,
            tools: None,
        }
    }

    #[must_use]
    pub fn with_openrouter_pricing(mut self, pricing: Arc<OpenRouterPricingCache>) -> Self {
        self.pricing = Some(pricing);
        self
    }

    /// Runs the uncensored model on Venice.
    #[must_use]
    pub fn with_uncensored_model(mut self, options: &VeniceOptions) -> Self {
        self.uncensored = Some(ModelEndpoint {
            gateway: ChatGateway::Venice,
            api_key: options.api_key.clone(),
            base_url: options.base_url.clone(),
            model: ChatModel::Uncensored.id().to_owned(),
        });
        self
    }

    fn endpoint(&self, model: ChatModel) -> &ModelEndpoint {
        match (model, &self.uncensored) {
            (ChatModel::Uncensored, Some(endpoint)) => endpoint,
            _ => &self.endpoint,
        }
    }

    #[must_use]
    pub fn with_web_search(mut self, web_search: Box<dyn ScheduledWebSearch>) -> Self {
        self.web_search = Some(web_search);
        self
    }

    #[must_use]
    pub fn with_tools(mut self, tools: Box<dyn TaskToolFactory>) -> Self {
        self.tools = Some(tools);
        self
    }

    fn request(
        &self,
        endpoint: &ModelEndpoint,
        messages: &[TaskPromptMessage],
        task: &ScheduledTask,
        tools: Option<&dyn crate::chat_tool_loop::NativeToolRuntime>,
        replay: bool,
    ) -> Result<ChatCompletionRequest, OpenRouterChatError> {
        let mut request_messages = Vec::with_capacity(messages.len() + 1);
        request_messages.push(ChatMessage::text(
            ChatRole::System,
            task_system_prompt(&self.persona, task),
        ));
        request_messages.extend(messages.iter().map(|message| {
            ChatMessage::text(task_message_role(message.role), message.content.clone())
        }));
        if replay {
            request_messages.push(ChatMessage::text(ChatRole::System, replay_note(task)));
        }
        let mut request = ChatCompletionRequest::new(&endpoint.model, request_messages);
        if endpoint.gateway == ChatGateway::Venice {
            request.for_venice();
        } else if let Some(pricing) = self.pricing.as_ref() {
            pricing.apply_to_request(&mut request)?;
        }
        request.max_tokens = u64::try_from(chat_output_token_limit(&endpoint.model)).ok();
        if self.web_search.is_some() {
            request.tools = vec![tool_schema(NativeTool::WebSearch)];
        }
        let mut poll_schema = tool_schema(NativeTool::CreatePoll);
        poll_schema["function"]["description"] = json!(
            "Create a native Telegram poll for this scheduled task, only when the task asks for a poll or vote. Include the situation in the question, or explain it in the same assistant message's content. Use short options; do not repeat them in content. Calling this tool finishes the task; the saved poll is delivered after billing. Do not claim it was already sent."
        );
        request.tools.push(poll_schema);
        if let Some(tools) = tools {
            // A retried run that already acted only gets the tools that read.
            request
                .tools
                .extend(tools.schemas().into_iter().filter(|schema| {
                    !replay
                        || !schema
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .is_some_and(acts)
                }));
        }
        if task.schedule != TaskSchedule::Once {
            request.tools.push(finish_task_schema());
        }
        Ok(request)
    }
}

/// Tools that post, change tasks or spend credits. See [`NativeTool::acts`].
fn acts(name: &str) -> bool {
    NativeTool::from_name(name).is_some_and(NativeTool::acts)
}

/// Tells a retried run that its earlier attempt already acted.
fn replay_note(task: &ScheduledTask) -> &'static str {
    if task.locale == "en" {
        "An earlier attempt of this run already sent its files or changed tasks, and that is in the chat. Do not repeat it: write only the text."
    } else {
        "Un intento anterior de esta tarea ya mandó sus archivos o cambió tareas, y eso ya está en el chat. No lo repitas: escribí solo el texto."
    }
}

fn finish_task_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": FINISH_TASK_TOOL,
            "description": "Stop this recurring task after this run. Call it only when the task says to stop once something happens (for example \"until the result is final\") and a tool in this run confirmed it happened. Still write the final message: it is sent, then the task stops.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
        }
    })
}

fn finish_task_output(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => {
            "Listo: esta es la última vez que corre la tarea. Escribí el mensaje final ahora"
        }
        Locale::En => "Done: this is the task's last run. Write the final message now",
    }
}

impl<Transport: OpenRouterTransport> TaskAiProvider for OpenRouterTaskProvider<Transport> {
    type Error = OpenRouterChatError;

    fn complete(
        &mut self,
        messages: &[TaskPromptMessage],
        task: &ScheduledTask,
        execution_id: &str,
        models: ChatModels,
    ) -> Result<TaskProviderReply, TaskProviderFailure<Self::Error>> {
        let trace_id = operation_id(execution_id);
        let endpoint = self.endpoint(models.chat).clone();
        let (mut tools, replay) = self.tools.as_mut().map_or((None, false), |factory| {
            // A failed check counts as a retry: the run may then skip a
            // picture, but it never posts one twice.
            let replay = factory.acted(execution_id).unwrap_or_else(|error| {
                eprintln!(
                    "scheduled task {} acted check failed: {error}",
                    task.id.as_str()
                );
                true
            });
            let tools = factory
                .create(task, models, execution_id)
                .map_err(|error| {
                    eprintln!(
                        "scheduled task {} tools unavailable: {error}",
                        task.id.as_str()
                    );
                })
                .ok();
            (tools, replay)
        });
        let mut request = self
            .request(&endpoint, messages, task, tools.as_deref(), replay)
            .map_err(|source| TaskProviderFailure::new(source, Vec::new()))?;
        let mut finish = false;
        let mut acted = false;
        let mut billing_segments = Vec::new();
        let mut search_uses = 0_usize;
        let locale = if task.locale == "en" {
            Locale::En
        } else {
            Locale::Es
        };
        for round in 1..=crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS {
            let completion = complete_with(
                &self.transport,
                &endpoint.api_key,
                &endpoint.base_url,
                &request,
            )
            .map_err(|source| TaskProviderFailure::new(source, billing_segments.clone()))?;
            crate::chat_tool_loop::trace(
                &trace_id,
                round,
                "provider_round",
                task_round_trace(&completion),
            );
            billing_segments.push(task_completion_segment(endpoint.gateway, &completion));
            let text = completion.text;
            let calls = completion.tool_calls;
            if calls.is_empty() {
                return Ok(TaskProviderReply {
                    text,
                    poll: None,
                    fallback: false,
                    finish,
                    acted,
                    billing_segments,
                });
            }
            let mut assistant = ChatMessage::assistant_tool_calls(calls.clone());
            assistant.content = (!text.is_empty()).then(|| json!(text));
            request.messages.push(assistant);
            for call in calls {
                let name = call.function.name.as_str();
                if name == FINISH_TASK_TOOL && task.schedule != TaskSchedule::Once {
                    finish = true;
                    request.messages.push(ChatMessage::tool_result(
                        call.id,
                        finish_task_output(locale).to_owned(),
                    ));
                    continue;
                }
                let own = matches!(
                    NativeTool::from_name(name),
                    Some(NativeTool::WebSearch | NativeTool::CreatePoll)
                );
                let shared = tools
                    .as_ref()
                    .filter(|tools| !own && tools.contains(name) && !(replay && acts(name)));
                if !own && shared.is_none() {
                    let output = crate::chat_tool_loop::unavailable_tool_output(name);
                    request
                        .messages
                        .push(ChatMessage::tool_result(call.id, output));
                    continue;
                }
                let arguments =
                    match crate::chat_tool_loop::parse_arguments(&call.function.arguments) {
                        Ok(arguments) => arguments,
                        Err(error) => {
                            let output =
                                crate::chat_tool_loop::invalid_arguments_output(name, &error);
                            request
                                .messages
                                .push(ChatMessage::tool_result(call.id, output));
                            continue;
                        }
                    };
                if let Some(tools) = tools.as_mut().filter(|_| !own) {
                    // Reject invalid image choices before the replay guard can
                    // suppress a retry for a picture that was never requested.
                    let arguments = if name == NativeTool::GenerateImage.name() {
                        match tools.check_arguments(name, arguments) {
                            Ok(checked) => checked,
                            Err(output) => {
                                request
                                    .messages
                                    .push(ChatMessage::tool_result(call.id, output));
                                continue;
                            }
                        }
                    } else {
                        arguments
                    };
                    if acts(name) && !acted {
                        if let Err(error) = self
                            .tools
                            .as_mut()
                            .map_or(Ok(()), |factory| factory.mark_acted(execution_id))
                        {
                            eprintln!(
                                "scheduled task {} could not record a tool that acts: {error}",
                                task.id.as_str()
                            );
                            request.messages.push(ChatMessage::tool_result(
                                call.id,
                                crate::tool_output::failed(locale, name),
                            ));
                            continue;
                        }
                        acted = true;
                    }
                    let result = tools.execute(name, &arguments, &call.id);
                    crate::chat_tool_loop::trace(
                        &trace_id,
                        round,
                        "tool_result",
                        crate::chat_tool_loop::tool_trace(
                            name,
                            &call.id,
                            &arguments,
                            Some(&result),
                        ),
                    );
                    billing_segments.extend(result.billing_segment);
                    request.messages.push(ChatMessage::tool_result(
                        call.id,
                        crate::chat_tool_loop::capped_output(&result.output),
                    ));
                    continue;
                }
                if name == NativeTool::CreatePoll.name() {
                    match validate_request(NativeTool::CreatePoll, &arguments, locale) {
                        Ok(ExternalToolRequest::CreatePoll(poll)) => {
                            return Ok(TaskProviderReply {
                                text,
                                poll: Some(poll),
                                fallback: false,
                                finish,
                                acted,
                                billing_segments,
                            });
                        }
                        result => {
                            request.messages.push(ChatMessage::tool_result(
                                call.id,
                                result.err().unwrap_or_default(),
                            ));
                            continue;
                        }
                    }
                }
                let result = if search_uses >= TASK_WEB_SEARCH_MAX_USES {
                    crate::chat_tool_loop::ToolExecutionResult::output(
                        "web_search usage limit reached",
                    )
                } else {
                    search_uses += 1;
                    validate_request(NativeTool::WebSearch, &arguments, locale).map_or_else(
                        crate::chat_tool_loop::ToolExecutionResult::output,
                        |tool_request| {
                            self.web_search.as_mut().map_or_else(
                                || {
                                    crate::chat_tool_loop::ToolExecutionResult::output(
                                        "web_search is unavailable",
                                    )
                                },
                                |search| search.execute(tool_request, &call.id, locale),
                            )
                        },
                    )
                };
                crate::chat_tool_loop::trace(
                    &trace_id,
                    round,
                    "tool_result",
                    crate::chat_tool_loop::tool_trace(name, &call.id, &arguments, Some(&result)),
                );
                if let Some(segment) = result.billing_segment {
                    billing_segments.push(segment);
                }
                request
                    .messages
                    .push(ChatMessage::tool_result(call.id, result.output));
            }
        }
        // Every tool round is spent. One last round may not call tools, so the
        // task still reports what it found instead of failing in silence.
        request.tool_choice = Some("none".to_owned());
        request.messages.push(ChatMessage::text(
            ChatRole::System,
            crate::chat_tool_loop::TOOL_LIMIT_ANSWER_PROMPT,
        ));
        let completion = complete_with(
            &self.transport,
            &endpoint.api_key,
            &endpoint.base_url,
            &request,
        )
        .map_err(|source| TaskProviderFailure::new(source, billing_segments.clone()))?;
        crate::chat_tool_loop::trace(
            &trace_id,
            crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS + 1,
            "provider_round",
            task_round_trace(&completion),
        );
        billing_segments.push(task_completion_segment(endpoint.gateway, &completion));
        // A model that ignores `tool_choice` gets no more tool runs: only its
        // text is used. If that text is empty, the executor's empty-reply
        // retry runs the task again.
        Ok(TaskProviderReply {
            text: completion.text,
            poll: None,
            fallback: false,
            finish,
            acted,
            billing_segments,
        })
    }
}

/// What a task's model round did, without its text.
fn task_round_trace(completion: &ChatCompletion) -> Value {
    json!({
        "model": crate::chat_tool_loop::bounded(&completion.model, 160),
        "generation_id": completion.generation_id.as_deref().map(|id| crate::chat_tool_loop::bounded(id, 160)),
        "finish_reason": completion.finish_reason.as_deref().map(|reason| crate::chat_tool_loop::bounded(reason, 80)),
        "text_chars": completion.text.chars().count(),
        "tool_calls": completion.tool_calls.iter().take(20).map(|call| crate::chat_tool_loop::bounded(&call.function.name, 80)).collect::<Vec<_>>(),
    })
}

fn task_completion_segment(gateway: ChatGateway, completion: &ChatCompletion) -> Value {
    let annotation_types = completion
        .annotations
        .iter()
        .filter_map(|annotation| annotation.get("type").and_then(Value::as_str))
        .collect::<Vec<_>>();
    let mut metadata = Map::from_iter([("provider".to_owned(), json!(gateway.name()))]);
    optional_string(
        &mut metadata,
        "upstream_provider",
        completion.upstream_provider.clone(),
    );
    optional_string(
        &mut metadata,
        "service_tier",
        completion.service_tier.clone(),
    );
    optional_string(
        &mut metadata,
        "provider_generation_id",
        completion.generation_id.clone(),
    );
    if !annotation_types.is_empty() {
        metadata.insert(
            "web_search_citation_count".to_owned(),
            json!(
                annotation_types
                    .iter()
                    .filter(|kind| **kind == "url_citation")
                    .count()
            ),
        );
    }
    json!({
        "kind": "chat",
        "model": completion.model,
        "usage": completion.usage,
        "source": gateway.name(),
        "metadata": metadata,
    })
}

fn optional_string(metadata: &mut Map<String, Value>, key: &str, value: Option<String>) {
    if let Some(value) = value.filter(|value| !value.is_empty()) {
        metadata.insert(key.to_owned(), json!(value));
    }
}

fn task_message_role(role: &str) -> ChatRole {
    match role {
        "system" => ChatRole::System,
        "assistant" => ChatRole::Assistant,
        "tool" => ChatRole::Tool,
        _ => ChatRole::User,
    }
}

fn task_system_prompt(persona: &str, task: &ScheduledTask) -> String {
    let locale = if task.locale == "en" {
        Locale::En
    } else {
        Locale::Es
    };
    build_system_prompt(
        persona,
        locale,
        &formatted_date(i64::from(task.timezone_offset), locale),
        true,
        true,
    )
}

fn formatted_date(timezone_offset_hours: i64, locale: Locale) -> String {
    let unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs().min(i64::MAX as u64) as i64);
    let utc =
        DateTime::<Utc>::from_timestamp(unix_seconds, 0).unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    let seconds = timezone_offset_hours.clamp(-23, 23).saturating_mul(3_600) as i32;
    let offset = FixedOffset::east_opt(seconds).unwrap_or(Utc.fix());
    format_date(utc.with_timezone(&offset).date_naive(), locale)
}

/// Billing refuses a reservation for an operation an earlier attempt
/// already settled or refunded. That is a replay, not a shortfall.
pub(crate) fn already_settled(reason: Option<&str>) -> bool {
    matches!(reason, Some("operation_settled" | "reservation_refunded"))
}

/// What the database said about reserving credits for one task run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskCharge {
    pub ok: bool,
    pub reason: Option<String>,
    pub user_balance: i64,
    pub chat_balance: i64,
    /// The member used their hourly allowance of group-paid messages.
    pub hourly_limit: Option<i64>,
}

/// A task run is paid like an AI message from its creator: the same
/// reservation, hourly allowance and who-pays-first rules apply.
pub trait TaskCreditStore {
    type Error: std::fmt::Display;

    fn charge(
        &mut self,
        user_id: i64,
        payer: &TaskPayer,
        amount: i32,
        metadata: &Map<String, Value>,
        ids: (&str, &str),
    ) -> Result<TaskCharge, Self::Error>;

    /// Holds more credits for a tool under a run that `charge` already
    /// authorized, with the same payer. A refusal keeps the run's own hold.
    fn extend(
        &mut self,
        user_id: i64,
        payer: &TaskPayer,
        amount: i64,
        metadata: &Map<String, Value>,
        ids: (&str, &str),
    ) -> Result<ReserveDecision, Self::Error>;

    fn record_segment(
        &mut self,
        user_id: i64,
        chat_id: Option<i64>,
        metadata: &Value,
    ) -> Result<bool, Self::Error>;

    fn list_segments(
        &mut self,
        user_id: i64,
        operation_id: &str,
    ) -> Result<Vec<Value>, Self::Error>;

    fn settle_once(
        &mut self,
        user_id: i64,
        chat_id: Option<i64>,
        operation_id: &str,
        actual_credit_units: i64,
        metadata: &Map<String, Value>,
    ) -> Result<bool, Self::Error>;
}

#[derive(Debug, PartialEq, Eq, Error)]
pub enum NativeTaskBillingError {
    #[error("scheduled-task credit estimate failed: {0}")]
    Estimate(String),
    #[error("scheduled-task credit amount exceeds the database range")]
    AmountRange,
    #[error("scheduled-task credit storage failed: {0}")]
    Store(String),
    #[error("scheduled-task usage pricing failed: {0}")]
    Pricing(String),
    #[error("scheduled task has no billable user")]
    MissingUser,
    #[error("scheduled-task run holds no credits")]
    NoReservation,
    #[error("scheduled-task billing lock is poisoned")]
    Lock,
}

impl NativeTaskBillingError {
    fn store(error: impl std::fmt::Display) -> Self {
        Self::Store(error.to_string())
    }

    fn estimate(error: ReserveEstimateError) -> Self {
        Self::Estimate(error.to_string())
    }
}

pub struct PostgresTaskBilling<Store> {
    store: Store,
    model: String,
    pricing: Option<Arc<OpenRouterPricingCache>>,
    web_search_enabled: bool,
    /// Without it every run is paid from the creator's personal credits.
    payer_policy: Option<Box<dyn TaskPayerPolicy>>,
    /// The payer of each authorized run until it settles, so a tool's hold
    /// goes to the same payer.
    payers: HashMap<String, TaskPayer>,
}

impl<Store> PostgresTaskBilling<Store> {
    #[must_use]
    pub fn new(store: Store, model: &str) -> Self {
        Self {
            store,
            model: model.to_owned(),
            pricing: None,
            web_search_enabled: false,
            payer_policy: None,
            payers: HashMap::new(),
        }
    }

    #[must_use]
    pub fn with_openrouter_pricing(mut self, pricing: Arc<OpenRouterPricingCache>) -> Self {
        self.pricing = Some(pricing);
        self
    }

    #[must_use]
    pub fn with_payer_policy(mut self, policy: Box<dyn TaskPayerPolicy>) -> Self {
        self.payer_policy = Some(policy);
        self
    }

    #[must_use]
    pub const fn with_web_search(mut self, enabled: bool) -> Self {
        self.web_search_enabled = enabled;
        self
    }

    fn settle_amount(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        segments: &[Value],
        reason: &'static str,
        amount: i64,
        pricing: Option<&Value>,
    ) -> Result<(), NativeTaskBillingError>
    where
        Store: TaskCreditStore,
    {
        let user_id = task.user_id.ok_or(NativeTaskBillingError::MissingUser)?;
        let operation_id = operation_id(execution_id);
        let mut settlement = Map::new();
        settlement.insert("reason".to_owned(), json!(reason));
        settlement.insert("task_id".to_owned(), json!(task.id.as_str()));
        settlement.insert("execution_id".to_owned(), json!(execution_id));
        settlement.insert("operation_id".to_owned(), json!(operation_id));
        if !segments.is_empty() {
            settlement.insert("billing_segments".to_owned(), json!(segments));
        }
        if let Some(pricing) = pricing {
            copy_task_pricing_metadata(&mut settlement, pricing);
        }
        // The group is named even when the setting changed since the
        // reservation, so settling can always reach whichever payer held it.
        self.store
            .settle_once(
                user_id,
                group_chat_id(&task.chat_id),
                &operation_id,
                amount,
                &settlement,
            )
            .map_err(NativeTaskBillingError::store)?;
        Ok(())
    }

    /// Holds `amount` credit units for a tool of the run `execution_id`,
    /// under the run's operation and payer.
    pub fn hold(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        (kind, number): (&str, usize),
        amount: i64,
    ) -> Result<ReserveDecision, NativeTaskBillingError>
    where
        Store: TaskCreditStore,
    {
        let user_id = task.user_id.ok_or(NativeTaskBillingError::MissingUser)?;
        let payer = *self
            .payers
            .get(execution_id)
            .ok_or(NativeTaskBillingError::NoReservation)?;
        let operation_id = operation_id(execution_id);
        let reservation_id = format!("{operation_id}:{kind}:{number}");
        let metadata = Map::from_iter([
            ("command".to_owned(), json!("task")),
            ("usage_tag".to_owned(), json!(kind)),
            ("settlement_id".to_owned(), json!(reservation_id)),
            ("operation_id".to_owned(), json!(operation_id)),
            ("task_id".to_owned(), json!(task.id.as_str())),
            ("execution_id".to_owned(), json!(execution_id)),
            ("chat_id".to_owned(), json!(task.chat_id)),
            ("reserved_credit_units".to_owned(), json!(amount)),
        ]);
        self.store
            .extend(
                user_id,
                &payer,
                amount,
                &metadata,
                (&reservation_id, &operation_id),
            )
            .map_err(NativeTaskBillingError::store)
    }

    fn finalize(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        new_segments: &[Value],
        reason: &'static str,
    ) -> Result<(), NativeTaskBillingError>
    where
        Store: TaskCreditStore,
    {
        // The run is over, so no tool holds more credits for it.
        self.payers.remove(execution_id);
        let user_id = task.user_id.ok_or(NativeTaskBillingError::MissingUser)?;
        let operation_id = operation_id(execution_id);
        for segment in new_segments {
            let metadata = json!({
                "operation_id": operation_id,
                "segment_id": stable_provider_segment_id(segment),
                "task_id": task.id.as_str(),
                "execution_id": execution_id,
                "segment": segment,
            });
            self.store
                .record_segment(user_id, group_chat_id(&task.chat_id), &metadata)
                .map_err(NativeTaskBillingError::store)?;
        }
        let durable_segments = self
            .store
            .list_segments(user_id, &operation_id)
            .map_err(NativeTaskBillingError::store)?;
        if durable_segments.is_empty() {
            return self.settle_amount(task, execution_id, &[], reason, 0, None);
        }
        let pricing = calculate_billing_for_segments(&json!(durable_segments))
            .map_err(|error| NativeTaskBillingError::Pricing(error.to_string()))?;
        if pricing.get("pricing_complete").and_then(Value::as_bool) != Some(true) {
            return Ok(());
        }
        let amount = pricing
            .get("charged_credit_units")
            .and_then(Value::as_i64)
            .ok_or(NativeTaskBillingError::Pricing(String::from(
                "missing charge total",
            )))?;
        self.settle_amount(
            task,
            execution_id,
            &durable_segments,
            reason,
            amount,
            Some(&pricing),
        )
    }
}

fn copy_task_pricing_metadata(metadata: &mut Map<String, Value>, pricing: &Value) {
    for key in [
        "pricing_version",
        "raw_usd_micros",
        "model_breakdown",
        "tool_breakdown",
        "segment_breakdown",
        "pricing_complete",
    ] {
        if let Some(value) = pricing.get(key) {
            metadata.insert(key.to_owned(), value.clone());
        }
    }
}

impl<Store: TaskCreditStore> TaskBilling for PostgresTaskBilling<Store> {
    type Error = NativeTaskBillingError;

    fn reserve(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        prompt: &[TaskPromptMessage],
        model: ChatModel,
    ) -> Result<TaskReserveOutcome, Self::Error> {
        let user_id = task.user_id.ok_or(NativeTaskBillingError::MissingUser)?;
        let estimated_messages = prompt
            .iter()
            .map(|message| EstimatedMessage {
                role: TokenEstimateValue::Text(message.role.to_owned()),
                content: TokenEstimateValue::Text(message.content.clone()),
                name: TokenEstimateValue::Empty,
            })
            .collect::<Vec<_>>();
        let model = match model {
            ChatModel::Standard => self.model.clone(),
            ChatModel::Uncensored => model.id().to_owned(),
        };
        let pricing = reservation_pricing_for_model(&model, self.pricing.as_deref())
            .map_err(NativeTaskBillingError::Estimate)?;
        let chat_amount = estimate_chat_reserve_credit_units_with_pricing(
            None,
            &estimated_messages,
            Some(chat_output_token_limit(&model)),
            SYSTEM_CONTEXT_EXTRA_TOKENS_ESTIMATE,
            &model,
            &pricing,
        )
        .map_err(NativeTaskBillingError::estimate)?;
        let amount = if self.web_search_enabled {
            add_task_web_search_reserve(chat_amount).map_err(NativeTaskBillingError::estimate)?
        } else {
            chat_amount
        };
        let amount_i32 = i32::try_from(amount).map_err(|_| NativeTaskBillingError::AmountRange)?;
        let operation_id = operation_id(execution_id);
        let idempotency_key = format!("{operation_id}:reserve");
        let metadata = Map::from_iter([
            ("command".to_owned(), json!("task")),
            ("usage_tag".to_owned(), json!("task_ai")),
            ("settlement_id".to_owned(), json!(idempotency_key)),
            ("operation_id".to_owned(), json!(operation_id)),
            ("task_id".to_owned(), json!(task.id.as_str())),
            ("execution_id".to_owned(), json!(execution_id)),
            ("chat_id".to_owned(), json!(task.chat_id)),
            ("reserved_credit_units".to_owned(), json!(amount)),
            ("model".to_owned(), json!(model)),
        ]);
        let payer = match self.payer_policy.as_mut() {
            Some(policy) => policy
                .payer(&task.chat_id, user_id)
                .map_err(NativeTaskBillingError::Store)?,
            None => TaskPayer::PERSONAL,
        };
        let result = self
            .store
            .charge(
                user_id,
                &payer,
                amount_i32,
                &metadata,
                (&idempotency_key, &operation_id),
            )
            .map_err(NativeTaskBillingError::store)?;
        if result.ok {
            self.payers.insert(execution_id.to_owned(), payer);
            return Ok(TaskReserveOutcome::Authorized);
        }
        if already_settled(result.reason.as_deref()) {
            return Ok(TaskReserveOutcome::AlreadySettled);
        }
        Ok(TaskReserveOutcome::Denied {
            message: denied_message(task, &payer, &result, amount),
        })
    }

    fn settle(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        segments: &[Value],
        reason: &'static str,
    ) -> Result<(), Self::Error> {
        self.finalize(task, execution_id, segments, reason)
    }

    fn refund(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        reason: &'static str,
    ) -> Result<(), Self::Error> {
        self.finalize(task, execution_id, &[], reason)
    }
}

fn operation_id(execution_id: &str) -> String {
    format!("task:{execution_id}")
}

/// Task billing that the executor and a run's tools share, so a tool's
/// hold joins the run's charge.
pub type SharedTaskBilling<Store> = Arc<Mutex<PostgresTaskBilling<Store>>>;

impl<Store: TaskCreditStore> TaskBilling for SharedTaskBilling<Store> {
    type Error = NativeTaskBillingError;

    fn reserve(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        prompt: &[TaskPromptMessage],
        model: ChatModel,
    ) -> Result<TaskReserveOutcome, Self::Error> {
        self.lock()
            .map_err(|_poisoned| NativeTaskBillingError::Lock)?
            .reserve(task, execution_id, prompt, model)
    }

    fn settle(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        segments: &[Value],
        reason: &'static str,
    ) -> Result<(), Self::Error> {
        self.lock()
            .map_err(|_poisoned| NativeTaskBillingError::Lock)?
            .settle(task, execution_id, segments, reason)
    }

    fn refund(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        reason: &'static str,
    ) -> Result<(), Self::Error> {
        self.lock()
            .map_err(|_poisoned| NativeTaskBillingError::Lock)?
            .refund(task, execution_id, reason)
    }
}

/// Holds credits for a tool's cost under one task run, like
/// [`crate::conversation::ReplyCredits`] does under a reply.
pub struct TaskCredits<Store> {
    billing: SharedTaskBilling<Store>,
    task: ScheduledTask,
    execution_id: String,
    holds: usize,
}

impl<Store> TaskCredits<Store> {
    #[must_use]
    pub fn new(
        billing: SharedTaskBilling<Store>,
        task: &ScheduledTask,
        execution_id: &str,
    ) -> Self {
        Self {
            billing,
            task: task.clone(),
            execution_id: execution_id.to_owned(),
            holds: 0,
        }
    }
}

impl<Store: TaskCreditStore> CreditHold for TaskCredits<Store> {
    fn hold(&mut self, kind: &str, amount: i64) -> Result<ReserveDecision, String> {
        self.holds += 1;
        self.billing
            .lock()
            .map_err(|_poisoned| NativeTaskBillingError::Lock)
            .and_then(|mut billing| {
                billing.hold(&self.task, &self.execution_id, (kind, self.holds), amount)
            })
            .map_err(|error| error.to_string())
    }
}

/// A run the group would pay for names whose credits fell short, like task
/// creation does. Anything else keeps the personal wording.
fn denied_message(
    task: &ScheduledTask,
    payer: &TaskPayer,
    result: &TaskCharge,
    amount: i64,
) -> String {
    let shortfall = match (
        result.hourly_limit,
        payer.paying_chat(),
        payer.group_chat_id,
    ) {
        (Some(limit), _, _) => TaskShortfall::HourlyLimit { limit },
        (None, Some(_), _) => TaskShortfall::Both,
        (None, None, Some(_)) => TaskShortfall::GroupOff,
        (None, None, None) => {
            return insufficient_credits_message(task.locale.as_str(), result.user_balance);
        }
    };
    let funds = TaskFunds {
        personal: result.user_balance,
        group: result.chat_balance,
        hourly_used: 0,
    };
    let locale = if task.locale == "en" {
        Locale::En
    } else {
        Locale::Es
    };
    format!(
        "{}: {}",
        task.user_name,
        task_shortfall_message(shortfall, &funds, amount, locale)
    )
}

fn insufficient_credits_message(locale: &str, balance: i64) -> String {
    let balance = display_credit_units(CreditUnits::new(balance));
    if locale == "en" {
        format!("You are out of AI credits. Balance: {balance}\nUse /topup to add more")
    } else {
        format!(
            "Te quedaste seco de créditos de IA, boludo. Saldo: {balance}\nMetele /topup si querés que siga laburando"
        )
    }
}

pub struct ActionTaskMessenger<Sink> {
    sink: Sink,
    polls: Option<Box<dyn ScheduledPollDelivery>>,
}

impl<Sink> ActionTaskMessenger<Sink> {
    #[must_use]
    pub const fn new(sink: Sink) -> Self {
        Self { sink, polls: None }
    }

    #[must_use]
    pub fn with_polls(mut self, polls: Box<dyn ScheduledPollDelivery>) -> Self {
        self.polls = Some(polls);
        self
    }
}

impl<Sink> TaskMessenger for ActionTaskMessenger<Sink>
where
    Sink: ActionSink,
    Sink::Error: std::fmt::Display,
{
    type Error = String;

    fn send(&mut self, chat_id: &str, text: &str) -> Result<(), Self::Error> {
        let chat_id = chat_id
            .parse::<i64>()
            .map_err(|_| "scheduled-task Telegram chat ID is invalid".to_owned())?;
        self.sink
            .execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(chat_id),
                text,
            )))
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn send_poll(
        &mut self,
        task: &ScheduledTask,
        poll: &PollRequest,
    ) -> Result<(), TaskPollDeliveryError> {
        self.polls
            .as_mut()
            .ok_or_else(|| TaskPollDeliveryError {
                message: "scheduled polls are unavailable".to_owned(),
                retry_after_seconds: None,
            })?
            .send(task, poll)
    }
}

#[cfg(test)]
#[allow(clippy::panic, clippy::expect_used)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Arc;

    use crate::native_ai::TaskCharge;
    use crate::task_payer::TaskPayer;
    use bot_adapters::openrouter_chat::{
        HttpRequest, HttpResponse, OpenRouterChatError, OpenRouterPricingCache, OpenRouterTransport,
    };
    use bot_core::chat_model::ChatModel;
    use bot_core::image_model::ChatModels;
    use bot_core::locale::Locale;
    use bot_core::polls::PollRequest;
    use bot_core::scheduled_tasks::{ScheduledTask, TaskId, TaskSchedule};
    use bot_core::telegram_actions::TelegramAction;
    use serde_json::{Map, Value, json};

    use crate::venice::VeniceOptions;

    use super::{
        ActionTaskMessenger, NativeTaskBillingError, OpenRouterTaskProvider, PostgresTaskBilling,
        TaskAiProvider, TaskBilling, TaskCreditStore, TaskMessenger, TaskPromptMessage,
        TaskReserveOutcome, reservation_pricing_for_model,
    };
    use crate::chat_tool_loop::{NativeToolRuntime, ToolExecutionResult};
    use crate::conversation::{CreditHold, ReserveDecision};
    use crate::dispatcher::{ActionReceipt, ActionSink};
    use crate::firecrawl_tool::ScheduledWebSearch;
    use crate::tool_requests::ExternalToolRequest;

    struct Search;

    impl ScheduledWebSearch for Search {
        fn execute(
            &mut self,
            _request: ExternalToolRequest,
            _tool_call_id: &str,
            _locale: Locale,
        ) -> ToolExecutionResult {
            ToolExecutionResult {
                output: "synthetic search".to_owned(),
                failure_fallback: None,
                billing_segment: Some(json!({
                    "kind": "web_search",
                    "model": "",
                    "usage": {},
                    "source": "firecrawl",
                    "metadata": {
                        "tool_call_id": "call-1",
                        "firecrawl_credits_used": 2
                    }
                })),
                diagnostics: Vec::new(),
            }
        }
    }

    struct Transport {
        requests: RefCell<Vec<HttpRequest>>,
        responses: RefCell<VecDeque<HttpResponse>>,
    }

    impl OpenRouterTransport for Transport {
        fn post(&self, request: &HttpRequest) -> Result<HttpResponse, OpenRouterChatError> {
            self.requests.borrow_mut().push(request.clone());
            self.responses
                .borrow_mut()
                .pop_front()
                .ok_or(OpenRouterChatError::Transport(
                    "missing response".to_owned(),
                ))
        }
    }

    fn task(locale: &str) -> ScheduledTask {
        let id = TaskId::new("task123");
        let Ok(id) = id else { panic!() };
        ScheduledTask {
            id,
            chat_id: "-100123".to_owned(),
            text: "synthetic task".to_owned(),
            user_name: "synthetic-user".to_owned(),
            user_id: Some(42),
            schedule: TaskSchedule::Once,
            timezone_offset: -3,
            locale: locale.to_owned(),
            schedule_anchor_at: Some(1_000),
            next_run_at: Some(1_000),
            last_execution_id: None,
            resume_at: None,
        }
    }

    #[test]
    fn openrouter_task_request_preserves_system_tool_usage_and_billing_contract() {
        let transport = Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::from([HttpResponse {
                status_code: 200,
                body: json!({
                    "id": "generation-1",
                    "model": "resolved/model",
                    "provider": "Synthetic Provider",
                    "service_tier": "paid",
                    "choices": [{
                        "message": {
                            "content": "synthetic answer",
                            "annotations": [{"type": "url_citation"}]
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7}
                })
                .to_string(),
                headers: BTreeMap::new(),
            }])),
        };
        let mut provider = OpenRouterTaskProvider::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_web_search(Box::new(Search));
        let reply = provider.complete(
            &[
                TaskPromptMessage {
                    role: "system",
                    content: "synthetic rule".to_owned(),
                },
                TaskPromptMessage {
                    role: "assistant",
                    content: "synthetic draft".to_owned(),
                },
                TaskPromptMessage {
                    role: "tool",
                    content: "synthetic result".to_owned(),
                },
                TaskPromptMessage {
                    role: "user",
                    content: "do it".to_owned(),
                },
            ],
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert_eq!(reply.text, "synthetic answer");
        assert!(!reply.fallback);
        assert_eq!(reply.billing_segments[0]["model"], "resolved/model");
        assert_eq!(
            reply.billing_segments[0]["metadata"]["provider_generation_id"],
            "generation-1"
        );
        assert_eq!(
            reply.billing_segments[0]["metadata"]["web_search_citation_count"],
            1
        );
        let request = &provider.transport.requests.borrow()[0];
        assert_eq!(request.bearer_token, "synthetic-key");
        let body = serde_json::from_str::<Value>(&request.body);
        let Ok(body) = body else { panic!() };
        assert_eq!(body["max_tokens"], 8_192);
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "web_search");
        assert!(
            body["messages"][0]["content"]
                .as_str()
                .is_some_and(|content| content.contains("RUNNING SCHEDULED TASK:"))
        );
        assert!(
            body["messages"][0]["content"]
                .as_str()
                .is_some_and(|content| content.contains("synthetic persona"))
        );
        for (index, (role, content)) in [
            ("system", "synthetic rule"),
            ("assistant", "synthetic draft"),
            ("tool", "synthetic result"),
            ("user", "do it"),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(body["messages"][index + 1]["role"], role);
            assert_eq!(body["messages"][index + 1]["content"], content);
        }
    }

    fn venice_options() -> VeniceOptions {
        VeniceOptions {
            api_key: "synthetic-venice-key".to_owned(),
            base_url: "https://venice.example.test/api/v1".to_owned(),
        }
    }

    #[test]
    fn tasks_run_with_the_model_their_chat_picked() {
        let responses = (0..2).map(|_| completion(json!({"content": "synthetic answer"})));
        // The OpenRouter catalog is unreachable, which only matters to the
        // standard model.
        let catalog = OpenRouterPricingCache::new("synthetic-key", "not-a-url");
        let Ok(catalog) = catalog else { panic!() };
        let factory = Factory::new(Ok(()));
        let tool_models = Arc::clone(&factory.models);
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(responses.collect()),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_openrouter_pricing(Arc::new(catalog))
        .with_tools(Box::new(factory))
        .with_uncensored_model(&venice_options());

        let reply = provider.complete(
            &prompt(),
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Uncensored),
        );
        let Ok(reply) = reply else { panic!() };
        assert_eq!(reply.billing_segments[0]["source"], "venice");
        assert_eq!(reply.billing_segments[0]["metadata"]["provider"], "venice");

        assert!(
            provider
                .complete(
                    &prompt(),
                    &task("en"),
                    "task123:1001",
                    ChatModels::from_chat(ChatModel::Standard)
                )
                .is_err()
        );
        provider.pricing = None;
        let reply = provider.complete(
            &prompt(),
            &task("en"),
            "task123:1002",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert_eq!(reply.billing_segments[0]["source"], "openrouter");
        assert_eq!(
            tool_models.lock().map(|models| models.clone()).ok(),
            Some(vec![
                ChatModel::Uncensored,
                ChatModel::Standard,
                ChatModel::Standard
            ])
        );

        let requests = provider.transport.requests.borrow();
        let sent = requests
            .iter()
            .map(|request| {
                let body = serde_json::from_str::<Value>(&request.body).unwrap_or_default();
                (
                    request.url.as_str(),
                    request.bearer_token.as_str(),
                    body["model"].as_str().unwrap_or_default().to_owned(),
                    body["max_tokens"].as_u64(),
                    body["venice_parameters"].clone(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            sent,
            [
                (
                    "https://venice.example.test/api/v1/chat/completions",
                    "synthetic-venice-key",
                    "deepseek-v4-1-flash-1214-unrestricted".to_owned(),
                    Some(8_192),
                    json!({"include_venice_system_prompt": false}),
                ),
                (
                    "https://synthetic.invalid/api/v1/chat/completions",
                    "synthetic-key",
                    "deepseek/deepseek-v4.1-flash-1214".to_owned(),
                    Some(8_192),
                    Value::Null,
                ),
            ]
        );
    }

    #[test]
    fn a_task_that_uses_every_tool_round_answers_with_the_same_model() {
        let rounds = crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
        let call = json!([{
            "id": "call-1",
            "type": "function",
            "function": {"name": "synthetic_lookup", "arguments": "{}"}
        }]);
        let responses = (0..rounds)
            .map(|_| completion(json!({"content": null, "tool_calls": call})))
            .chain([completion(json!({"content": "synthetic answer"}))]);
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(responses.collect()),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_uncensored_model(&venice_options());
        let reply = provider.complete(
            &prompt(),
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Uncensored),
        );
        let Ok(reply) = reply else { panic!() };
        assert_eq!(reply.text, "synthetic answer");
        let requests = provider.transport.requests.borrow();
        assert_eq!(requests.len(), rounds + 1);
        for request in requests.iter() {
            assert_eq!(request.bearer_token, "synthetic-venice-key");
            assert!(request.url.starts_with("https://venice.example.test/"));
        }
        for segment in &reply.billing_segments {
            assert_eq!(segment["source"], "venice");
        }
    }

    #[test]
    fn task_holds_are_priced_for_the_model_the_chat_picked() {
        // Without the catalog the standard model has no price.
        let catalog = OpenRouterPricingCache::new("synthetic-key", "not-a-url");
        let Ok(catalog) = catalog else { panic!() };
        let mut billing =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214")
                .with_openrouter_pricing(Arc::new(catalog));
        assert_eq!(
            billing.reserve(
                &task("en"),
                "task123:1000",
                &prompt(),
                ChatModel::Uncensored
            ),
            Ok(TaskReserveOutcome::Authorized)
        );
        assert!(
            billing
                .reserve(&task("en"), "task123:1001", &prompt(), ChatModel::Standard)
                .is_err()
        );
        let charges = billing.store.charges.borrow();
        assert_eq!(charges.len(), 1);
        assert_eq!(
            charges[0].4["model"],
            "deepseek-v4-1-flash-1214-unrestricted"
        );
        // 8,192 output tokens at US$0.30 per million are almost 50 units.
        assert!((50..100).contains(&charges[0].1), "{}", charges[0].1);
    }

    #[test]
    fn reservation_pricing_reports_catalog_lookup_failures() {
        let pricing = OpenRouterPricingCache::new("synthetic-key", "not-a-url");
        let Ok(pricing) = pricing else { panic!() };
        let result = reservation_pricing_for_model("synthetic/model", Some(&pricing));
        assert!(result.is_err());
    }

    #[test]
    fn older_task_pricing_only_copies_fields_that_exist() {
        let mut metadata = serde_json::Map::from_iter([("source".to_owned(), json!("task"))]);
        super::copy_task_pricing_metadata(&mut metadata, &json!({ "raw_usd_micros": 15 }));
        assert_eq!(
            Value::Object(metadata),
            json!({"source": "task", "raw_usd_micros": 15})
        );
    }

    #[test]
    fn task_pricing_lookup_failure_stops_provider_before_transport_io() {
        let transport = Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::new()),
        };
        let pricing = OpenRouterPricingCache::new("synthetic-key", "not-a-url");
        let Ok(pricing) = pricing else { panic!() };
        let pricing = Arc::new(pricing);
        let mut provider = OpenRouterTaskProvider::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_openrouter_pricing(pricing);

        let failure = provider
            .complete(
                &[TaskPromptMessage {
                    role: "user",
                    content: "do it".to_owned(),
                }],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .err();
        let Some(failure) = failure else { panic!() };
        assert_eq!(failure.source, OpenRouterChatError::InvalidBaseUrl);
        assert!(failure.billing_segments.is_empty());
        assert!(provider.transport.requests.borrow().is_empty());
    }

    #[test]
    fn scheduled_web_search_records_exact_firecrawl_usage_and_continues_the_tool_loop() {
        let transport = Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::from([
                HttpResponse {
                    status_code: 200,
                    body: json!({
                        "id": "generation-tool",
                        "model": "resolved/model",
                        "choices": [{
                            "message": {
                                "content": null,
                                "tool_calls": [{
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": "{\"query\":\"synthetic query\"}"
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": {"cost": 0.0001}
                    })
                    .to_string(),
                    headers: BTreeMap::new(),
                },
                HttpResponse {
                    status_code: 200,
                    body: json!({
                        "id": "generation-final",
                        "model": "resolved/model",
                        "choices": [{
                            "message": {"content": "final answer"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"cost": 0.0002}
                    })
                    .to_string(),
                    headers: BTreeMap::new(),
                },
            ])),
        };
        let mut provider = OpenRouterTaskProvider::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_web_search(Box::new(Search));

        let reply = provider.complete(
            &[TaskPromptMessage {
                role: "user",
                content: "search".to_owned(),
            }],
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };

        assert_eq!(reply.text, "final answer");
        assert_eq!(reply.billing_segments.len(), 3);
        assert_eq!(reply.billing_segments[1]["source"], "firecrawl");
        assert_eq!(
            reply.billing_segments[1]["metadata"]["firecrawl_credits_used"],
            2
        );
        let requests = provider.transport.requests.borrow();
        assert_eq!(requests.len(), 2);
        let followup = serde_json::from_str::<Value>(&requests[1].body);
        let Ok(followup) = followup else { panic!() };
        assert_eq!(followup["messages"][2]["tool_calls"][0]["id"], "call-1");
        assert_eq!(followup["messages"][3]["tool_call_id"], "call-1");
    }

    #[test]
    fn scheduled_tool_loop_returns_incurred_usage_when_a_later_round_fails() {
        let transport = Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::from([
                HttpResponse {
                    status_code: 200,
                    body: json!({
                        "id": "generation-tool",
                        "model": "resolved/model",
                        "choices": [{
                            "message": {
                                "content": null,
                                "tool_calls": [{
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": "{\"query\":\"synthetic query\"}"
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": {"cost": 0.0001}
                    })
                    .to_string(),
                    headers: BTreeMap::new(),
                },
                HttpResponse {
                    status_code: 503,
                    body: json!({"error": {"message": "synthetic unavailable"}}).to_string(),
                    headers: BTreeMap::new(),
                },
            ])),
        };
        let mut provider = OpenRouterTaskProvider::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_web_search(Box::new(Search));

        let failure = provider
            .complete(
                &[TaskPromptMessage {
                    role: "user",
                    content: "search".to_owned(),
                }],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .err();
        let Some(failure) = failure else { panic!() };

        assert_eq!(failure.billing_segments.len(), 2);
        assert_eq!(failure.billing_segments[0]["source"], "openrouter");
        assert_eq!(failure.billing_segments[1]["source"], "firecrawl");
    }

    type CapturedCharge = (i64, i32, String, String, Map<String, Value>);
    type CapturedSettlement = (i64, String, i64, Map<String, Value>);
    type CapturedExtension = (i64, TaskPayer, i64, String, String, Map<String, Value>);

    #[derive(Default)]
    struct Store {
        /// Name of the store operation that fails, if any.
        fail_on: Option<&'static str>,
        charge_result: RefCell<Option<TaskCharge>>,
        charges: RefCell<Vec<CapturedCharge>>,
        segments: RefCell<Vec<Value>>,
        settlements: RefCell<Vec<CapturedSettlement>>,
        extensions: RefCell<Vec<CapturedExtension>>,
    }

    impl TaskCreditStore for Store {
        type Error = &'static str;

        fn charge(
            &mut self,
            user_id: i64,
            _payer: &TaskPayer,
            amount: i32,
            metadata: &Map<String, Value>,
            (idempotency_key, operation_id): (&str, &str),
        ) -> Result<TaskCharge, Self::Error> {
            if self.fail_on == Some("charge") {
                return Err("synthetic charge failure");
            }
            self.charges.borrow_mut().push((
                user_id,
                amount,
                idempotency_key.to_owned(),
                operation_id.to_owned(),
                metadata.clone(),
            ));
            Ok(self
                .charge_result
                .borrow_mut()
                .take()
                .unwrap_or(TaskCharge {
                    ok: true,
                    reason: None,
                    user_balance: 900,
                    chat_balance: 0,
                    hourly_limit: None,
                }))
        }

        fn extend(
            &mut self,
            user_id: i64,
            payer: &TaskPayer,
            amount: i64,
            metadata: &Map<String, Value>,
            (reservation_id, operation_id): (&str, &str),
        ) -> Result<ReserveDecision, Self::Error> {
            if self.fail_on == Some("extend") {
                return Err("synthetic extend failure");
            }
            self.extensions.borrow_mut().push((
                user_id,
                *payer,
                amount,
                reservation_id.to_owned(),
                operation_id.to_owned(),
                metadata.clone(),
            ));
            Ok(ReserveDecision {
                authorized: true,
                user_balance: 900,
                chat_balance: 0,
                source: None,
                denial: None,
            })
        }

        fn record_segment(
            &mut self,
            _user_id: i64,
            _chat_id: Option<i64>,
            metadata: &Value,
        ) -> Result<bool, Self::Error> {
            if self.fail_on == Some("record") {
                return Err("synthetic record failure");
            }
            self.segments.borrow_mut().push(metadata.clone());
            Ok(true)
        }

        fn list_segments(
            &mut self,
            _user_id: i64,
            operation_id: &str,
        ) -> Result<Vec<Value>, Self::Error> {
            if self.fail_on == Some("list") {
                return Err("synthetic list failure");
            }
            Ok(self
                .segments
                .borrow()
                .iter()
                .filter(|metadata| metadata["operation_id"] == operation_id)
                .filter_map(|metadata| metadata.get("segment").cloned())
                .collect())
        }

        fn settle_once(
            &mut self,
            user_id: i64,
            _chat_id: Option<i64>,
            operation_id: &str,
            actual_credit_units: i64,
            metadata: &Map<String, Value>,
        ) -> Result<bool, Self::Error> {
            if self.fail_on == Some("settle") {
                return Err("synthetic settle failure");
            }
            self.settlements.borrow_mut().push((
                user_id,
                operation_id.to_owned(),
                actual_credit_units,
                metadata.clone(),
            ));
            Ok(true)
        }
    }

    #[test]
    fn billing_uses_stable_personal_reservation_and_persists_segments_before_settlement() {
        let mut billing =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214");
        let prompt = [TaskPromptMessage {
            role: "user",
            content: "synthetic prompt".to_owned(),
        }];
        assert_eq!(
            billing.reserve(&task("es"), "task123:1000", &prompt, ChatModel::Standard),
            Ok(TaskReserveOutcome::Authorized)
        );
        let charge = billing.store.charges.borrow()[0].clone();
        assert_eq!(charge.0, 42);
        assert!(charge.1 > 0);
        assert_eq!(charge.2, "task:task123:1000:reserve");
        assert_eq!(charge.3, "task:task123:1000");
        assert_eq!(charge.4["task_id"], "task123");

        let segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 5_000,
                "cost": "0.001"
            },
            "source": "openrouter",
            "metadata": {
                "provider": "openrouter",
                "provider_generation_id": "generation-1"
            }
        });
        let settled = billing.settle(&task("es"), "task123:1000", &[segment], "task_success");
        assert_eq!(settled, Ok(()));
        assert_eq!(
            billing.store.segments.borrow()[0]["segment_id"],
            "openrouter:generation-1"
        );
        let settlement = &billing.store.settlements.borrow()[0];
        assert_eq!(settlement.0, 42);
        assert_eq!(settlement.1, "task:task123:1000");
        assert!(settlement.2 > 0);
        assert_eq!(settlement.3["reason"], "task_success");
        assert_eq!(settlement.3["pricing_complete"], true);
        assert_eq!(settlement.3["billing_segments"][0]["kind"], "chat");
    }

    #[test]
    fn task_settlement_includes_usage_persisted_by_an_earlier_attempt() {
        let earlier_segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {"cost": "0.001"},
            "source": "openrouter",
            "metadata": {
                "provider": "openrouter",
                "provider_generation_id": "generation-earlier"
            }
        });
        let current_segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {"cost": "0.002"},
            "source": "openrouter",
            "metadata": {
                "provider": "openrouter",
                "provider_generation_id": "generation-current"
            }
        });
        let store = Store {
            segments: RefCell::new(vec![json!({
                "operation_id": "task:task123:1000",
                "segment_id": "openrouter:generation-earlier",
                "segment": earlier_segment,
            })]),
            ..Store::default()
        };
        let mut billing = PostgresTaskBilling::new(store, "deepseek/deepseek-v4.1-flash-1214");

        let settled = billing.settle(
            &task("en"),
            "task123:1000",
            &[current_segment],
            "task_success",
        );
        assert_eq!(settled, Ok(()));

        let settlements = billing.store.settlements.borrow();
        let settlement = &settlements[0];
        assert_eq!(
            settlement.3["billing_segments"].as_array().map(Vec::len),
            Some(2)
        );
        assert_eq!(settlement.2, 60);
    }

    #[test]
    fn task_refund_charges_usage_persisted_by_an_earlier_attempt() {
        let earlier_segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {"cost": "0.001"},
            "source": "openrouter",
            "metadata": {
                "provider": "openrouter",
                "provider_generation_id": "generation-earlier"
            }
        });
        let store = Store {
            segments: RefCell::new(vec![json!({
                "operation_id": "task:task123:1000",
                "segment_id": "openrouter:generation-earlier",
                "segment": earlier_segment,
            })]),
            ..Store::default()
        };
        let mut billing = PostgresTaskBilling::new(store, "deepseek/deepseek-v4.1-flash-1214");

        let refunded = billing.refund(&task("en"), "task123:1000", "task_error");
        assert_eq!(refunded, Ok(()));

        let settlements = billing.store.settlements.borrow();
        let settlement = &settlements[0];
        assert_eq!(settlement.2, 20);
        assert_eq!(
            settlement.3["billing_segments"].as_array().map(Vec::len),
            Some(1)
        );
        assert_eq!(settlement.3["pricing_complete"], true);
    }

    #[test]
    fn task_keeps_reservation_open_until_provider_cost_is_reconciled() {
        let segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "source": "openrouter",
            "metadata": {
                "provider": "openrouter",
                "provider_generation_id": "generation-pending",
                "provider_usage_pending": true
            }
        });
        let mut billing =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214");

        let settled = billing.settle(&task("en"), "task123:1000", &[segment], "task_success");
        assert_eq!(settled, Ok(()));

        assert_eq!(billing.store.segments.borrow().len(), 1);
        assert!(billing.store.settlements.borrow().is_empty());
    }

    #[test]
    fn task_reserve_adds_firecrawl_capacity_only_when_search_is_enabled() {
        let prompt = [TaskPromptMessage {
            role: "user",
            content: "synthetic prompt".to_owned(),
        }];
        let mut without_search =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214");
        let reserved =
            without_search.reserve(&task("en"), "without-search", &prompt, ChatModel::Standard);
        assert_eq!(reserved, Ok(TaskReserveOutcome::Authorized));
        let without_search_amount = without_search.store.charges.borrow()[0].1;

        let mut with_search =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214")
                .with_web_search(true);
        let reserved =
            with_search.reserve(&task("en"), "with-search", &prompt, ChatModel::Standard);
        assert_eq!(reserved, Ok(TaskReserveOutcome::Authorized));
        let with_search_amount = with_search.store.charges.borrow()[0].1;

        assert!(with_search_amount > without_search_amount);
    }

    struct FixedPayer(TaskPayer);

    impl crate::task_payer::TaskPayerPolicy for FixedPayer {
        fn payer(&mut self, _chat_id: &str, _user_id: i64) -> Result<TaskPayer, String> {
            Ok(self.0)
        }
    }

    fn short_store(hourly_limit: Option<i64>) -> Store {
        Store {
            charge_result: RefCell::new(Some(TaskCharge {
                ok: false,
                reason: None,
                user_balance: 123,
                chat_balance: 456,
                hourly_limit,
            })),
            ..Store::default()
        }
    }

    fn assert_denied_in(
        locale: &str,
        payer: TaskPayer,
        hourly_limit: Option<i64>,
        needles: &[&str],
    ) {
        let mut billing = PostgresTaskBilling::new(
            short_store(hourly_limit),
            "deepseek/deepseek-v4.1-flash-1214",
        )
        .with_payer_policy(Box::new(FixedPayer(payer)));
        assert!(
            matches!(billing.reserve(&task(locale), "task123:1000", &[], ChatModel::Standard), Ok(TaskReserveOutcome::Denied { message }) if needles.iter().all(|needle|message.contains(needle)))
        );
    }

    #[test]
    fn english_group_task_denials_use_the_english_messages() {
        let group = TaskPayer {
            group_chat_id: Some(-100_123),
            group_pays: true,
            hourly_limit: 3,
            group_pays_first: false,
        };
        assert_denied_in("en", group, None, &["Neither your personal credits"]);
        assert_denied_in(
            "en",
            TaskPayer {
                group_pays: false,
                ..group
            },
            None,
            &["Tasks on group credits"],
        );
    }

    #[test]
    fn group_task_denials_name_the_setting_both_balances_or_the_hourly_limit() {
        let group = |group_pays| TaskPayer {
            group_chat_id: Some(-100_123),
            group_pays,
            hourly_limit: 3,
            group_pays_first: false,
        };
        assert_denied_in(
            "es",
            group(false),
            None,
            &["Tareas con créditos del grupo", "hay 4.56"],
        );
        assert_denied_in("es", group(true), None, &["el grupo tiene 4.56"]);
        assert_denied_in("es", group(true), Some(3), &["3 mensajes por hora"]);
        assert_denied_in("es", TaskPayer::PERSONAL, None, &["Saldo: 1.23"]);
    }

    #[test]
    fn a_failing_payer_policy_is_a_store_error() {
        struct Broken;
        impl crate::task_payer::TaskPayerPolicy for Broken {
            fn payer(&mut self, _chat_id: &str, _user_id: i64) -> Result<TaskPayer, String> {
                Err("settings unavailable".to_owned())
            }
        }
        let mut billing =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214")
                .with_payer_policy(Box::new(Broken));
        assert!(matches!(
            billing.reserve(&task("es"), "task123:1000", &[], ChatModel::Standard),
            Err(NativeTaskBillingError::Store(_))
        ));
    }

    #[test]
    fn billing_distinguishes_denial_from_a_durably_finished_execution() {
        let denied_store = Store {
            charge_result: RefCell::new(Some(TaskCharge {
                ok: false,
                reason: None,
                user_balance: 123,
                chat_balance: 0,
                hourly_limit: None,
            })),
            ..Store::default()
        };
        let mut denied =
            PostgresTaskBilling::new(denied_store, "deepseek/deepseek-v4.1-flash-1214");
        let outcome = denied.reserve(&task("en"), "task123:1000", &[], ChatModel::Standard);
        let Ok(outcome) = outcome else { panic!() };
        assert!(
            matches!(outcome, TaskReserveOutcome::Denied { message } if message.contains("Balance: 1.23"))
        );

        let settled_store = Store {
            charge_result: RefCell::new(Some(TaskCharge {
                ok: false,
                reason: Some("operation_settled".to_owned()),
                user_balance: 123,
                chat_balance: 0,
                hourly_limit: None,
            })),
            ..Store::default()
        };
        let mut settled =
            PostgresTaskBilling::new(settled_store, "deepseek/deepseek-v4.1-flash-1214");
        assert_eq!(
            settled.reserve(&task("es"), "task123:1000", &[], ChatModel::Standard),
            Ok(TaskReserveOutcome::AlreadySettled)
        );
    }

    #[test]
    fn refund_is_an_exactly_once_zero_cost_settlement() {
        let mut billing =
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214");
        let refunded = billing.refund(&task("es"), "task123:1000", "task_error");
        assert_eq!(refunded, Ok(()));
        let settlement = &billing.store.settlements.borrow()[0];
        assert_eq!(settlement.2, 0);
        assert_eq!(settlement.3["reason"], "task_error");
    }

    /// Records actions; the flag makes every delivery fail.
    #[derive(Default)]
    struct Sink(Vec<TelegramAction>, bool);

    impl ActionSink for Sink {
        type Error = &'static str;

        fn execute(&mut self, action: TelegramAction) -> Result<ActionReceipt, Self::Error> {
            if self.1 {
                return Err("synthetic delivery failure");
            }
            self.0.push(action);
            Ok(ActionReceipt { message_id: None })
        }
    }

    #[test]
    fn task_messenger_uses_the_typed_telegram_action_boundary() {
        let mut messenger = ActionTaskMessenger::new(Sink::default());
        assert_eq!(messenger.send("-100123", "synthetic message"), Ok(()));
        assert!(matches!(
            &messenger.sink.0[0],
            TelegramAction::SendMessage(message)
                if message.chat_id.0 == -100123 && message.text == "synthetic message"
        ));
        assert!(messenger.send("not-a-chat", "ignored").is_err());
        assert_eq!(messenger.sink.0.len(), 1);
    }

    #[test]
    fn reservation_pricing_without_a_catalog_rejects_unknown_models() {
        assert_eq!(
            reservation_pricing_for_model("synthetic/unpriced", None),
            Err("OpenRouter pricing is unavailable for synthetic/unpriced".to_owned())
        );
    }

    #[test]
    fn spanish_task_tool_calls_are_validated_limited_and_answered_without_search() {
        let call = |id: &str, name: &str, arguments: Value| {
            json!({
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()}
            })
        };
        let transport = Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::from([
                HttpResponse {
                    status_code: 200,
                    body: json!({
                        "id": "generation-tools",
                        "model": "resolved/model",
                        "choices": [{
                            "message": {
                                "content": null,
                                "tool_calls": [
                                    call("call-invalid", "web_search", json!("not an object")),
                                    call("call-1", "web_search", json!({"query": "uno"})),
                                    call("call-2", "web_search", json!({"query": "dos"})),
                                    call("call-3", "web_search", json!({"query": "tres"})),
                                    call("call-4", "web_search", json!({"query": "cuatro"})),
                                    call("call-other", "synthetic_tool", json!({})),
                                ]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": {"cost": 0.0001}
                    })
                    .to_string(),
                    headers: BTreeMap::new(),
                },
                HttpResponse {
                    status_code: 200,
                    body: json!({
                        "id": "generation-final",
                        "model": "resolved/model",
                        "choices": [{
                            "message": {"content": "respuesta final"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"cost": 0.0002}
                    })
                    .to_string(),
                    headers: BTreeMap::new(),
                },
            ])),
        };
        let mut provider = OpenRouterTaskProvider::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        );

        let reply = provider.complete(
            &[TaskPromptMessage {
                role: "user",
                content: "buscá".to_owned(),
            }],
            &task("es"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };

        assert_eq!(reply.text, "respuesta final");
        // Only the two model rounds are billable: no search ever ran.
        assert_eq!(reply.billing_segments.len(), 2);
        let requests = provider.transport.requests.borrow();
        assert_eq!(requests.len(), 2);
        let followup = serde_json::from_str::<Value>(&requests[1].body);
        let Ok(followup) = followup else { panic!() };
        assert!(
            followup["messages"][0]["content"]
                .as_str()
                .is_some_and(|content| content.contains("EJECUTANDO TAREA PROGRAMADA:"))
        );
        let assistant_calls = followup["messages"][2]["tool_calls"]
            .as_array()
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| call["id"].as_str().unwrap_or_default().to_owned())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        assert_eq!(
            assistant_calls,
            [
                "call-invalid",
                "call-1",
                "call-2",
                "call-3",
                "call-4",
                "call-other"
            ]
        );
        let invalid =
            crate::chat_tool_loop::invalid_arguments_output("web_search", "expected an object");
        let unavailable = crate::chat_tool_loop::unavailable_tool_output("synthetic_tool");
        let tool_results = (3..9)
            .map(|index| {
                (
                    followup["messages"][index]["tool_call_id"]
                        .as_str()
                        .unwrap_or_default(),
                    followup["messages"][index]["content"]
                        .as_str()
                        .unwrap_or_default(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            tool_results,
            [
                ("call-invalid", invalid.as_str()),
                ("call-1", "web_search is unavailable"),
                ("call-2", "web_search is unavailable"),
                ("call-3", "web_search is unavailable"),
                ("call-4", "web_search usage limit reached"),
                ("call-other", unavailable.as_str()),
            ]
        );
        assert!(followup["messages"].get(9).is_none());
    }

    /// Use the real registry and argument schemas with a recording backend.
    struct SharedTools;

    impl crate::native_tools::NativeToolBackend for SharedTools {
        fn is_available(&self, tool: super::NativeTool) -> bool {
            matches!(tool.name(), "polymarket" | "send_media" | "generate_image")
        }

        fn execute(
            &mut self,
            tool: super::NativeTool,
            arguments: &Value,
            tool_call_id: &str,
        ) -> ToolExecutionResult {
            let name = tool.name();
            ToolExecutionResult {
                output: format!("{name} {arguments} {tool_call_id}"),
                failure_fallback: None,
                billing_segment: Some(json!({"kind": "synthetic_tool"})),
                diagnostics: Vec::new(),
            }
        }
    }

    struct Factory {
        tools: Result<(), String>,
        acted: Result<bool, String>,
        mark: Result<(), String>,
        marks: Arc<std::sync::Mutex<Vec<String>>>,
        /// The model each run's tools were built for.
        models: Arc<std::sync::Mutex<Vec<ChatModel>>>,
    }

    impl Factory {
        fn new(tools: Result<(), String>) -> Self {
            Self {
                tools,
                acted: Ok(false),
                mark: Ok(()),
                marks: Arc::default(),
                models: Arc::default(),
            }
        }
    }

    impl super::TaskToolFactory for Factory {
        fn create(
            &mut self,
            _task: &ScheduledTask,
            models: ChatModels,
            _execution_id: &str,
        ) -> Result<Box<dyn crate::chat_tool_loop::NativeToolRuntime>, String> {
            let _pushed = self
                .models
                .lock()
                .map(|mut recorded| recorded.push(models.chat));
            self.tools.clone()?;
            Ok(Box::new(
                crate::native_tools::NativeToolRegistry::new(SharedTools, Locale::En)
                    .with_image_model(Some(models.images.resolve(models.chat))),
            ))
        }

        fn acted(&mut self, _execution_id: &str) -> Result<bool, String> {
            self.acted.clone()
        }

        fn mark_acted(&mut self, execution_id: &str) -> Result<(), String> {
            self.mark.clone()?;
            let _pushed = self
                .marks
                .lock()
                .map(|mut marks| marks.push(execution_id.to_owned()));
            Ok(())
        }
    }

    fn completion(message: Value) -> HttpResponse {
        HttpResponse {
            status_code: 200,
            body: json!({
                "id": "generation",
                "model": "resolved/model",
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"cost": 0.0001}
            })
            .to_string(),
            headers: BTreeMap::new(),
        }
    }

    /// One tool-call round, then a final answer.
    fn tool_round_transport(calls: &[(&str, &str)]) -> Transport {
        let calls = calls
            .iter()
            .map(|(id, name)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": "{\"query\":\"brasil\"}"}
                })
            })
            .collect::<Vec<_>>();
        Transport {
            requests: RefCell::new(Vec::new()),
            responses: RefCell::new(VecDeque::from([
                completion(json!({"content": null, "tool_calls": calls})),
                completion(json!({"content": "lula 99%"})),
            ])),
        }
    }

    fn tool_names(body: &Value) -> Vec<String> {
        body["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|tool| tool["function"]["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool_results(body: &Value) -> Vec<(String, String)> {
        body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|message| message["role"] == "tool")
            .map(|message| {
                (
                    message["tool_call_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    message["content"].as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect()
    }

    #[test]
    fn recurring_tasks_use_shared_chat_tools_and_can_finish_themselves() {
        let mut provider = OpenRouterTaskProvider::new(
            tool_round_transport(&[
                ("call-market", "polymarket"),
                ("call-finish", "finish_task"),
                ("call-set", "task_set"),
            ]),
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_tools(Box::new(Factory::new(Ok(()))));
        let mut recurring = task("es");
        recurring.schedule = TaskSchedule::IntervalSeconds { seconds: 300 };
        let prompt = [TaskPromptMessage {
            role: "user",
            content: "reportá polymarket hasta que haya resultado".to_owned(),
        }];
        let reply = provider.complete(
            &prompt,
            &recurring,
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert_eq!(reply.text, "lula 99%");
        assert!(reply.finish);
        // Two model rounds plus whatever the shared tool billed.
        assert_eq!(reply.billing_segments.len(), 3);
        assert_eq!(reply.billing_segments[1], json!({"kind": "synthetic_tool"}));

        let requests = provider.transport.requests.borrow();
        let first = serde_json::from_str::<Value>(&requests[0].body).unwrap_or_default();
        assert_eq!(
            tool_names(&first),
            [
                "create_poll",
                "polymarket",
                "send_media",
                "generate_image",
                "finish_task"
            ]
        );
        assert!(!reply.acted);
        let second = serde_json::from_str::<Value>(&requests[1].body).unwrap_or_default();
        assert_eq!(
            tool_results(&second),
            [
                (
                    "call-market".to_owned(),
                    "polymarket {\"query\":\"brasil\"} call-market".to_owned()
                ),
                (
                    "call-finish".to_owned(),
                    "Listo: esta es la última vez que corre la tarea. Escribí el mensaje final ahora"
                        .to_owned()
                ),
                (
                    "call-set".to_owned(),
                    crate::chat_tool_loop::unavailable_tool_output("task_set")
                ),
            ]
        );
    }

    #[test]
    fn one_time_tasks_cannot_finish_and_run_without_tools_that_failed_to_build() {
        let mut provider = OpenRouterTaskProvider::new(
            tool_round_transport(&[
                ("call-finish", "finish_task"),
                ("call-market", "polymarket"),
            ]),
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_tools(Box::new(Factory::new(Err("redis down".to_owned()))));
        let prompt = [TaskPromptMessage {
            role: "user",
            content: "do it".to_owned(),
        }];
        let reply = provider.complete(
            &prompt,
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert!(!reply.finish);
        let requests = provider.transport.requests.borrow();
        let first = serde_json::from_str::<Value>(&requests[0].body).unwrap_or_default();
        assert_eq!(tool_names(&first), ["create_poll"]);
        let second = serde_json::from_str::<Value>(&requests[1].body).unwrap_or_default();
        assert_eq!(
            tool_results(&second),
            [
                (
                    "call-finish".to_owned(),
                    crate::chat_tool_loop::unavailable_tool_output("finish_task")
                ),
                (
                    "call-market".to_owned(),
                    crate::chat_tool_loop::unavailable_tool_output("polymarket")
                ),
            ]
        );
        assert_eq!(
            super::finish_task_output(Locale::En),
            "Done: this is the task's last run. Write the final message now"
        );
        assert!(
            !crate::native_tools::NativeToolRegistry::new(SharedTools, Locale::En)
                .contains("task_set")
        );
    }

    fn acting_provider(factory: Factory) -> OpenRouterTaskProvider<Transport> {
        OpenRouterTaskProvider::new(
            tool_round_transport(&[
                ("call-media", "send_media"),
                ("call-market", "polymarket"),
                ("call-again", "send_media"),
            ]),
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "deepseek/deepseek-v4.1-flash-1214",
            "synthetic persona",
        )
        .with_tools(Box::new(factory))
    }

    fn prompt() -> [TaskPromptMessage; 1] {
        [TaskPromptMessage {
            role: "user",
            content: "mandá una foto".to_owned(),
        }]
    }

    #[test]
    fn scheduled_image_arguments_are_checked_before_recording_an_action() {
        for (arguments, error) in [
            (
                json!({"prompt":"cube","model":["anime"]}),
                Some("'model' must be"),
            ),
            (
                json!({"prompt":"cube","model":"flux"}),
                Some("'model' must be"),
            ),
            (
                json!({"prompt":" ","model":"chroma"}),
                Some("provide a picture description"),
            ),
            (
                json!({"prompt":"cube","caption":"x".repeat(1025)}),
                Some("the caption can have at most 1024 characters"),
            ),
            (
                json!({"prompt":"x".repeat(1501),"model":"anime"}),
                Some("wai-Illustrious can have at most 1500"),
            ),
            (
                json!({"prompt":"x".repeat(1501),"model":"chroma","edit_photo":true}),
                Some("qwen-edit-uncensored can have at most 1500"),
            ),
            (
                json!({"prompt":"x".repeat(7501),"model":"chroma"}),
                Some("chroma can have at most 7500"),
            ),
            (json!({"prompt":"x".repeat(7500),"model":"Chroma"}), None),
        ] {
            let valid = error.is_none();
            let factory = Factory::new(Ok(()));
            let marks = Arc::clone(&factory.marks);
            let mut provider = acting_provider(factory).with_uncensored_model(&venice_options());
            provider.transport.responses.replace(VecDeque::from([
                completion(json!({"content": null, "tool_calls": [{
                    "id": "call-image", "type": "function",
                    "function": {"name": "generate_image", "arguments": arguments.to_string()}
                }]})),
                completion(json!({"content": " "})),
            ]));
            let reply = provider
                .complete(
                    &prompt(),
                    &task("en"),
                    "task123:1000",
                    ChatModels::from_chat(ChatModel::Uncensored),
                )
                .expect("scheduled image");
            assert!(reply.text.trim().is_empty());
            assert_eq!(reply.acted, valid, "{error:?}");
            assert_eq!(marks.lock().expect("marks").len(), usize::from(valid));
            assert_eq!(reply.billing_segments.len(), 2 + usize::from(valid));
            let requests = provider.transport.requests.borrow();
            let second = serde_json::from_str::<Value>(&requests[1].body).expect("second request");
            let results = tool_results(&second);
            assert_eq!(results[0].0, "call-image");
            if let Some(message) = error {
                assert!(results[0].1.contains(message), "{}", results[0].1);
            } else {
                assert!(results[0].1.contains(r#""model":"chroma""#));
            }
        }
    }

    #[test]
    fn a_run_records_that_it_acts_once_before_its_first_tool_that_acts() {
        let factory = Factory::new(Ok(()));
        let marks = Arc::clone(&factory.marks);
        let mut provider = acting_provider(factory);
        let reply = provider.complete(
            &prompt(),
            &task("es"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert!(reply.acted);
        assert_eq!(
            marks.lock().map(|marks| marks.clone()).unwrap_or_default(),
            ["task123:1000"]
        );
        let requests = provider.transport.requests.borrow();
        let second = serde_json::from_str::<Value>(&requests[1].body).unwrap_or_default();
        assert_eq!(
            tool_results(&second)
                .into_iter()
                .map(|(id, _output)| id)
                .collect::<Vec<_>>(),
            ["call-media", "call-market", "call-again"]
        );
        assert_eq!(
            tool_results(&second)[2].1,
            "send_media {\"query\":\"brasil\"} call-again"
        );
    }

    #[test]
    fn a_retried_run_that_already_acted_only_reads() {
        for (acted, locale, note) in [
            (
                Ok(true),
                "en",
                "An earlier attempt of this run already sent its files or changed tasks, and that is in the chat. Do not repeat it: write only the text.",
            ),
            // A failed check counts as a retry.
            (
                Err("redis down".to_owned()),
                "es",
                "Un intento anterior de esta tarea ya mandó sus archivos o cambió tareas, y eso ya está en el chat. No lo repitas: escribí solo el texto.",
            ),
        ] {
            let factory = Factory {
                acted,
                ..Factory::new(Ok(()))
            };
            let marks = Arc::clone(&factory.marks);
            let mut provider = acting_provider(factory);
            let reply = provider.complete(
                &prompt(),
                &task(locale),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            );
            let Ok(reply) = reply else { panic!() };
            assert!(!reply.acted);
            assert!(marks.lock().is_ok_and(|marks| marks.is_empty()));
            let requests = provider.transport.requests.borrow();
            let first = serde_json::from_str::<Value>(&requests[0].body).unwrap_or_default();
            assert_eq!(tool_names(&first), ["create_poll", "polymarket"]);
            assert_eq!(first["messages"][2]["role"], "system");
            assert_eq!(first["messages"][2]["content"], note);
            let second = serde_json::from_str::<Value>(&requests[1].body).unwrap_or_default();
            assert_eq!(
                tool_results(&second)[0].1,
                crate::chat_tool_loop::unavailable_tool_output("send_media")
            );
        }
    }

    #[test]
    fn a_tool_that_acts_does_not_run_when_the_run_cannot_record_it() {
        let factory = Factory {
            mark: Err("redis down".to_owned()),
            ..Factory::new(Ok(()))
        };
        let mut provider = acting_provider(factory);
        let reply = provider.complete(
            &prompt(),
            &task("en"),
            "task123:1000",
            ChatModels::from_chat(ChatModel::Standard),
        );
        let Ok(reply) = reply else { panic!() };
        assert!(!reply.acted);
        let requests = provider.transport.requests.borrow();
        let second = serde_json::from_str::<Value>(&requests[1].body).unwrap_or_default();
        let failed = crate::tool_output::failed(Locale::En, "send_media");
        assert_eq!(
            tool_results(&second),
            [
                ("call-media".to_owned(), failed.clone()),
                (
                    "call-market".to_owned(),
                    "polymarket {\"query\":\"brasil\"} call-market".to_owned()
                ),
                ("call-again".to_owned(), failed),
            ]
        );
    }

    #[test]
    fn task_tools_hold_credits_under_the_run_and_its_payer() {
        let billing: super::SharedTaskBilling<Store> = Arc::new(std::sync::Mutex::new(
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214"),
        ));
        let task = task("es");
        let mut shared = Arc::clone(&billing);
        assert_eq!(
            shared.reserve(&task, "task123:1000", &[], ChatModel::Standard),
            Ok(TaskReserveOutcome::Authorized)
        );
        let mut credits = super::TaskCredits::new(Arc::clone(&billing), &task, "task123:1000");
        assert!(
            credits
                .hold("image_generation", 1_000)
                .is_ok_and(|decision| decision.authorized)
        );
        assert!(credits.hold("image_generation", 8_000).is_ok());
        let extensions = billing
            .lock()
            .map(|billing| billing.store.extensions.borrow().clone())
            .unwrap_or_default();
        assert_eq!(extensions.len(), 2);
        let (user_id, payer, amount, reservation, operation, metadata) = &extensions[0];
        assert_eq!(
            (*user_id, *payer, *amount),
            (42, TaskPayer::PERSONAL, 1_000)
        );
        assert_eq!(reservation, "task:task123:1000:image_generation:1");
        assert_eq!(operation, "task:task123:1000");
        assert_eq!(metadata["usage_tag"], "image_generation");
        assert_eq!(metadata["task_id"], "task123");
        assert_eq!(extensions[1].3, "task:task123:1000:image_generation:2");

        // Once the run settles, nothing more is held for it.
        assert_eq!(
            shared.settle(&task, "task123:1000", &[], "task_success"),
            Ok(())
        );
        assert_eq!(
            credits.hold("image_generation", 1_000),
            Err("scheduled-task run holds no credits".to_owned())
        );
        assert_eq!(shared.refund(&task, "task123:1000", "task_error"), Ok(()));

        let mut orphan = task.clone();
        orphan.user_id = None;
        assert_eq!(
            super::TaskCredits::new(Arc::clone(&billing), &orphan, "task123:1000")
                .hold("image_generation", 1),
            Err("scheduled task has no billable user".to_owned())
        );

        let failing: super::SharedTaskBilling<Store> =
            Arc::new(std::sync::Mutex::new(PostgresTaskBilling::new(
                Store {
                    fail_on: Some("extend"),
                    ..Store::default()
                },
                "deepseek/deepseek-v4.1-flash-1214",
            )));
        let mut shared = Arc::clone(&failing);
        assert!(
            shared
                .reserve(&task, "task123:2000", &[], ChatModel::Standard)
                .is_ok()
        );
        assert_eq!(
            super::TaskCredits::new(failing, &task, "task123:2000").hold("image_generation", 1),
            Err("scheduled-task credit storage failed: synthetic extend failure".to_owned())
        );
    }

    #[test]
    fn a_poisoned_task_billing_lock_fails_every_call() {
        let billing: super::SharedTaskBilling<Store> = Arc::new(std::sync::Mutex::new(
            PostgresTaskBilling::new(Store::default(), "deepseek/deepseek-v4.1-flash-1214"),
        ));
        let holder = Arc::clone(&billing);
        let poisoned = std::thread::spawn(move || {
            let _guard = holder.lock();
            panic!("synthetic panic while holding the billing lock");
        })
        .join();
        assert!(poisoned.is_err());
        let task = task("en");
        let mut shared = Arc::clone(&billing);
        assert_eq!(
            shared.reserve(&task, "task123:1000", &[], ChatModel::Standard),
            Err(NativeTaskBillingError::Lock)
        );
        assert_eq!(
            shared.settle(&task, "task123:1000", &[], "task_success"),
            Err(NativeTaskBillingError::Lock)
        );
        assert_eq!(
            shared.refund(&task, "task123:1000", "task_error"),
            Err(NativeTaskBillingError::Lock)
        );
        assert_eq!(
            super::TaskCredits::new(billing, &task, "task123:1000").hold("image_generation", 1),
            Err("scheduled-task billing lock is poisoned".to_owned())
        );
    }

    #[test]
    fn spanish_credit_denials_use_the_localized_top_up_message() {
        let store = Store {
            charge_result: RefCell::new(Some(TaskCharge {
                ok: false,
                reason: None,
                user_balance: 123,
                chat_balance: 0,
                hourly_limit: None,
            })),
            ..Store::default()
        };
        let mut billing = PostgresTaskBilling::new(store, "deepseek/deepseek-v4.1-flash-1214");
        assert_eq!(
            billing.reserve(&task("es"), "task123:1000", &[], ChatModel::Standard),
            Ok(TaskReserveOutcome::Denied {
                message: "Te quedaste seco de créditos de IA, boludo. Saldo: 1.23\n\
                          Metele /topup si querés que siga laburando"
                    .to_owned()
            })
        );
    }

    #[test]
    fn task_messenger_reports_sink_delivery_failures() {
        let mut messenger = ActionTaskMessenger::new(Sink(Vec::new(), true));
        assert_eq!(
            messenger.send("-100123", "synthetic message"),
            Err("synthetic delivery failure".to_owned())
        );
        assert!(messenger.sink.0.is_empty());
    }

    #[test]
    fn task_billing_surfaces_store_and_pricing_failures() {
        let billing_for = |fail_on| {
            PostgresTaskBilling::new(
                Store {
                    fail_on: Some(fail_on),
                    ..Store::default()
                },
                "deepseek/deepseek-v4.1-flash-1214",
            )
        };
        let segment = json!({
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {"cost": "0.001"},
            "source": "openrouter",
            "metadata": {"provider": "openrouter", "provider_generation_id": "generation-1"}
        });
        assert_eq!(
            billing_for("charge").reserve(&task("en"), "task123:1000", &[], ChatModel::Standard),
            Err(NativeTaskBillingError::Store(
                "synthetic charge failure".to_owned()
            ))
        );
        assert_eq!(
            billing_for("record").settle(
                &task("en"),
                "task123:1000",
                std::slice::from_ref(&segment),
                "task_success"
            ),
            Err(NativeTaskBillingError::Store(
                "synthetic record failure".to_owned()
            ))
        );
        assert_eq!(
            billing_for("list").refund(&task("en"), "task123:1000", "task_error"),
            Err(NativeTaskBillingError::Store(
                "synthetic list failure".to_owned()
            ))
        );
        let mut settle_failure = billing_for("settle");
        assert_eq!(
            settle_failure.refund(&task("en"), "task123:1000", "task_error"),
            Err(NativeTaskBillingError::Store(
                "synthetic settle failure".to_owned()
            ))
        );
        assert!(settle_failure.store.settlements.borrow().is_empty());

        // A persisted segment that cannot be priced blocks the settlement.
        let unpriceable = Store {
            segments: RefCell::new(vec![json!({
                "operation_id": "task:task123:1000",
                "segment": "not a billing segment",
            })]),
            ..Store::default()
        };
        let mut billing =
            PostgresTaskBilling::new(unpriceable, "deepseek/deepseek-v4.1-flash-1214");
        assert!(matches!(
            billing.refund(&task("en"), "task123:1000", "task_error"),
            Err(NativeTaskBillingError::Pricing(_))
        ));
        assert!(billing.store.settlements.borrow().is_empty());
    }

    type CatalogServer = std::thread::JoinHandle<std::io::Result<()>>;

    /// Serves one catalog response to the pricing cache's first refresh.
    fn catalog_pricing(
        catalog: Value,
    ) -> std::io::Result<(Arc<OpenRouterPricingCache>, CatalogServer)> {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut stream, _) = listener.accept()?;
            let mut request = [0_u8; 8_192];
            let _ = stream.read(&mut request);
            let body = catalog.to_string();
            stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
        });
        let cache = OpenRouterPricingCache::new("synthetic-key", &format!("http://{address}"));
        let Ok(cache) = cache else { panic!() };
        Ok((Arc::new(cache), server))
    }

    #[test]
    fn catalog_pricing_rejects_absent_models_and_unrepresentable_prices()
    -> Result<(), Box<dyn std::error::Error>> {
        let served = catalog_pricing(json!({
            "data": [{
                "id": super::PRIMARY_CHAT_MODEL,
                "pricing": {"prompt": "1e20", "completion": "1e20"}
            }]
        }));
        let (pricing, server) = served?;

        assert_eq!(
            reservation_pricing_for_model("synthetic/absent", Some(&pricing)),
            Err("OpenRouter catalog has no pricing for synthetic/absent".to_owned())
        );
        let estimate = super::estimate_task_reserve_credit_units(
            "synthetic",
            "en",
            ChatModel::Standard,
            Some(&pricing),
        );
        assert!(
            matches!(&estimate, Err(error) if !error.is_empty()),
            "{estimate:?}"
        );
        let mut billing = PostgresTaskBilling::new(Store::default(), super::PRIMARY_CHAT_MODEL)
            .with_openrouter_pricing(Arc::clone(&pricing));
        assert!(matches!(
            billing.reserve(&task("en"), "task123:1000", &[], ChatModel::Standard),
            Err(NativeTaskBillingError::Estimate(_))
        ));
        assert!(billing.store.charges.borrow().is_empty());
        assert!(matches!(server.join(), Ok(Ok(()))));
        Ok(())
    }

    fn poll_completion(arguments: Value, content: Value) -> HttpResponse {
        HttpResponse {
            status_code: 200,
            body: json!({
                "id": "generation-poll", "model": "resolved/model",
                "choices": [{"message": {"content": content, "tool_calls": [{
                    "id": "poll-call", "type": "function", "function": {
                        "name": "create_poll", "arguments": arguments.to_string()
                    }
                }]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 34}
            })
            .to_string(),
            headers: BTreeMap::new(),
        }
    }

    #[test]
    fn scheduled_poll_tool_generates_a_validated_delivery_without_an_extra_model_round() {
        for locale in ["en", "es"] {
            let transport = Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(VecDeque::from([poll_completion(
                    json!({
                        "question": "  Found a wallet. What do you do?  ",
                        "options": [" Return it ", "Keep it"],
                        "anonymous": true, "multiple_answers": true
                    }),
                    json!("A fictional dilemma"),
                )])),
            };
            let mut provider = OpenRouterTaskProvider::new(
                transport,
                "synthetic-key",
                "https://synthetic.invalid/api/v1",
                "synthetic/model",
                "persona",
            );
            let reply = provider
                .complete(
                    &[],
                    &task(locale),
                    "task123:1000",
                    ChatModels::from_chat(ChatModel::Standard),
                )
                .expect("poll reply");
            assert_eq!(reply.text, "A fictional dilemma");
            assert_eq!(reply.billing_segments.len(), 1);
            assert_eq!(
                reply.poll,
                Some(PollRequest {
                    question: "Found a wallet. What do you do?".to_owned(),
                    options: vec!["Return it".to_owned(), "Keep it".to_owned()],
                    anonymous: true,
                    multiple_answers: true,
                })
            );
            let requests = provider.transport.requests.borrow();
            assert_eq!(requests.len(), 1);
            let body: Value = serde_json::from_str(&requests[0].body).expect("request JSON");
            assert_eq!(body["tools"][0]["function"]["name"], "create_poll");
            assert_eq!(body["tools"].as_array().expect("tools").len(), 1);
        }
    }

    #[test]
    fn invalid_scheduled_polls_return_validation_to_the_model_for_repair() {
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(VecDeque::from([
                    poll_completion(
                        json!({"question": "Q", "options": ["same", "SAME"]}),
                        json!("You find a wallet on the street."),
                    ),
                    poll_completion(
                        json!({"question": "Q", "options": ["Yes", "No"]}),
                        Value::Null,
                    ),
                ])),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
            "persona",
        );
        let reply = provider
            .complete(
                &[],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .expect("repaired poll");
        assert!(reply.text.is_empty());
        assert!(reply.poll.is_some());
        assert_eq!(reply.billing_segments.len(), 2);
        let requests = provider.transport.requests.borrow();
        let body: Value = serde_json::from_str(&requests[1].body).expect("request JSON");
        assert_eq!(
            body["messages"][1]["content"],
            "You find a wallet on the street."
        );
        assert_eq!(body["messages"][2]["content"], "some options are repeated");
        assert_eq!(body["messages"][2]["tool_call_id"], "poll-call");
    }

    fn text_completion(content: &str) -> HttpResponse {
        HttpResponse {
            status_code: 200,
            body: json!({
                "id": "generation-answer", "model": "resolved/model",
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 34}
            })
            .to_string(),
            headers: BTreeMap::new(),
        }
    }

    #[test]
    fn exhausted_poll_repairs_answer_in_text_with_all_incurred_usage() {
        let rounds = crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
        let mut responses = VecDeque::from(vec![
            poll_completion(
                json!({"question": "Q", "options": ["same", "SAME"]}),
                json!("An unfinished poll"),
            );
            rounds
        ]);
        responses.push_back(text_completion("Could not build a valid poll."));
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(responses),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
            "persona",
        );
        let reply = provider
            .complete(
                &[],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .expect("the answer round replies in text");
        assert_eq!(reply.text, "Could not build a valid poll.");
        assert!(reply.poll.is_none());
        assert_eq!(reply.billing_segments.len(), rounds + 1);
        assert_eq!(provider.transport.requests.borrow().len(), rounds + 1);
    }

    #[test]
    fn a_task_that_uses_every_tool_round_still_answers_without_tools() {
        let rounds = crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
        let tool_round = HttpResponse {
            status_code: 200,
            body: json!({
                "id": "generation-tools", "model": "resolved/model",
                "choices": [{"message": {"content": null, "tool_calls": [{
                    "id": "call-other", "type": "function",
                    "function": {"name": "synthetic_tool", "arguments": "{}"}
                }]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 34}
            })
            .to_string(),
            headers: BTreeMap::new(),
        };
        let mut responses = VecDeque::from(vec![tool_round; rounds]);
        responses.push_back(text_completion("Partial report"));
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(responses),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
            "persona",
        );
        let reply = provider
            .complete(
                &[],
                &task("es"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .expect("the answer round replies");
        assert_eq!(reply.text, "Partial report");
        assert_eq!(reply.billing_segments.len(), rounds + 1);
        let requests = provider.transport.requests.borrow();
        assert_eq!(requests.len(), rounds + 1);
        for request in &requests[..rounds] {
            let body: Value = serde_json::from_str(&request.body).expect("request JSON");
            assert!(body.get("tool_choice").is_none());
        }
        let last: Value = serde_json::from_str(&requests[rounds].body).expect("request JSON");
        assert_eq!(last["tool_choice"], "none");
        let messages = last["messages"].as_array().expect("messages");
        let instruction = messages.last().expect("answer instruction");
        assert_eq!(instruction["role"], "system");
        assert_eq!(
            instruction["content"],
            crate::chat_tool_loop::TOOL_LIMIT_ANSWER_PROMPT
        );
        assert!(!last["tools"].as_array().expect("tools").is_empty());
    }

    #[test]
    fn tool_calls_in_the_answer_round_are_not_run() {
        let rounds = crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(VecDeque::from(vec![
                    poll_completion(
                        json!({"question": "Q", "options": ["same", "SAME"]}),
                        json!(null),
                    );
                    rounds + 1
                ])),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
            "persona",
        );
        let reply = provider
            .complete(
                &[],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .expect("the answer round ends the loop");
        assert!(reply.text.is_empty());
        assert!(reply.poll.is_none());
        assert_eq!(reply.billing_segments.len(), rounds + 1);
        assert_eq!(provider.transport.requests.borrow().len(), rounds + 1);
    }

    #[test]
    fn a_failed_answer_round_returns_every_incurred_usage() {
        let rounds = crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
        let mut provider = OpenRouterTaskProvider::new(
            Transport {
                requests: RefCell::new(Vec::new()),
                responses: RefCell::new(VecDeque::from(vec![
                    poll_completion(
                        json!({"question": "Q", "options": ["same", "SAME"]}),
                        json!("An unfinished poll"),
                    );
                    rounds
                ])),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
            "persona",
        );
        let failure = provider
            .complete(
                &[],
                &task("en"),
                "task123:1000",
                ChatModels::from_chat(ChatModel::Standard),
            )
            .expect_err("the answer round has no response");
        assert_eq!(
            failure.source,
            OpenRouterChatError::Transport("missing response".to_owned())
        );
        assert_eq!(failure.billing_segments.len(), rounds);
        assert_eq!(provider.transport.requests.borrow().len(), rounds + 1);
    }

    #[test]
    fn scheduled_poll_messenger_reports_unavailable_delivery() {
        let mut messenger = ActionTaskMessenger::new(Sink::default());
        let poll = PollRequest {
            question: "Q".to_owned(),
            options: vec!["A".to_owned(), "B".to_owned()],
            anonymous: false,
            multiple_answers: false,
        };
        assert_eq!(
            messenger.send_poll(&task("en"), &poll),
            Err(super::TaskPollDeliveryError {
                message: "scheduled polls are unavailable".to_owned(),
                retry_after_seconds: None
            })
        );
    }
}
