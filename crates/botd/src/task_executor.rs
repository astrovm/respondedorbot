//! Native scheduled-task AI execution with stable billing identities.

use bot_core::ai_prompt::reply_instructions;
use bot_core::ai_response_cleanup::{
    clean_duplicate_response, remove_gordo_prefix, strip_markdown_formatting,
};
use bot_core::chat_model::ChatModel;
use bot_core::image_model::ChatModels;
use bot_core::locale::Locale;
use bot_core::polls::PollRequest;
use bot_core::scheduled_tasks::{MISFIRE_GRACE_SECONDS, ScheduledTask};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use thiserror::Error;

use crate::scheduler::{ScheduledTaskExecutor, TaskExecutionDisposition};
use crate::venice::ChatModelSource;

const MAX_FALLBACK_RETRIES: usize = 1;
const MAX_EMPTY_RETRIES: usize = 1;

pub(crate) fn current_unix_timestamp() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs().min(i64::MAX as u64) as i64)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskProviderReply {
    pub text: String,
    pub poll: Option<PollRequest>,
    pub fallback: bool,
    /// The model ended the task: this run is its last.
    pub finish: bool,
    /// A tool posted to the chat, changed tasks or spent credits. The run
    /// then counts as done even without text, so it is not run again.
    pub acted: bool,
    pub billing_segments: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskProviderFailure<Error> {
    pub source: Error,
    pub billing_segments: Vec<Value>,
}

impl<Error> TaskProviderFailure<Error> {
    #[must_use]
    pub const fn new(source: Error, billing_segments: Vec<Value>) -> Self {
        Self {
            source,
            billing_segments,
        }
    }
}

impl<Error: std::fmt::Display> std::fmt::Display for TaskProviderFailure<Error> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.source.fmt(formatter)
    }
}

pub trait TaskAiProvider {
    type Error: std::fmt::Display;

    fn complete(
        &mut self,
        messages: &[TaskPromptMessage],
        task: &ScheduledTask,
        execution_id: &str,
        models: ChatModels,
    ) -> Result<TaskProviderReply, TaskProviderFailure<Self::Error>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskPromptMessage {
    pub role: &'static str,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskReserveOutcome {
    Authorized,
    /// This execution already reached a durable billing settlement. The
    /// scheduler may safely mark it complete without repeating provider I/O
    /// or Telegram delivery after a process crash.
    AlreadySettled,
    Denied {
        message: String,
    },
}

pub trait TaskBilling {
    type Error: std::fmt::Display;

    fn reserve(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        prompt: &[TaskPromptMessage],
        model: ChatModel,
    ) -> Result<TaskReserveOutcome, Self::Error>;

    fn settle(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        segments: &[Value],
        reason: &'static str,
    ) -> Result<(), Self::Error>;

    fn refund(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        reason: &'static str,
    ) -> Result<(), Self::Error>;
}

pub trait TaskMessenger {
    type Error: std::fmt::Display;

    fn send(&mut self, chat_id: &str, text: &str) -> Result<(), Self::Error>;

    fn send_poll(
        &mut self,
        task: &ScheduledTask,
        poll: &PollRequest,
    ) -> Result<(), TaskPollDeliveryError>;
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct TaskPollDeliveryError {
    pub message: String,
    /// Only explicit rate-limit rejections are safe to retry.
    pub retry_after_seconds: Option<u64>,
}

const MAX_DELIVERY_ATTEMPTS: u8 = 3;
/// Leaves one minute of the scheduler's misfire grace for the retry to run.
const POLL_RETRY_DEADLINE_SECONDS: i64 = MISFIRE_GRACE_SECONDS - 60;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskExecutionState {
    response: Option<String>,
    #[serde(default)]
    poll: Option<PollRequest>,
    #[serde(default)]
    poll_attempted: bool,
    #[serde(default)]
    poll_delivery_attempts: u8,
    #[serde(default)]
    poll_retry_at: Option<i64>,
    billing_segments: Vec<Value>,
    kind: TaskExecutionKind,
    billing_finalized: bool,
    delivered: bool,
    #[serde(default)]
    delivery_attempts: u8,
    /// Saved with the answer, so a delivery retry still ends the task.
    #[serde(default)]
    finish: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TaskExecutionKind {
    Success,
    Fallback,
    ProviderError,
    Empty,
}

pub trait TaskExecutionJournal {
    type Error: std::fmt::Display;

    fn load(&mut self, execution_id: &str) -> Result<Option<TaskExecutionState>, Self::Error>;
    fn save(&mut self, execution_id: &str, state: &TaskExecutionState) -> Result<(), Self::Error>;
}

/// Whether a task's creator is ignored in the chat it runs in. Their tasks
/// there stop running until they are unignored.
pub trait TaskMemberFilter {
    fn ignored(&mut self, chat_id: &str, user_id: i64) -> bool;
}

pub trait TaskDiagnostics {
    fn record(&mut self, task_id: &str, stage: &'static str, message: &str);
}

#[derive(Debug, Default, Clone, Copy)]
pub struct StderrTaskDiagnostics;

impl TaskDiagnostics for StderrTaskDiagnostics {
    fn record(&mut self, task_id: &str, stage: &'static str, message: &str) {
        eprintln!("{}", diagnostic_line(task_id, stage, message));
    }
}

fn diagnostic_line(task_id: &str, stage: &str, message: &str) -> String {
    format!("scheduled task {task_id} {stage}: {message}")
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NativeTaskExecutorError {
    #[error("scheduled-task billing failed during {stage}: {message}")]
    Billing {
        stage: &'static str,
        message: String,
    },
    #[error("scheduled-task delivery failed: {message}")]
    Delivery { message: String },
    #[error("scheduled-task settings read failed: {message}")]
    Settings { message: String },
    #[error("scheduled-task journal failed during {stage}: {message}")]
    Journal {
        stage: &'static str,
        message: String,
    },
}

pub struct NativeTaskExecutor<Provider, Billing, Messenger, Journal, Diagnostics> {
    provider: Provider,
    billing: Billing,
    messenger: Messenger,
    journal: Journal,
    diagnostics: Diagnostics,
    now: fn() -> i64,
    pending_poll_retries: HashMap<String, TaskExecutionState>,
    members: Option<Box<dyn TaskMemberFilter + Send>>,
    /// Which model each chat picked. Without it every run uses the standard
    /// one.
    chat_models: Option<ChatModelSource>,
}

impl<Provider, Billing, Messenger, Journal, Diagnostics>
    NativeTaskExecutor<Provider, Billing, Messenger, Journal, Diagnostics>
where
    Provider: TaskAiProvider,
    Billing: TaskBilling,
    Messenger: TaskMessenger,
    Journal: TaskExecutionJournal,
    Diagnostics: TaskDiagnostics,
{
    #[must_use]
    pub fn new(
        provider: Provider,
        billing: Billing,
        messenger: Messenger,
        journal: Journal,
        diagnostics: Diagnostics,
    ) -> Self {
        Self {
            provider,
            billing,
            messenger,
            journal,
            diagnostics,
            now: current_unix_timestamp,
            pending_poll_retries: HashMap::new(),
            members: None,
            chat_models: None,
        }
    }

    /// Checked on every run, so ignoring a member stops their tasks and
    /// unignoring them lets the tasks run again.
    #[must_use]
    pub fn with_member_filter(mut self, members: Box<dyn TaskMemberFilter + Send>) -> Self {
        self.members = Some(members);
        self
    }

    /// Reads the chat's model on each run, so a change also reaches the tasks
    /// it already has.
    #[must_use]
    pub fn with_chat_models(mut self, models: ChatModelSource) -> Self {
        self.chat_models = Some(models);
        self
    }

    #[cfg(test)]
    pub(crate) fn read_chat_models(&self, chat_id: &str) -> Result<ChatModels, String> {
        self.chat_models
            .as_ref()
            .map_or(Ok(ChatModels::default()), |models| models(chat_id))
    }

    #[must_use]
    pub fn with_clock(mut self, now: fn() -> i64) -> Self {
        self.now = now;
        self
    }

    fn billing_error(
        stage: &'static str,
        error: impl std::fmt::Display,
    ) -> NativeTaskExecutorError {
        NativeTaskExecutorError::Billing {
            stage,
            message: error.to_string(),
        }
    }

    fn settle_or_refund(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        segments: &[Value],
        settlement_reason: &'static str,
        refund_reason: &'static str,
    ) -> Result<(), NativeTaskExecutorError> {
        if segments.is_empty() {
            self.billing
                .refund(task, execution_id, refund_reason)
                .map_err(|error| Self::billing_error("refund", error))
        } else {
            self.billing
                .settle(task, execution_id, segments, settlement_reason)
                .map_err(|error| Self::billing_error("settle", error))
        }
    }

    fn send_nonfatal(&mut self, task: &ScheduledTask, text: &str) {
        if let Err(error) = self.messenger.send(&task.chat_id, text) {
            self.diagnostics
                .record(task.id.as_str(), "delivery", &error.to_string());
        }
    }

    fn journal_error(
        stage: &'static str,
        error: impl std::fmt::Display,
    ) -> NativeTaskExecutorError {
        NativeTaskExecutorError::Journal {
            stage,
            message: error.to_string(),
        }
    }

    fn finish_saved_result(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
        mut state: TaskExecutionState,
    ) -> Result<TaskExecutionDisposition, NativeTaskExecutorError> {
        let now = (self.now)();
        if !state.billing_finalized {
            match state.kind {
                TaskExecutionKind::Success => self
                    .billing
                    .settle(task, execution_id, &state.billing_segments, "task_success")
                    .map_err(|error| Self::billing_error("settle", error))?,
                TaskExecutionKind::Fallback => self.settle_or_refund(
                    task,
                    execution_id,
                    &state.billing_segments,
                    "task_fallback_provider_usage",
                    "task_fallback",
                )?,
                TaskExecutionKind::ProviderError => self.settle_or_refund(
                    task,
                    execution_id,
                    &state.billing_segments,
                    "task_error_provider_usage",
                    "task_error",
                )?,
                TaskExecutionKind::Empty => self.settle_or_refund(
                    task,
                    execution_id,
                    &state.billing_segments,
                    "task_empty_provider_usage",
                    "task_empty",
                )?,
            }
            state.billing_finalized = true;
            self.journal
                .save(execution_id, &state)
                .map_err(|error| Self::journal_error("save_billing", error))?;
        }
        if !state.delivered
            && let Some(response) = state.response.as_deref()
        {
            // An abandoned text still lets a scheduled poll go out below.
            if state.delivery_attempts >= MAX_DELIVERY_ATTEMPTS {
                self.diagnostics.record(
                    task.id.as_str(),
                    "delivery_abandoned",
                    "scheduled-task result reached its delivery retry limit",
                );
            } else if let Err(error) = self.messenger.send(&task.chat_id, response) {
                let message = error.to_string();
                state.delivery_attempts = state.delivery_attempts.saturating_add(1);
                self.journal
                    .save(execution_id, &state)
                    .map_err(|error| Self::journal_error("save_delivery_failure", error))?;
                let exhausted = state.delivery_attempts >= MAX_DELIVERY_ATTEMPTS;
                self.diagnostics.record(
                    task.id.as_str(),
                    if exhausted {
                        "delivery_abandoned"
                    } else {
                        "delivery"
                    },
                    &message,
                );
                if !exhausted {
                    return Err(NativeTaskExecutorError::Delivery { message });
                }
            } else {
                state.delivered = true;
                self.journal
                    .save(execution_id, &state)
                    .map_err(|error| Self::journal_error("save_delivery", error))?;
            }
        }
        if state.poll_retry_at.is_some_and(|retry_at| now < retry_at) {
            return Ok(TaskExecutionDisposition::Retry);
        }
        if !state.poll_attempted
            && let Some(poll) = state.poll.clone()
        {
            // Telegram has no idempotency key for sendPoll. Save before I/O:
            // a timeout or crash must not produce a second poll on replay.
            state.poll_attempted = true;
            state.poll_delivery_attempts = state.poll_delivery_attempts.saturating_add(1);
            state.poll_retry_at = None;
            self.journal
                .save(execution_id, &state)
                .map_err(|error| Self::journal_error("save_poll_attempt", error))?;
            if let Err(error) = self.messenger.send_poll(task, &poll) {
                self.diagnostics
                    .record(task.id.as_str(), "poll_delivery", &error.to_string());
                let retry_at = error.retry_after_seconds.map(|seconds| {
                    (self.now)().saturating_add(i64::try_from(seconds).unwrap_or(i64::MAX))
                });
                // The scheduler skips occurrences past the misfire grace, so a
                // later retry would drop the poll without telling the chat.
                if let Some(retry_at) = retry_at.filter(|retry_at| {
                    task.next_run_at.is_some_and(|scheduled_for| {
                        *retry_at <= scheduled_for.saturating_add(POLL_RETRY_DEADLINE_SECONDS)
                    })
                }) && state.poll_delivery_attempts < MAX_DELIVERY_ATTEMPTS
                {
                    state.poll_attempted = false;
                    state.poll_retry_at = Some(retry_at);
                    if let Err(error) = self.journal.save(execution_id, &state) {
                        // Retain a known rejection while the journal recovers.
                        // After a process crash only the durable attempt marker
                        // remains, so that uncertain send is never repeated.
                        self.pending_poll_retries
                            .insert(execution_id.to_owned(), state);
                        return Err(Self::journal_error("save_poll_retry", error));
                    }
                    return Err(NativeTaskExecutorError::Delivery {
                        message: error.message,
                    });
                }
                self.send_nonfatal(task, &execute_failed(task, &error.to_string()));
            }
        }
        Ok(if state.finish {
            TaskExecutionDisposition::Finished
        } else {
            TaskExecutionDisposition::Complete
        })
    }

    fn execute_task(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
    ) -> Result<TaskExecutionDisposition, NativeTaskExecutorError> {
        if task.chat_id.is_empty() || task.text.is_empty() || task.user_name.is_empty() {
            self.diagnostics.record(
                task.id.as_str(),
                "validation",
                "chat, text, and user name are required",
            );
            return Ok(TaskExecutionDisposition::Retry);
        }
        if let Some(state) = self.pending_poll_retries.get(execution_id).cloned() {
            self.journal
                .save(execution_id, &state)
                .map_err(|error| Self::journal_error("save_poll_retry", error))?;
            self.pending_poll_retries.remove(execution_id);
            return self.finish_saved_result(task, execution_id, state);
        }
        if let Some(state) = self
            .journal
            .load(execution_id)
            .map_err(|error| Self::journal_error("load", error))?
        {
            return self.finish_saved_result(task, execution_id, state);
        }
        if task.user_id.is_none() {
            self.send_nonfatal(
                task,
                &execute_failed(task, credit_user_message(task.locale.as_str())),
            );
            return Ok(TaskExecutionDisposition::Complete);
        }
        let chat_id = task.chat_id.as_str();
        let ignored = self.members.as_mut().is_some_and(|members| {
            task.user_id
                .is_some_and(|user_id| members.ignored(chat_id, user_id))
        });
        if ignored {
            // Skipped quietly: nothing is charged or posted in the group.
            self.diagnostics.record(
                task.id.as_str(),
                "ignored",
                "creator is ignored in this chat",
            );
            return Ok(TaskExecutionDisposition::Complete);
        }

        // Read once: the hold, the tools and every retry use the same model.
        // A failed read stops the run, as another model means another provider.
        let models = self
            .chat_models
            .as_ref()
            .map_or(Ok(ChatModels::default()), |models| models(chat_id))
            .map_err(|message| NativeTaskExecutorError::Settings { message })?;
        let mut messages = build_task_messages(&task.text, &task.locale);
        match self
            .billing
            .reserve(task, execution_id, &messages, models.chat)
            .map_err(|error| Self::billing_error("reserve", error))?
        {
            TaskReserveOutcome::Authorized => {}
            TaskReserveOutcome::AlreadySettled => {
                return Ok(TaskExecutionDisposition::Complete);
            }
            TaskReserveOutcome::Denied { message } => {
                self.send_nonfatal(task, &execute_failed(task, &message));
                return Ok(TaskExecutionDisposition::Complete);
            }
        }

        let mut fallback_retries = 0_usize;
        let mut empty_retries = 0_usize;
        let mut segments = Vec::new();
        loop {
            let reply = match self
                .provider
                .complete(&messages, task, execution_id, models)
            {
                Ok(reply) => reply,
                Err(error) => {
                    let message = error.to_string();
                    segments.extend(error.billing_segments);
                    self.diagnostics
                        .record(task.id.as_str(), "provider", &message);
                    // The chat hears about the failure: a task that ends in
                    // silence looks like it never ran.
                    let state = TaskExecutionState {
                        poll: None,
                        poll_attempted: false,
                        poll_delivery_attempts: 0,
                        poll_retry_at: None,
                        response: Some(execute_failed(task, &message)),
                        billing_segments: segments,
                        kind: TaskExecutionKind::ProviderError,
                        billing_finalized: false,
                        delivered: false,
                        delivery_attempts: 0,
                        finish: false,
                    };
                    self.journal
                        .save(execution_id, &state)
                        .map_err(|error| Self::journal_error("save_provider_failure", error))?;
                    return self.finish_saved_result(task, execution_id, state);
                }
            };
            segments.extend(reply.billing_segments);
            if reply.text.trim().is_empty() && reply.poll.is_none() && !reply.acted {
                if empty_retries < MAX_EMPTY_RETRIES {
                    empty_retries += 1;
                    messages.push(TaskPromptMessage {
                        role: "system",
                        content: force_response(&task.locale).to_owned(),
                    });
                    continue;
                }
                let state = TaskExecutionState {
                    poll: None,
                    poll_attempted: false,
                    poll_delivery_attempts: 0,
                    poll_retry_at: None,
                    response: Some(execute_failed(task, empty_reply_message(&task.locale))),
                    billing_segments: segments,
                    kind: TaskExecutionKind::Empty,
                    billing_finalized: false,
                    delivered: false,
                    delivery_attempts: 0,
                    finish: false,
                };
                self.journal
                    .save(execution_id, &state)
                    .map_err(|error| Self::journal_error("save_empty_result", error))?;
                return self.finish_saved_result(task, execution_id, state);
            }
            if reply.fallback && fallback_retries < MAX_FALLBACK_RETRIES {
                fallback_retries += 1;
                messages.push(TaskPromptMessage {
                    role: "system",
                    content: force_nonfallback(&task.locale).to_owned(),
                });
                continue;
            }

            let state = TaskExecutionState {
                response: (!reply.text.trim().is_empty()).then(|| clean_task_response(&reply.text)),
                poll: reply.poll,
                poll_attempted: false,
                poll_delivery_attempts: 0,
                poll_retry_at: None,
                billing_segments: segments,
                kind: if reply.fallback {
                    TaskExecutionKind::Fallback
                } else {
                    TaskExecutionKind::Success
                },
                billing_finalized: false,
                delivered: false,
                delivery_attempts: 0,
                finish: reply.finish,
            };
            self.journal
                .save(execution_id, &state)
                .map_err(|error| Self::journal_error("save_provider_result", error))?;
            return self.finish_saved_result(task, execution_id, state);
        }
    }

    #[cfg(test)]
    fn parts(&self) -> (&Provider, &Billing, &Messenger, &Diagnostics) {
        (
            &self.provider,
            &self.billing,
            &self.messenger,
            &self.diagnostics,
        )
    }
}

impl<Provider, Billing, Messenger, Journal, Diagnostics> ScheduledTaskExecutor
    for NativeTaskExecutor<Provider, Billing, Messenger, Journal, Diagnostics>
where
    Provider: TaskAiProvider,
    Billing: TaskBilling,
    Messenger: TaskMessenger,
    Journal: TaskExecutionJournal,
    Diagnostics: TaskDiagnostics,
{
    type Error = NativeTaskExecutorError;

    fn execute(
        &mut self,
        task: &ScheduledTask,
        execution_id: &str,
    ) -> Result<TaskExecutionDisposition, Self::Error> {
        let outcome = self.execute_task(task, execution_id);
        println!(
            "Task trace: {}",
            task_run_trace(task, execution_id, &outcome)
        );
        outcome
    }
}

/// One line per run, so a message a task sent can be found in the logs. Goes
/// to stdout like the AI traces; failures also reach stderr as diagnostics.
fn task_run_trace(
    task: &ScheduledTask,
    execution_id: &str,
    outcome: &Result<TaskExecutionDisposition, NativeTaskExecutorError>,
) -> serde_json::Value {
    serde_json::json!({
        "event": "task_run",
        "task_id": task.id.as_str(),
        "chat_id": task.chat_id,
        "execution_id": execution_id,
        "outcome": match outcome {
            Ok(TaskExecutionDisposition::Complete) => "complete",
            Ok(TaskExecutionDisposition::Finished) => "finished",
            Ok(TaskExecutionDisposition::Retry) => "retry",
            Err(_) => "error",
        },
        "error": outcome.as_ref().err().map(ToString::to_string),
    })
}

#[must_use]
pub fn build_task_messages(text: &str, locale: &str) -> Vec<TaskPromptMessage> {
    let locale = if locale == "en" {
        Locale::En
    } else {
        Locale::Es
    };
    vec![TaskPromptMessage {
        role: "user",
        content: format!("{text}\n\n{}", reply_instructions(locale).join("\n")),
    }]
}

fn force_response(locale: &str) -> &'static str {
    if locale == "en" {
        "you must answer the task"
    } else {
        "respondé la tarea, es obligatorio"
    }
}

fn force_nonfallback(locale: &str) -> &'static str {
    if locale == "en" {
        "you must provide a real answer"
    } else {
        "tenés que responder. no hay opcion de no responder"
    }
}

fn empty_reply_message(locale: &str) -> &'static str {
    if locale == "en" {
        "the AI returned an empty reply"
    } else {
        "la IA devolvió una respuesta vacía"
    }
}

fn credit_user_message(locale: &str) -> &'static str {
    if locale == "en" {
        "I could not identify your user to charge for the task"
    } else {
        "No pude identificar tu usuario para cobrar la tarea"
    }
}

/// The task text cut at a word boundary, for quoting it in a notice.
fn short_task_text(text: &str) -> String {
    if text.chars().count() <= FAILED_TASK_TEXT_CHARS {
        return text.to_owned();
    }
    let cut = text
        .chars()
        .take(FAILED_TASK_TEXT_CHARS)
        .collect::<String>();
    let words = cut.rsplit_once(' ').map_or(cut.as_str(), |(head, _)| head);
    format!("{}…", words.trim_end())
}

/// Longest task text quoted in a failure notice, so a long task doesn't bury
/// the error.
const FAILED_TASK_TEXT_CHARS: usize = 40;

fn execute_failed(task: &ScheduledTask, error: &str) -> String {
    let text = short_task_text(&task.text);
    if task.locale == "en" {
        format!(
            "{}, I could not run the task “{text}”:\n{error}",
            task.user_name
        )
    } else {
        format!(
            "{}, no pude ejecutar la tarea «{text}»:\n{error}",
            task.user_name
        )
    }
}

fn clean_task_response(response: &str) -> String {
    let original_has_spacing = response.contains("\n\n");
    let cleaned =
        strip_markdown_formatting(&clean_duplicate_response(&remove_gordo_prefix(response)));
    if !original_has_spacing {
        return cleaned.trim().to_owned();
    }
    let mut lines = Vec::new();
    for line in cleaned.lines().map(str::trim_end) {
        let numbered = line.split_once('.').is_some_and(|(number, rest)| {
            number.trim().parse::<u64>().is_ok() && rest.starts_with(' ')
        });
        if numbered && lines.last().is_some_and(|prior: &String| !prior.is_empty()) {
            lines.push(String::new());
        }
        lines.push(line.to_owned());
    }
    lines.join("\n").trim().to_owned()
}

#[cfg(test)]
#[allow(clippy::panic, clippy::expect_used)]
mod tests {
    use std::collections::{HashMap, VecDeque};

    use bot_core::scheduled_tasks::{ScheduledTask, TaskId, TaskSchedule};
    use serde_json::{Value, json};

    use bot_core::chat_model::ChatModel;
    use bot_core::image_model::ChatModels;
    use bot_core::polls::PollRequest;

    use super::{
        NativeTaskExecutor, NativeTaskExecutorError, ScheduledTaskExecutor, TaskAiProvider,
        TaskBilling, TaskDiagnostics, TaskExecutionDisposition, TaskExecutionJournal,
        TaskExecutionKind, TaskExecutionState, TaskMessenger, TaskPollDeliveryError,
        TaskPromptMessage, TaskProviderFailure, TaskProviderReply, TaskReserveOutcome,
        build_task_messages, clean_task_response, diagnostic_line, execute_failed, task_run_trace,
    };

    #[derive(Default)]
    struct Provider {
        replies: VecDeque<Result<TaskProviderReply, TaskProviderFailure<&'static str>>>,
        prompts: Vec<Vec<TaskPromptMessage>>,
        execution_ids: Vec<String>,
        models: Vec<ChatModel>,
    }

    impl TaskAiProvider for Provider {
        type Error = &'static str;

        fn complete(
            &mut self,
            messages: &[TaskPromptMessage],
            _task: &ScheduledTask,
            execution_id: &str,
            models: ChatModels,
        ) -> Result<TaskProviderReply, TaskProviderFailure<Self::Error>> {
            self.models.push(models.chat);
            self.prompts.push(messages.to_vec());
            self.execution_ids.push(execution_id.to_owned());
            self.replies.pop_front().unwrap_or(Ok(TaskProviderReply {
                poll: None,
                text: "synthetic answer".to_owned(),
                fallback: false,
                finish: false,
                acted: false,
                billing_segments: vec![json!({"kind": "chat"})],
            }))
        }
    }

    #[derive(Default)]
    struct Billing {
        reserve: VecDeque<Result<TaskReserveOutcome, &'static str>>,
        reserve_ids: Vec<String>,
        models: Vec<ChatModel>,
        settlements: Vec<(String, Vec<Value>, &'static str)>,
        refunds: Vec<(String, &'static str)>,
        fail_settlement: bool,
        fail_refund: bool,
    }

    impl TaskBilling for Billing {
        type Error = &'static str;

        fn reserve(
            &mut self,
            _task: &ScheduledTask,
            execution_id: &str,
            _prompt: &[TaskPromptMessage],
            model: ChatModel,
        ) -> Result<TaskReserveOutcome, Self::Error> {
            self.models.push(model);
            self.reserve_ids.push(execution_id.to_owned());
            self.reserve
                .pop_front()
                .unwrap_or(Ok(TaskReserveOutcome::Authorized))
        }

        fn settle(
            &mut self,
            _task: &ScheduledTask,
            execution_id: &str,
            segments: &[Value],
            reason: &'static str,
        ) -> Result<(), Self::Error> {
            if self.fail_settlement {
                return Err("settlement failed");
            }
            self.settlements
                .push((execution_id.to_owned(), segments.to_vec(), reason));
            Ok(())
        }

        fn refund(
            &mut self,
            _task: &ScheduledTask,
            execution_id: &str,
            reason: &'static str,
        ) -> Result<(), Self::Error> {
            if self.fail_refund {
                return Err("refund failed");
            }
            self.refunds.push((execution_id.to_owned(), reason));
            Ok(())
        }
    }

    #[derive(Default)]
    struct Messenger {
        messages: Vec<(String, String)>,
        polls: Vec<(String, PollRequest)>,
        fail_poll: bool,
        rate_limited: bool,
        fail: bool,
    }

    impl TaskMessenger for Messenger {
        type Error = &'static str;

        fn send(&mut self, chat_id: &str, text: &str) -> Result<(), Self::Error> {
            self.messages.push((chat_id.to_owned(), text.to_owned()));
            if self.fail {
                Err("delivery failed")
            } else {
                Ok(())
            }
        }
        fn send_poll(
            &mut self,
            task: &ScheduledTask,
            poll: &PollRequest,
        ) -> Result<(), TaskPollDeliveryError> {
            self.polls.push((task.chat_id.clone(), poll.clone()));
            if self.fail_poll || self.rate_limited {
                Err(TaskPollDeliveryError {
                    message: "poll delivery failed".to_owned(),
                    retry_after_seconds: self.rate_limited.then_some(60),
                })
            } else {
                Ok(())
            }
        }
    }

    #[derive(Default)]
    struct Journal {
        states: HashMap<String, TaskExecutionState>,
        fail_load: bool,
        /// The 1-based save call that fails, if any.
        failing_save: Option<usize>,
        saves: usize,
    }

    impl TaskExecutionJournal for Journal {
        type Error = &'static str;

        fn load(&mut self, execution_id: &str) -> Result<Option<TaskExecutionState>, Self::Error> {
            if self.fail_load {
                return Err("journal unavailable");
            }
            Ok(self.states.get(execution_id).cloned())
        }

        fn save(
            &mut self,
            execution_id: &str,
            state: &TaskExecutionState,
        ) -> Result<(), Self::Error> {
            self.saves += 1;
            if self.failing_save == Some(self.saves) {
                return Err("journal full");
            }
            self.states.insert(execution_id.to_owned(), state.clone());
            Ok(())
        }
    }

    #[derive(Default)]
    struct Diagnostics(Vec<(String, &'static str, String)>);

    impl TaskDiagnostics for Diagnostics {
        fn record(&mut self, task_id: &str, stage: &'static str, message: &str) {
            self.0.push((task_id.to_owned(), stage, message.to_owned()));
        }
    }

    fn task(locale: &str) -> ScheduledTask {
        ScheduledTask {
            id: TaskId::new("task123").expect("synthetic task id is valid"),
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
    fn task_runs_trace_their_outcome_without_the_task_text() {
        let task = task("es");
        let outcomes = [
            (Ok(TaskExecutionDisposition::Complete), "complete"),
            (Ok(TaskExecutionDisposition::Finished), "finished"),
            (Ok(TaskExecutionDisposition::Retry), "retry"),
            (
                Err(NativeTaskExecutorError::Delivery {
                    message: "synthetic outage".to_owned(),
                }),
                "error",
            ),
        ];
        for (outcome, expected) in outcomes {
            let trace = task_run_trace(&task, "exec-1", &outcome);
            assert_eq!(trace["event"], "task_run");
            assert_eq!(trace["task_id"], "task123");
            assert_eq!(trace["chat_id"], "-100123");
            assert_eq!(trace["execution_id"], "exec-1");
            assert_eq!(trace["outcome"], expected);
            assert!(!trace.to_string().contains("synthetic task"));
        }
        let failed = task_run_trace(
            &task,
            "exec-1",
            &Err(NativeTaskExecutorError::Delivery {
                message: "synthetic outage".to_owned(),
            }),
        );
        assert_eq!(
            failed["error"],
            "scheduled-task delivery failed: synthetic outage"
        );
        let done = task_run_trace(&task, "exec-1", &Ok(TaskExecutionDisposition::Complete));
        assert!(done["error"].is_null());
    }

    fn executor(
        provider: Provider,
        billing: Billing,
        messenger: Messenger,
    ) -> NativeTaskExecutor<Provider, Billing, Messenger, Journal, Diagnostics> {
        NativeTaskExecutor::new(
            provider,
            billing,
            messenger,
            Journal::default(),
            Diagnostics::default(),
        )
    }

    #[test]
    fn prompt_and_localized_results_match_the_python_contract() {
        let prompt = build_task_messages("recordame algo", "es");
        assert_eq!(prompt[0].role, "user");
        assert!(
            prompt[0]
                .content
                .starts_with("recordame algo\n\nINSTRUCCIONES:")
        );
        // Tasks answer with the same rules as chat, without forced sections.
        assert!(prompt[0].content.ends_with(
            &bot_core::ai_prompt::reply_instructions(bot_core::locale::Locale::Es).join("\n")
        ));
        assert!(!prompt[0].content.contains("lista numerada"));
        let english = build_task_messages("remind me", "en");
        assert_eq!(
            english[0].content,
            format!(
                "remind me\n\n{}",
                bot_core::ai_prompt::reply_instructions(bot_core::locale::Locale::En).join("\n")
            )
        );
        let mut executor = executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
        );
        assert_eq!(
            executor.execute(&task("es"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, _) = executor.parts();
        assert_eq!(provider.execution_ids, ["task123:1000"]);
        assert_eq!(billing.reserve_ids, ["task123:1000"]);
        assert_eq!(billing.settlements[0].2, "task_success");
        assert_eq!(messenger.messages[0].1, "synthetic answer");
    }

    #[test]
    fn a_run_keeps_one_model_when_the_chat_changes_it_midway() {
        let empty = || {
            Ok(TaskProviderReply {
                poll: None,
                text: String::new(),
                fallback: false,
                finish: false,
                acted: false,
                billing_segments: Vec::new(),
            })
        };
        let provider = Provider {
            replies: VecDeque::from([empty()]),
            ..Provider::default()
        };
        let reads = std::sync::Mutex::new(VecDeque::from([
            Ok(ChatModels::from_chat(ChatModel::Uncensored)),
            Ok(ChatModels::from_chat(ChatModel::Standard)),
        ]));
        let mut executor = executor(provider, Billing::default(), Messenger::default())
            .with_chat_models(Box::new(move |chat_id| {
                assert_eq!(chat_id, "-100123");
                let next = reads.lock().ok().and_then(|mut reads| reads.pop_front());
                next.unwrap_or_else(|| Err("read too often".to_owned()))
            }));
        for execution_id in ["task123:1000", "task123:2000"] {
            assert_eq!(
                executor.execute(&task("es"), execution_id),
                Ok(TaskExecutionDisposition::Complete)
            );
        }
        let (provider, billing, ..) = executor.parts();
        // The first run asks again after an empty reply.
        assert_eq!(
            provider.models,
            [
                ChatModel::Uncensored,
                ChatModel::Uncensored,
                ChatModel::Standard
            ]
        );
        assert_eq!(billing.models, [ChatModel::Uncensored, ChatModel::Standard]);
    }

    #[test]
    fn a_failed_model_read_stops_the_run_before_any_charge() {
        let mut executor = executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
        )
        .with_chat_models(Box::new(|_| Err("synthetic outage".to_owned())));
        let outcome = executor.execute(&task("es"), "task123:1000");
        assert_eq!(
            outcome.map_err(|error| error.to_string()),
            Err("scheduled-task settings read failed: synthetic outage".to_owned())
        );
        let (provider, billing, messenger, _) = executor.parts();
        assert!(provider.models.is_empty());
        assert!(billing.models.is_empty());
        assert!(messenger.messages.is_empty());
    }

    /// Ignores member 42 in the synthetic group.
    struct IgnoresAna;

    impl super::TaskMemberFilter for IgnoresAna {
        fn ignored(&mut self, chat_id: &str, user_id: i64) -> bool {
            chat_id == "-100123" && user_id == 42
        }
    }

    #[test]
    fn an_ignored_creators_task_is_skipped_without_charge_or_message() {
        let mut executor = executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
        )
        .with_member_filter(Box::new(IgnoresAna));
        assert_eq!(
            executor.execute(&task("es"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, diagnostics) = executor.parts();
        assert!(provider.prompts.is_empty());
        assert!(billing.reserve_ids.is_empty());
        assert!(messenger.messages.is_empty());
        assert_eq!(
            diagnostics.0,
            [(
                "task123".to_owned(),
                "ignored",
                "creator is ignored in this chat".to_owned()
            )]
        );

        // Anyone else's task in the same group still runs.
        let mut other = task("es");
        other.user_id = Some(7);
        assert_eq!(
            executor.execute(&other, "task123:2000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (_, billing, messenger, _) = executor.parts();
        assert_eq!(billing.reserve_ids, ["task123:2000"]);
        assert_eq!(messenger.messages[0].1, "synthetic answer");
    }

    #[test]
    fn denied_reservation_reports_failure_without_provider_io() {
        let billing = Billing {
            reserve: VecDeque::from([Ok(TaskReserveOutcome::Denied {
                message: "saldo insuficiente".to_owned(),
            })]),
            ..Billing::default()
        };
        let mut executor = executor(Provider::default(), billing, Messenger::default());
        assert_eq!(
            executor.execute(&task("es"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, _, messenger, _) = executor.parts();
        assert!(provider.prompts.is_empty());
        assert_eq!(
            messenger.messages[0].1,
            "synthetic-user, no pude ejecutar la tarea «synthetic task»:\nsaldo insuficiente"
        );
    }

    #[test]
    fn settled_execution_does_not_repeat_provider_or_delivery_side_effects() {
        let billing = Billing {
            reserve: VecDeque::from([Ok(TaskReserveOutcome::AlreadySettled)]),
            ..Billing::default()
        };
        let mut executor = executor(Provider::default(), billing, Messenger::default());
        assert_eq!(
            executor.execute(&task("es"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, _) = executor.parts();
        assert!(provider.prompts.is_empty());
        assert!(billing.settlements.is_empty());
        assert!(billing.refunds.is_empty());
        assert!(messenger.messages.is_empty());
    }

    #[test]
    fn saved_result_retries_delivery_without_repeating_provider_or_billing() {
        let execution_id = "task123:1000";
        let mut journal = Journal::default();
        journal.states.insert(
            execution_id.to_owned(),
            TaskExecutionState {
                poll: None,
                poll_attempted: false,
                poll_delivery_attempts: 0,
                finish: false,
                poll_retry_at: None,
                response: Some("saved answer".to_owned()),
                billing_segments: vec![json!({"kind": "chat"})],
                kind: TaskExecutionKind::Success,
                billing_finalized: true,
                delivered: false,
                delivery_attempts: 0,
            },
        );
        let mut executor = NativeTaskExecutor::new(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
            journal,
            Diagnostics::default(),
        );

        assert_eq!(
            executor.execute(&task("en"), execution_id),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, _) = executor.parts();
        assert!(provider.prompts.is_empty());
        assert!(billing.reserve_ids.is_empty());
        assert!(billing.settlements.is_empty());
        assert_eq!(messenger.messages[0].1, "saved answer");
    }

    #[test]
    fn a_finishing_reply_ends_the_task_only_after_its_message_is_delivered() {
        let execution_id = "task123:1000";
        let provider = Provider {
            replies: VecDeque::from([Ok(TaskProviderReply {
                poll: None,
                text: "resultado final".to_owned(),
                fallback: false,
                finish: true,
                acted: false,
                billing_segments: vec![json!({"kind": "chat"})],
            })]),
            ..Provider::default()
        };
        let messenger = Messenger {
            fail: true,
            ..Messenger::default()
        };
        let mut executor = executor(provider, Billing::default(), messenger);
        assert_eq!(
            executor.execute(&task("es"), execution_id),
            Err(NativeTaskExecutorError::Delivery {
                message: "delivery failed".to_owned(),
            })
        );
        // The saved answer keeps the decision, so the retry still ends it.
        executor.messenger.fail = false;
        assert_eq!(
            executor.execute(&task("es"), execution_id),
            Ok(TaskExecutionDisposition::Finished)
        );
        let (provider, _, messenger, _) = executor.parts();
        assert_eq!(provider.prompts.len(), 1);
        assert_eq!(messenger.messages.len(), 2);
        assert_eq!(messenger.messages[1].1, "resultado final");
    }

    #[test]
    fn a_run_that_acted_without_text_ends_without_a_retry_or_a_message() {
        let provider = Provider {
            replies: VecDeque::from([Ok(TaskProviderReply {
                poll: None,
                text: " ".to_owned(),
                fallback: false,
                finish: false,
                acted: true,
                billing_segments: vec![json!({"kind": "image_generation"})],
            })]),
            ..Provider::default()
        };
        let mut executor = executor(provider, Billing::default(), Messenger::default());
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, _) = executor.parts();
        // The picture is the answer: running the task again would post it
        // twice, and an "empty reply" error would be wrong.
        assert_eq!(provider.prompts.len(), 1);
        assert!(messenger.messages.is_empty());
        assert_eq!(
            billing.settlements,
            [(
                "task123:1000".to_owned(),
                vec![json!({"kind": "image_generation"})],
                "task_success"
            )]
        );
    }

    #[test]
    fn delivery_failures_stop_after_the_persisted_retry_budget() {
        let execution_id = "task123:1000";
        let messenger = Messenger {
            fail: true,
            ..Messenger::default()
        };
        let mut executor = executor(Provider::default(), Billing::default(), messenger);

        for _ in 0..2 {
            assert_eq!(
                executor.execute(&task("es"), execution_id),
                Err(NativeTaskExecutorError::Delivery {
                    message: "delivery failed".to_owned(),
                })
            );
        }
        assert_eq!(
            executor.execute(&task("es"), execution_id),
            Ok(TaskExecutionDisposition::Complete)
        );
        // A crash after persisting the final failed attempt must not send again.
        assert_eq!(
            executor.execute(&task("es"), execution_id),
            Ok(TaskExecutionDisposition::Complete)
        );

        let (provider, billing, messenger, diagnostics) = executor.parts();
        assert_eq!(provider.execution_ids, [execution_id]);
        assert_eq!(billing.reserve_ids, [execution_id]);
        assert_eq!(billing.settlements.len(), 1);
        assert_eq!(messenger.messages.len(), 3);
        assert_eq!(
            diagnostics
                .0
                .iter()
                .filter(|(_, stage, _)| *stage == "delivery_abandoned")
                .count(),
            2
        );
    }

    #[test]
    fn retries_empty_and_fallback_replies_with_separate_budgets() {
        let provider = Provider {
            replies: VecDeque::from([
                Ok(TaskProviderReply {
                    poll: None,
                    text: String::new(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: vec![json!({"attempt": 1})],
                }),
                Ok(TaskProviderReply {
                    poll: None,
                    text: "fallback".to_owned(),
                    fallback: true,
                    finish: false,
                    acted: false,
                    billing_segments: vec![json!({"attempt": 2})],
                }),
                Ok(TaskProviderReply {
                    poll: None,
                    text: "paid answer".to_owned(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: vec![json!({"attempt": 3})],
                }),
            ]),
            ..Provider::default()
        };
        let mut executor = executor(provider, Billing::default(), Messenger::default());
        assert!(executor.execute(&task("en"), "task123:1000").is_ok());
        let (provider, billing, messenger, _) = executor.parts();
        assert_eq!(provider.prompts.len(), 3);
        assert_eq!(provider.prompts[1][1].content, "you must answer the task");
        assert_eq!(
            provider.prompts[2][2].content,
            "you must provide a real answer"
        );
        assert_eq!(billing.settlements[0].1.len(), 3);
        assert_eq!(messenger.messages[0].1, "paid answer");
    }

    #[test]
    fn terminal_fallback_settles_usage_or_refunds_when_no_usage_exists() {
        for segments in [vec![json!({"cost": 1})], Vec::new()] {
            let provider = Provider {
                replies: VecDeque::from([
                    Ok(TaskProviderReply {
                        poll: None,
                        text: "fallback one".to_owned(),
                        fallback: true,
                        finish: false,
                        acted: false,
                        billing_segments: segments.clone(),
                    }),
                    Ok(TaskProviderReply {
                        poll: None,
                        text: "fallback two".to_owned(),
                        fallback: true,
                        finish: false,
                        acted: false,
                        billing_segments: segments.clone(),
                    }),
                ]),
                ..Provider::default()
            };
            let mut executor = executor(provider, Billing::default(), Messenger::default());
            assert!(executor.execute(&task("es"), "task123:1000").is_ok());
            let (_, billing, _, _) = executor.parts();
            if segments.is_empty() {
                assert_eq!(
                    billing.refunds,
                    [("task123:1000".to_owned(), "task_fallback")]
                );
            } else {
                assert_eq!(billing.settlements[0].2, "task_fallback_provider_usage");
                assert_eq!(billing.settlements[0].1.len(), 2);
            }
        }
    }

    #[test]
    fn provider_and_empty_failures_finalize_billing_without_scheduler_retry() {
        let provider = Provider {
            replies: VecDeque::from([Err(TaskProviderFailure::new(
                "provider unavailable",
                vec![json!({"attempt": "partial"})],
            ))]),
            ..Provider::default()
        };
        let mut failed = executor(provider, Billing::default(), Messenger::default());
        assert_eq!(
            failed.execute(&task("es"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (_, billing, _, diagnostics) = failed.parts();
        assert!(billing.refunds.is_empty());
        assert_eq!(billing.settlements[0].2, "task_error_provider_usage");
        assert_eq!(billing.settlements[0].1, [json!({"attempt": "partial"})]);
        assert_eq!(diagnostics.0[0].1, "provider");
        assert_eq!(
            failed.parts().2.messages,
            [(
                "-100123".to_owned(),
                "synthetic-user, no pude ejecutar la tarea «synthetic task»:\nprovider unavailable"
                    .to_owned()
            )]
        );

        let provider = Provider {
            replies: VecDeque::from([Err(TaskProviderFailure::new(
                "provider unavailable",
                Vec::new(),
            ))]),
            ..Provider::default()
        };
        let mut unused = executor(provider, Billing::default(), Messenger::default());
        assert!(unused.execute(&task("es"), "task123:1000").is_ok());
        assert_eq!(unused.parts().1.refunds[0].1, "task_error");

        let provider = Provider {
            replies: VecDeque::from([
                Ok(TaskProviderReply {
                    poll: None,
                    text: String::new(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
                Ok(TaskProviderReply {
                    poll: None,
                    text: "   ".to_owned(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
            ]),
            ..Provider::default()
        };
        let mut empty = executor(provider, Billing::default(), Messenger::default());
        assert!(empty.execute(&task("es"), "task123:1000").is_ok());
        assert_eq!(empty.parts().1.refunds[0].1, "task_empty");
        assert_eq!(
            empty.parts().2.messages[0].1,
            "synthetic-user, no pude ejecutar la tarea «synthetic task»:\nla IA devolvió una respuesta vacía"
        );
    }

    #[test]
    fn failure_notices_are_delivered_once_and_retried_like_replies() {
        let provider = Provider {
            replies: VecDeque::from([Err(TaskProviderFailure::new(
                "provider unavailable",
                Vec::new(),
            ))]),
            ..Provider::default()
        };
        let messenger = Messenger {
            fail: true,
            ..Messenger::default()
        };
        let mut failing = executor(provider, Billing::default(), messenger);
        let english = task("en");
        assert!(matches!(
            failing.execute(&english, "task123:1000"),
            Err(NativeTaskExecutorError::Delivery { .. })
        ));
        failing.messenger.fail = false;
        assert_eq!(
            failing.execute(&english, "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, _) = failing.parts();
        assert_eq!(provider.prompts.len(), 1);
        assert_eq!(billing.refunds.len(), 1);
        assert_eq!(messenger.messages.len(), 2);
        assert_eq!(
            messenger.messages[1].1,
            "synthetic-user, I could not run the task “synthetic task”:\nprovider unavailable"
        );
        assert_eq!(
            failing.execute(&english, "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(failing.parts().2.messages.len(), 2);

        let provider = Provider {
            replies: VecDeque::from([
                Ok(TaskProviderReply {
                    poll: None,
                    text: String::new(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
                Ok(TaskProviderReply {
                    poll: None,
                    text: String::new(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
            ]),
            ..Provider::default()
        };
        let mut empty = executor(provider, Billing::default(), Messenger::default());
        assert!(empty.execute(&english, "task123:1000").is_ok());
        assert_eq!(
            empty.parts().2.messages[0].1,
            "synthetic-user, I could not run the task “synthetic task”:\nthe AI returned an empty reply"
        );
    }

    #[test]
    fn validation_user_identity_delivery_and_billing_failures_are_explicit() {
        let mut invalid = task("es");
        invalid.user_name.clear();
        let mut validation_executor = executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
        );
        assert_eq!(
            validation_executor.execute(&invalid, "task123:1000"),
            Ok(TaskExecutionDisposition::Retry)
        );

        let mut unidentified = task("en");
        unidentified.user_id = None;
        assert_eq!(
            validation_executor.execute(&unidentified, "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert!(
            validation_executor.parts().2.messages[0]
                .1
                .contains("I could not identify your user")
        );

        let messenger = Messenger {
            fail: true,
            ..Messenger::default()
        };
        let mut delivery = executor(Provider::default(), Billing::default(), messenger);
        assert_eq!(
            delivery.execute(&task("es"), "task123:1000"),
            Err(NativeTaskExecutorError::Delivery {
                message: "delivery failed".to_owned()
            })
        );
        assert_eq!(delivery.parts().3.0[0].1, "delivery");

        let billing = Billing {
            fail_settlement: true,
            ..Billing::default()
        };
        let mut settlement = executor(Provider::default(), billing, Messenger::default());
        assert!(settlement.execute(&task("es"), "task123:1000").is_err());
    }

    #[test]
    fn failure_notice_quotes_only_the_start_of_a_long_task() {
        let mut long = task("es");
        long.text = "reportar cómo vienen las elecciones de brasil en polymarket".to_owned();
        assert_eq!(
            execute_failed(&long, "saldo insuficiente"),
            "synthetic-user, no pude ejecutar la tarea «reportar cómo vienen las elecciones de…»:\nsaldo insuficiente"
        );
        long.text = "x".repeat(50);
        assert!(execute_failed(&long, "e").contains(&format!("«{}…»", "x".repeat(40))));
        long.text = "reportar cómo vienen las elecciones de brasil en polymarket".to_owned();
        long.locale = "en".to_owned();
        assert_eq!(
            execute_failed(&long, "no credit"),
            "synthetic-user, I could not run the task “reportar cómo vienen las elecciones de…”:\nno credit"
        );
    }

    #[test]
    fn cleanup_matches_markdown_and_numbered_spacing_contract() {
        assert_eq!(
            clean_task_response("Gordo: **hola**\n## titulo"),
            "hola\ntitulo"
        );
        assert_eq!(
            clean_task_response("1. noticia\ndetalle\n\n2. noticia\ndetalle"),
            "1. noticia\ndetalle\n\n2. noticia\ndetalle"
        );
        assert_eq!(
            clean_task_response("intro\n\n1. uno\n2. dos\n1.5 kg\nfin. ok"),
            "intro\n\n1. uno\n\n2. dos\n1.5 kg\nfin. ok"
        );
    }

    #[test]
    fn stderr_diagnostics_use_a_single_task_scoped_line() {
        assert_eq!(
            diagnostic_line("task123", "delivery", "synthetic outage"),
            "scheduled task task123 delivery: synthetic outage"
        );
        let mut diagnostics = super::StderrTaskDiagnostics;
        diagnostics.record("task123", "delivery", "synthetic outage");
    }

    #[test]
    fn unidentified_payer_notice_failure_is_recorded_but_not_retried() {
        let mut executor = executor(
            Provider::default(),
            Billing::default(),
            Messenger {
                fail: true,
                ..Messenger::default()
            },
        );
        let mut anonymous = task("es");
        anonymous.user_id = None;
        assert_eq!(
            executor.execute(&anonymous, "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let (provider, billing, messenger, diagnostics) = executor.parts();
        assert!(provider.prompts.is_empty());
        assert!(billing.reserve_ids.is_empty());
        assert_eq!(
            messenger.messages[0].1,
            "synthetic-user, no pude ejecutar la tarea «synthetic task»:\nNo pude identificar tu usuario para cobrar la tarea"
        );
        assert_eq!(
            diagnostics.0,
            [(
                "task123".to_owned(),
                "delivery",
                "delivery failed".to_owned()
            )]
        );
    }

    fn journal_executor(
        provider: Provider,
        billing: Billing,
        messenger: Messenger,
        journal: Journal,
    ) -> NativeTaskExecutor<Provider, Billing, Messenger, Journal, Diagnostics> {
        NativeTaskExecutor::new(
            provider,
            billing,
            messenger,
            journal,
            Diagnostics::default(),
        )
    }

    fn failing_save(save: usize) -> Journal {
        Journal {
            failing_save: Some(save),
            ..Journal::default()
        }
    }

    fn journal_failure(
        stage: &'static str,
    ) -> Result<TaskExecutionDisposition, NativeTaskExecutorError> {
        Err(NativeTaskExecutorError::Journal {
            stage,
            message: "journal full".to_owned(),
        })
    }

    #[test]
    fn journal_failures_stop_before_unrecorded_side_effects() {
        let mut unreadable = journal_executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
            Journal {
                fail_load: true,
                ..Journal::default()
            },
        );
        assert_eq!(
            unreadable.execute(&task("en"), "task123:1000"),
            Err(NativeTaskExecutorError::Journal {
                stage: "load",
                message: "journal unavailable".to_owned(),
            })
        );
        let (provider, billing, _, _) = unreadable.parts();
        assert!(provider.prompts.is_empty());
        assert!(billing.reserve_ids.is_empty());

        let mut unwritable = journal_executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
            failing_save(1),
        );
        assert_eq!(
            unwritable.execute(&task("en"), "task123:1000"),
            journal_failure("save_provider_result")
        );
        let (_, billing, messenger, _) = unwritable.parts();
        assert!(billing.settlements.is_empty());
        assert!(messenger.messages.is_empty());
    }

    #[test]
    fn every_journal_checkpoint_reports_its_own_stage() {
        let provider_error = || Provider {
            replies: VecDeque::from([Err(TaskProviderFailure::new("provider down", Vec::new()))]),
            ..Provider::default()
        };
        let empty = || Provider {
            replies: VecDeque::from([
                Ok(TaskProviderReply {
                    poll: None,
                    text: " ".to_owned(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
                Ok(TaskProviderReply {
                    poll: None,
                    text: String::new(),
                    fallback: false,
                    finish: false,
                    acted: false,
                    billing_segments: Vec::new(),
                }),
            ]),
            ..Provider::default()
        };
        let failing_messenger = || Messenger {
            fail: true,
            ..Messenger::default()
        };
        let cases = [
            (
                provider_error(),
                Messenger::default(),
                1,
                "save_provider_failure",
            ),
            (empty(), Messenger::default(), 1, "save_empty_result"),
            (Provider::default(), Messenger::default(), 2, "save_billing"),
            (
                Provider::default(),
                Messenger::default(),
                3,
                "save_delivery",
            ),
            (
                Provider::default(),
                failing_messenger(),
                3,
                "save_delivery_failure",
            ),
        ];
        for (provider, messenger, save, stage) in cases {
            let mut executor =
                journal_executor(provider, Billing::default(), messenger, failing_save(save));
            assert_eq!(
                executor.execute(&task("en"), "task123:1000"),
                journal_failure(stage)
            );
        }
    }

    #[test]
    fn reservation_and_refund_failures_are_billing_errors() {
        let mut unreserved = journal_executor(
            Provider::default(),
            Billing {
                reserve: VecDeque::from([Err("ledger offline")]),
                ..Billing::default()
            },
            Messenger::default(),
            Journal::default(),
        );
        assert_eq!(
            unreserved.execute(&task("en"), "task123:1000"),
            Err(NativeTaskExecutorError::Billing {
                stage: "reserve",
                message: "ledger offline".to_owned(),
            })
        );
        assert!(unreserved.parts().0.prompts.is_empty());

        let mut unrefunded = journal_executor(
            Provider {
                replies: VecDeque::from([Err(TaskProviderFailure::new(
                    "provider down",
                    Vec::new(),
                ))]),
                ..Provider::default()
            },
            Billing {
                fail_refund: true,
                ..Billing::default()
            },
            Messenger::default(),
            Journal::default(),
        );
        assert_eq!(
            unrefunded.execute(&task("en"), "task123:1000"),
            Err(NativeTaskExecutorError::Billing {
                stage: "refund",
                message: "refund failed".to_owned(),
            })
        );
        let saved = unrefunded.journal.states.get("task123:1000");
        assert!(saved.is_some_and(|state| !state.billing_finalized));
    }

    #[test]
    fn saved_unsuccessful_results_with_usage_surface_settlement_failures() {
        for kind in [
            TaskExecutionKind::Fallback,
            TaskExecutionKind::ProviderError,
            TaskExecutionKind::Empty,
        ] {
            let saved = TaskExecutionState {
                poll: None,
                poll_attempted: false,
                poll_delivery_attempts: 0,
                finish: false,
                poll_retry_at: None,
                response: None,
                billing_segments: vec![json!({"kind": "chat"})],
                kind,
                billing_finalized: false,
                delivered: true,
                delivery_attempts: 0,
            };
            let mut executor = NativeTaskExecutor::new(
                Provider::default(),
                Billing {
                    fail_settlement: true,
                    ..Billing::default()
                },
                Messenger::default(),
                Journal {
                    states: HashMap::from([("task123:1000".to_owned(), saved.clone())]),
                    ..Journal::default()
                },
                Diagnostics::default(),
            );
            assert_eq!(
                executor.execute(&task("en"), "task123:1000"),
                Err(NativeTaskExecutorError::Billing {
                    stage: "settle",
                    message: "settlement failed".to_owned(),
                }),
                "{kind:?}"
            );
            assert_eq!(executor.journal.states.get("task123:1000"), Some(&saved));
            let (provider, billing, _, _) = executor.parts();
            assert!(provider.prompts.is_empty());
            assert!(billing.refunds.is_empty());
        }
    }

    fn poll_reply(text: &str) -> Provider {
        Provider {
            replies: VecDeque::from([Ok(TaskProviderReply {
                text: text.to_owned(),
                poll: Some(PollRequest {
                    question: "Encontrás una billetera. ¿Qué hacés?".to_owned(),
                    options: vec!["Devolverla".to_owned(), "Quedártela".to_owned()],
                    anonymous: false,
                    multiple_answers: false,
                }),
                fallback: false,
                finish: false,
                acted: false,
                billing_segments: vec![json!({"kind": "chat"})],
            })]),
            ..Provider::default()
        }
    }

    #[test]
    fn scheduled_polls_are_saved_billed_delivered_and_not_repeated() {
        for text in ["", "un dilema ficticio"] {
            let mut executor = executor(poll_reply(text), Billing::default(), Messenger::default());
            let task = task("es");
            for _ in 0..2 {
                assert_eq!(
                    executor.execute(&task, "task123:1000"),
                    Ok(TaskExecutionDisposition::Complete)
                );
            }
            let state = executor
                .journal
                .states
                .get("task123:1000")
                .expect("saved state");
            assert!(state.poll_attempted);
            assert!(state.poll.is_some());
            assert_eq!(state.response.is_some(), !text.is_empty());
            let (provider, billing, messenger, _) = executor.parts();
            assert_eq!(provider.prompts.len(), 1);
            assert_eq!(billing.settlements.len(), 1);
            assert_eq!(billing.refunds.len(), 0);
            assert_eq!(messenger.polls.len(), 1);
            assert_eq!(messenger.polls[0].0, task.chat_id);
            assert_eq!(messenger.messages.len(), usize::from(!text.is_empty()));
        }
    }

    #[test]
    fn poll_send_failure_is_reported_once_without_retrying() {
        let mut executor = executor(
            poll_reply(""),
            Billing::default(),
            Messenger {
                fail_poll: true,
                ..Messenger::default()
            },
        );
        for _ in 0..2 {
            assert_eq!(
                executor.execute(&task("es"), "task123:1000"),
                Ok(TaskExecutionDisposition::Complete)
            );
        }
        assert_eq!(executor.parts().2.polls.len(), 1);
        assert_eq!(executor.parts().2.messages.len(), 1);
        assert!(
            executor.parts().2.messages[0]
                .1
                .contains("poll delivery failed")
        );
        assert_eq!(executor.parts().3.0[0].1, "poll_delivery");
    }

    #[test]
    fn polls_wait_for_billing_text_delivery_and_durable_attempt_marker() {
        // The fourth save follows provider output, billing and text delivery.
        let mut executor = journal_executor(
            poll_reply("context"),
            Billing::default(),
            Messenger::default(),
            Journal {
                failing_save: Some(4),
                ..Journal::default()
            },
        );
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            journal_failure("save_poll_attempt")
        );
        assert!(executor.parts().2.polls.is_empty());
        assert_eq!(executor.parts().2.messages.len(), 1);
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(executor.parts().2.messages.len(), 1);
        assert_eq!(executor.parts().2.polls.len(), 1);
        assert_eq!(executor.parts().0.prompts.len(), 1);

        let mut billing_failure = super::NativeTaskExecutor::new(
            poll_reply(""),
            Billing {
                fail_settlement: true,
                ..Billing::default()
            },
            Messenger::default(),
            Journal::default(),
            Diagnostics::default(),
        );
        assert!(
            billing_failure
                .execute(&task("en"), "task123:1000")
                .is_err()
        );
        assert!(billing_failure.parts().2.polls.is_empty());
        billing_failure.billing.fail_settlement = false;
        assert_eq!(
            billing_failure.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(billing_failure.parts().2.polls.len(), 1);

        let mut text_failure = super::NativeTaskExecutor::new(
            poll_reply("context"),
            Billing::default(),
            Messenger {
                fail: true,
                ..Messenger::default()
            },
            Journal::default(),
            Diagnostics::default(),
        );
        assert!(text_failure.execute(&task("en"), "task123:1000").is_err());
        assert!(text_failure.parts().2.polls.is_empty());
        text_failure.messenger.fail = false;
        assert_eq!(
            text_failure.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(text_failure.parts().2.polls.len(), 1);
    }

    #[test]
    fn abandoned_poll_context_text_still_delivers_the_poll() {
        let mut executor = executor(
            poll_reply("context"),
            Billing::default(),
            Messenger {
                fail: true,
                ..Messenger::default()
            },
        );
        for _ in 1..super::MAX_DELIVERY_ATTEMPTS {
            assert!(executor.execute(&task("en"), "task123:1000").is_err());
            assert!(executor.parts().2.polls.is_empty());
        }
        for _ in 0..2 {
            assert_eq!(
                executor.execute(&task("en"), "task123:1000"),
                Ok(TaskExecutionDisposition::Complete)
            );
        }
        let (provider, billing, messenger, _) = executor.parts();
        assert_eq!(provider.prompts.len(), 1);
        assert_eq!(billing.settlements.len(), 1);
        assert_eq!(messenger.polls.len(), 1);
    }

    #[test]
    fn restart_after_poll_attempt_does_not_send_again_and_old_states_still_load() {
        let old: TaskExecutionState = serde_json::from_value(json!({
            "response": "saved answer", "billing_segments": [], "kind": "success",
            "billing_finalized": true, "delivered": true
        }))
        .expect("old journal state");
        assert!(old.poll.is_none());
        assert!(!old.poll_attempted);
        assert_eq!(old.delivery_attempts, 0);

        let mut first = executor(poll_reply(""), Billing::default(), Messenger::default());
        assert_eq!(
            first.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        let serialized = serde_json::to_string(
            first
                .journal
                .states
                .get("task123:1000")
                .expect("saved state"),
        )
        .expect("serialize");
        let state: TaskExecutionState = serde_json::from_str(&serialized).expect("deserialize");
        let mut restarted = journal_executor(
            Provider::default(),
            Billing::default(),
            Messenger::default(),
            Journal {
                states: HashMap::from([("task123:1000".to_owned(), state)]),
                ..Journal::default()
            },
        );
        assert_eq!(
            restarted.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert!(restarted.parts().0.prompts.is_empty());
        assert!(restarted.parts().1.settlements.is_empty());
        assert!(restarted.parts().2.polls.is_empty());
    }
    #[test]
    fn explicit_rate_limits_retry_the_saved_poll_without_repeating_ai_billing_or_text() {
        let mut executor = executor(
            poll_reply("context"),
            Billing::default(),
            Messenger {
                rate_limited: true,
                ..Messenger::default()
            },
        );
        executor = executor.with_clock(|| 1_000);
        assert!(executor.execute(&task("en"), "task123:1000").is_err());
        let state = executor
            .journal
            .states
            .get("task123:1000")
            .expect("saved state");
        assert!(!state.poll_attempted);
        assert_eq!(state.poll_delivery_attempts, 1);
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Retry)
        );
        assert_eq!(executor.parts().2.polls.len(), 1);
        executor.now = || 1_060;
        executor.messenger.rate_limited = false;
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(executor.parts().0.prompts.len(), 1);
        assert_eq!(executor.parts().1.settlements.len(), 1);
        assert_eq!(executor.parts().2.messages.len(), 1);
        assert_eq!(executor.parts().2.polls.len(), 2);
        assert_eq!(
            executor.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(executor.parts().2.polls.len(), 2);
    }

    #[test]
    fn rate_limit_retries_are_bounded_and_retry_markers_must_be_persisted() {
        let mut limited = executor(
            poll_reply(""),
            Billing::default(),
            Messenger {
                rate_limited: true,
                ..Messenger::default()
            },
        );
        limited.now = || 1_000;
        for index in 0..2 {
            limited.now = if index == 0 { || 1_000 } else { || 1_060 };
            assert!(limited.execute(&task("en"), "task123:1000").is_err());
        }
        limited.now = || 1_120;
        for _ in 0..2 {
            assert_eq!(
                limited.execute(&task("en"), "task123:1000"),
                Ok(TaskExecutionDisposition::Complete)
            );
        }
        assert_eq!(limited.parts().2.polls.len(), 3);
        assert_eq!(limited.parts().2.messages.len(), 1);

        let mut persistence_failure = journal_executor(
            poll_reply(""),
            Billing::default(),
            Messenger {
                rate_limited: true,
                ..Messenger::default()
            },
            Journal {
                failing_save: Some(4),
                ..Journal::default()
            },
        )
        .with_clock(|| 1_000);
        assert_eq!(
            persistence_failure.execute(&task("en"), "task123:1000"),
            journal_failure("save_poll_retry")
        );
        assert_eq!(persistence_failure.parts().2.polls.len(), 1);
        persistence_failure.journal.failing_save = Some(5);
        assert_eq!(
            persistence_failure.execute(&task("en"), "task123:1000"),
            journal_failure("save_poll_retry")
        );
        assert_eq!(persistence_failure.parts().2.polls.len(), 1);
        persistence_failure.journal.failing_save = None;
        persistence_failure.now = || i64::MAX;
        persistence_failure.messenger.rate_limited = false;
        assert_eq!(
            persistence_failure.execute(&task("en"), "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(persistence_failure.parts().2.polls.len(), 2);
        assert_eq!(persistence_failure.parts().0.prompts.len(), 1);
        assert_eq!(persistence_failure.parts().1.settlements.len(), 1);
    }

    #[test]
    fn rate_limits_past_the_misfire_grace_report_the_failure_instead_of_retrying() {
        // Scheduled at 1000 with a 60-second Telegram delay: 1180 still fits,
        // 1181 would run after the scheduler skipped the occurrence.
        let clocks: [(fn() -> i64, bool); 2] = [(|| 1_180, true), (|| 1_181, false)];
        for (now, retried) in clocks {
            let mut executor = executor(
                poll_reply(""),
                Billing::default(),
                Messenger {
                    rate_limited: true,
                    ..Messenger::default()
                },
            )
            .with_clock(now);
            assert_eq!(
                executor.execute(&task("en"), "task123:1000").is_err(),
                retried
            );
            let messages = &executor.parts().2.messages;
            assert_eq!(messages.len(), usize::from(!retried));
            assert!(
                messages
                    .iter()
                    .all(|(_, text)| text.contains("poll delivery failed"))
            );
        }
        let mut unscheduled = executor(
            poll_reply(""),
            Billing::default(),
            Messenger {
                rate_limited: true,
                ..Messenger::default()
            },
        )
        .with_clock(|| 1_000);
        let mut task = task("en");
        task.next_run_at = None;
        assert_eq!(
            unscheduled.execute(&task, "task123:1000"),
            Ok(TaskExecutionDisposition::Complete)
        );
        assert_eq!(unscheduled.parts().2.messages.len(), 1);
    }
}
