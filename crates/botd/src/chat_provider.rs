//! Streaming chat rounds with partial-usage preservation.

use std::cell::Cell;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use bot_adapters::openrouter_chat::{
    ChatCompletionRequest, ChatGateway, ChatMessage, ChatRole, ChatStreamEvent, HttpRequest,
    OpenRouterChatError, OpenRouterPricingCache, OpenRouterStreamTransport, ReasoningConfig,
    ToolCall, ToolFunctionCall, stream_with,
};
use bot_core::ai_prompt::{PromptContent, PromptMessage, PromptRole};
use bot_core::ai_reserve::chat_output_token_limit;
use bot_core::chat_model::ChatModel;
use bot_core::provider_stream_policy::{
    ProviderStreamEvent, StreamToolCall, accumulate_stream_tool_calls,
};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::venice::VeniceOptions;

#[derive(Debug, Clone, PartialEq)]
pub struct ChatRoundResult {
    pub text: String,
    pub reasoning: String,
    pub reasoning_details: Vec<Value>,
    pub tool_calls: Vec<StreamToolCall>,
    pub finish_reason: Option<String>,
    pub billing_segment: Option<Value>,
}

impl ChatRoundResult {
    fn empty() -> Self {
        Self {
            text: String::new(),
            reasoning: String::new(),
            reasoning_details: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            billing_segment: None,
        }
    }
}

#[derive(Debug, Error)]
#[error("native AI stream failed: {source}")]
pub struct ChatRoundError {
    pub source: OpenRouterChatError,
    pub partial: Box<ChatRoundResult>,
}

#[derive(Default)]
struct ProviderRoundMetadata {
    generation_id: Option<String>,
    resolved_model: Option<String>,
    upstream_provider: Option<String>,
    service_tier: Option<String>,
    annotation_types: Vec<String>,
}

/// How long a round may reason before it shows any text or tool call. Past
/// this, the endpoint is usually crawling, and the user is left staring at
/// "thinking" for minutes; the round is cut so the tool loop can answer.
const THINKING_TIME_LIMIT: Duration = Duration::from_secs(45);

/// Streams chat rounds from OpenRouter, or from Venice for the uncensored
/// model.
pub struct OpenRouterChatStreamer<Transport> {
    transport: Transport,
    gateway: ChatGateway,
    api_key: String,
    base_url: String,
    model: String,
    pricing: Option<Arc<OpenRouterPricingCache>>,
    thinking_limit: Duration,
}

impl<Transport> OpenRouterChatStreamer<Transport> {
    #[must_use]
    pub fn new(transport: Transport, api_key: &str, base_url: &str, model: &str) -> Self {
        Self {
            transport,
            gateway: ChatGateway::OpenRouter,
            api_key: api_key.to_owned(),
            base_url: base_url.to_owned(),
            model: model.to_owned(),
            pricing: None,
            thinking_limit: THINKING_TIME_LIMIT,
        }
    }

    /// Streams the uncensored model from Venice.
    #[must_use]
    pub fn venice(transport: Transport, options: &VeniceOptions) -> Self {
        Self {
            gateway: ChatGateway::Venice,
            ..Self::new(
                transport,
                &options.api_key,
                &options.base_url,
                ChatModel::Uncensored.id(),
            )
        }
    }

    #[cfg(test)]
    fn with_thinking_limit(mut self, limit: Duration) -> Self {
        self.thinking_limit = limit;
        self
    }

    #[must_use]
    pub fn with_openrouter_pricing(mut self, pricing: Arc<OpenRouterPricingCache>) -> Self {
        self.pricing = Some(pricing);
        self
    }

    fn request(
        &self,
        messages: &[PromptMessage],
        tools: &[Value],
        answer_only: bool,
    ) -> Result<ChatCompletionRequest, OpenRouterChatError> {
        let mut request = ChatCompletionRequest::new(
            &self.model,
            messages.iter().map(openrouter_message).collect(),
        );
        if let Some(pricing) = self.pricing.as_ref() {
            pricing.apply_to_request(&mut request)?;
        }
        request.prefer_fast_providers();
        request.avoid_image_garbling_providers();
        request.tools = tools.to_vec();
        request.max_tokens = u64::try_from(chat_output_token_limit(&self.model)).ok();
        // Every round reasons at the provider's default depth. Rounds after a
        // tool result turn the fetched data into the reply, and at `low`
        // effort they misread it (a 24h move came out as "in one hour").
        // Reasoning stays enabled so tool-call reasoning details keep
        // round-tripping.
        request.reasoning = Some(ReasoningConfig {
            enabled: true,
            effort: None,
        });
        if answer_only {
            // The answer round must spend its output on the reply, so it
            // keeps reasoning short and may not start new tool calls.
            if !request.tools.is_empty() {
                request.tool_choice = Some("none".to_owned());
            }
            request.reasoning = Some(ReasoningConfig {
                enabled: true,
                effort: Some("low".to_owned()),
            });
        }
        request.stream = true;
        if self.gateway == ChatGateway::Venice {
            request.for_venice();
        }
        Ok(request)
    }
}

impl<Transport: OpenRouterStreamTransport> OpenRouterChatStreamer<Transport> {
    pub fn stream_round<F>(
        &self,
        messages: &[PromptMessage],
        tools: &[Value],
        mut on_text: F,
    ) -> Result<ChatRoundResult, ChatRoundError>
    where
        F: FnMut(&str) -> Result<(), OpenRouterChatError>,
    {
        self.stream_round_events(messages, tools, |event| match event {
            ProviderStreamEvent::ReasoningDelta(_) => Ok(()),
            ProviderStreamEvent::TextDelta(text) => on_text(&text),
        })
    }

    pub fn stream_round_events<F>(
        &self,
        messages: &[PromptMessage],
        tools: &[Value],
        mut on_event: F,
    ) -> Result<ChatRoundResult, ChatRoundError>
    where
        F: FnMut(ProviderStreamEvent) -> Result<(), OpenRouterChatError>,
    {
        self.stream_round_dyn(messages, tools, false, &mut on_event)
    }

    /// Streams a round that must answer in text: the tools stay declared so
    /// the history's tool calls remain valid, but `tool_choice` forbids new
    /// ones.
    pub fn stream_answer_round_events<F>(
        &self,
        messages: &[PromptMessage],
        tools: &[Value],
        mut on_event: F,
    ) -> Result<ChatRoundResult, ChatRoundError>
    where
        F: FnMut(ProviderStreamEvent) -> Result<(), OpenRouterChatError>,
    {
        self.stream_round_dyn(messages, tools, true, &mut on_event)
    }

    /// One non-generic streaming implementation shared by every event consumer.
    fn stream_round_dyn(
        &self,
        messages: &[PromptMessage],
        tools: &[Value],
        answer_only: bool,
        on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<(), OpenRouterChatError>,
    ) -> Result<ChatRoundResult, ChatRoundError> {
        let mut result = ChatRoundResult::empty();
        let request = match self.request(messages, tools, answer_only) {
            Ok(request) => request,
            Err(source) => {
                return Err(ChatRoundError {
                    source,
                    partial: Box::new(result),
                });
            }
        };
        let mut metadata = ProviderRoundMetadata::default();
        let mut usage = Map::new();
        let answering = Cell::new(false);
        let transport = ThinkingDeadline {
            inner: &self.transport,
            deadline: Instant::now() + self.thinking_limit,
            answering: &answering,
        };
        let stream_result = stream_with(
            &transport,
            &self.api_key,
            &self.base_url,
            &request,
            |event| {
                let ChatStreamEvent::Chunk(chunk) = event else {
                    return Ok(());
                };
                let reasoning = if !chunk.reasoning.is_empty() {
                    chunk.reasoning.clone()
                } else {
                    reasoning_details_text(&chunk.reasoning_details)
                };
                if !reasoning.is_empty() {
                    on_event(ProviderStreamEvent::ReasoningDelta(reasoning.clone()))?;
                    result.reasoning.push_str(&reasoning);
                }
                if !chunk.text.is_empty() || !chunk.tool_call_fragments.is_empty() {
                    answering.set(true);
                }
                if !chunk.text.is_empty() {
                    on_event(ProviderStreamEvent::TextDelta(chunk.text.clone()))?;
                    result.text.push_str(&chunk.text);
                }
                accumulate_reasoning_details(
                    &mut result.reasoning_details,
                    chunk.reasoning_details,
                );
                result.tool_calls = accumulate_stream_tool_calls(
                    std::mem::take(&mut result.tool_calls),
                    chunk.tool_call_fragments,
                );
                if chunk.finish_reason.is_some() {
                    result.finish_reason = chunk.finish_reason;
                }
                replace_nonempty(&mut metadata.generation_id, chunk.generation_id);
                replace_nonempty(&mut metadata.resolved_model, chunk.model);
                replace_nonempty(&mut metadata.upstream_provider, chunk.upstream_provider);
                replace_nonempty(&mut metadata.service_tier, chunk.service_tier);
                if !chunk.usage.is_empty() {
                    usage = chunk.usage;
                }
                metadata
                    .annotation_types
                    .extend(chunk.annotations.into_iter().filter_map(|annotation| {
                        annotation
                            .get("type")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    }));
                Ok(())
            },
        );
        result.billing_segment = provider_segment(
            self.gateway,
            &self.model,
            metadata,
            usage,
            stream_result.is_err(),
        );
        match stream_result {
            Ok(()) => Ok(result),
            Err(source) => Err(ChatRoundError {
                source,
                partial: Box::new(result),
            }),
        }
    }
}

/// Cuts a round that is still only reasoning past its deadline. It checks on
/// every received chunk, so keep-alive comments count too.
struct ThinkingDeadline<'a, Transport> {
    inner: &'a Transport,
    deadline: Instant,
    answering: &'a Cell<bool>,
}

impl<Transport: OpenRouterStreamTransport> OpenRouterStreamTransport
    for ThinkingDeadline<'_, Transport>
{
    fn post_stream(
        &self,
        request: &HttpRequest,
        on_bytes: &mut dyn FnMut(&[u8]) -> Result<(), OpenRouterChatError>,
    ) -> Result<(), OpenRouterChatError> {
        self.inner.post_stream(request, &mut |bytes| {
            if !self.answering.get() && Instant::now() >= self.deadline {
                return Err(OpenRouterChatError::ThinkingTimeout);
            }
            on_bytes(bytes)
        })
    }
}

fn replace_nonempty(target: &mut Option<String>, value: Option<String>) {
    if value.as_deref().is_some_and(|value| !value.is_empty()) {
        *target = value;
    }
}

fn provider_segment(
    gateway: ChatGateway,
    requested_model: &str,
    metadata: ProviderRoundMetadata,
    usage: Map<String, Value>,
    interrupted: bool,
) -> Option<Value> {
    if usage.is_empty() && metadata.generation_id.is_none() {
        return None;
    }
    let model = metadata
        .resolved_model
        .unwrap_or_else(|| requested_model.to_owned());
    let mut segment_metadata = Map::from_iter([("provider".to_owned(), json!(gateway.name()))]);
    if model != requested_model {
        segment_metadata.insert("requested_model".to_owned(), json!(requested_model));
    }
    insert_optional(
        &mut segment_metadata,
        "provider_generation_id",
        metadata.generation_id,
    );
    insert_optional(
        &mut segment_metadata,
        "upstream_provider",
        metadata.upstream_provider,
    );
    insert_optional(&mut segment_metadata, "service_tier", metadata.service_tier);
    // Only OpenRouter can be asked for a call's cost later.
    if gateway == ChatGateway::OpenRouter && (interrupted || usage.is_empty()) {
        segment_metadata.insert("provider_usage_pending".to_owned(), json!(true));
    }
    let citation_count = metadata
        .annotation_types
        .iter()
        .filter(|kind| kind.as_str() == "url_citation")
        .count();
    if citation_count > 0 {
        segment_metadata.insert(
            "web_search_citation_count".to_owned(),
            json!(citation_count),
        );
    }
    Some(json!({
        "kind": "chat",
        "model": model,
        "usage": usage,
        "source": gateway.name(),
        "metadata": segment_metadata,
    }))
}

fn insert_optional(metadata: &mut Map<String, Value>, key: &str, value: Option<String>) {
    if let Some(value) = value.filter(|value| !value.is_empty()) {
        metadata.insert(key.to_owned(), json!(value));
    }
}

fn openrouter_message(message: &PromptMessage) -> ChatMessage {
    let content = match &message.content {
        PromptContent::Text(text) => Some(Value::String(text.clone())),
        PromptContent::TextParts(parts) => Some(Value::Array(
            parts
                .iter()
                .map(|text| json!({"type": "text", "text": text}))
                .collect(),
        )),
        PromptContent::Image { text_parts, image } => {
            let mut parts = text_parts
                .iter()
                .map(|text| json!({"type": "text", "text": text}))
                .collect::<Vec<_>>();
            let data_uri = format!(
                "data:{};base64,{}",
                image.mime,
                BASE64_STANDARD.encode(image.bytes.as_ref())
            );
            parts.push(json!({
                "type": "image_url",
                "image_url": {"url": data_uri}
            }));
            Some(Value::Array(parts))
        }
        PromptContent::Empty => None,
    };
    let reasoning_details = message.reasoning_details.clone();
    let reasoning = if reasoning_details.is_empty() {
        message.reasoning.clone()
    } else {
        None
    };
    ChatMessage {
        role: match message.role {
            PromptRole::System => ChatRole::System,
            PromptRole::User => ChatRole::User,
            PromptRole::Assistant => ChatRole::Assistant,
            PromptRole::Tool => ChatRole::Tool,
        },
        content,
        reasoning,
        reasoning_details,
        reasoning_content: None,
        name: None,
        tool_call_id: message.tool_call_id.clone(),
        tool_calls: message
            .tool_calls
            .iter()
            .map(openrouter_tool_call)
            .collect(),
    }
}

// Text and summary deltas extend the preceding logical block. Opaque encrypted
// blocks must remain separate and in order, even when their indices are equal.
fn accumulate_reasoning_details(details: &mut Vec<Value>, fragments: Vec<Value>) {
    for fragment in fragments {
        let kind = fragment.get("type").and_then(Value::as_str);
        let previous = details.last_mut().filter(|previous| {
            matches!(kind, Some("reasoning.text" | "reasoning.summary"))
                && previous.get("type") == fragment.get("type")
                && ["id", "format", "index"].iter().all(|key| {
                    match (previous.get(key), fragment.get(key)) {
                        (Some(left), Some(right)) if !left.is_null() && !right.is_null() => {
                            left == right
                        }
                        _ => true,
                    }
                })
        });
        if let Some(Value::Object(previous)) = previous
            && let Some(fragment) = fragment.as_object()
        {
            for (key, value) in fragment {
                if matches!(key.as_str(), "text" | "summary" | "signature")
                    && let Some(delta) = value.as_str()
                {
                    let mut text = previous
                        .get(key)
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    text.push_str(delta);
                    previous.insert(key.clone(), Value::String(text));
                } else if !value.is_null() {
                    previous.insert(key.clone(), value.clone());
                }
            }
        } else {
            details.push(fragment);
        }
    }
}

fn reasoning_details_text(details: &[Value]) -> String {
    details
        .iter()
        .filter_map(|detail| {
            detail
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| detail.get("summary").and_then(Value::as_str))
        })
        .collect()
}

fn openrouter_tool_call(call: &bot_core::ai_prompt::PromptToolCall) -> ToolCall {
    ToolCall {
        id: call.id.clone(),
        call_type: call.call_type.clone(),
        function: ToolFunctionCall {
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::time::Duration;

    use bot_adapters::openrouter_chat::{
        HttpRequest, OpenRouterChatError, OpenRouterPricingCache, OpenRouterStreamTransport,
    };
    use bot_core::ai_prompt::{
        PromptContent, PromptImage, PromptMessage, PromptRole, PromptToolCall,
    };
    use bot_core::provider_stream_policy::ProviderStreamEvent;
    use serde_json::{Map, Value, json};

    use super::OpenRouterChatStreamer;
    use crate::venice::VeniceOptions;

    struct Transport {
        chunks: Vec<Vec<u8>>,
        failure: Option<OpenRouterChatError>,
        requests: RefCell<Vec<HttpRequest>>,
    }

    impl OpenRouterStreamTransport for Transport {
        fn post_stream(
            &self,
            request: &HttpRequest,
            on_bytes: &mut dyn FnMut(&[u8]) -> Result<(), OpenRouterChatError>,
        ) -> Result<(), OpenRouterChatError> {
            self.requests.borrow_mut().push(request.clone());
            for chunk in &self.chunks {
                on_bytes(chunk)?;
            }
            self.failure.clone().map_or(Ok(()), Err)
        }
    }

    fn stream_body(done: bool) -> Vec<Vec<u8>> {
        let mut body = [
            format!(
                "data: {}\n\n",
                json!({
                    "id": "generation-1",
                    "model": "resolved/model",
                    "provider": "SyntheticProvider",
                    "choices": [{"delta": {
                        "reasoning": "checking ",
                        "reasoning_details": [{"type": "reasoning.text", "text": "checking "}],
                        "content": "hello ",
                        "annotations": [{"type": "url_citation"}],
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "wea", "arguments": "{\"city\":"}
                        }]
                    }}]
                })
            ),
            format!(
                "data: {}\n\n",
                json!({
                    "choices": [{
                        "delta": {
                            "content": "world",
                            "tool_calls": [{
                                "index": 0,
                                "function": {"name": "ther", "arguments": "\"x\"}"}
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cost": "0.001"}
                })
            ),
        ]
        .concat();
        if done {
            body.push_str("data: [DONE]\n\n");
        }
        body.as_bytes().chunks(5).map(<[u8]>::to_vec).collect()
    }

    fn details_only_stream_body() -> Vec<Vec<u8>> {
        let body = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({
                "choices": [{"delta": {
                    "reasoning_details": [
                        {"type": "reasoning.summary", "summary": "checking "},
                        {"type": "reasoning.text", "text": "details"}
                    ],
                    "content": "answer"
                }}]
            })
        );
        body.as_bytes().chunks(5).map(<[u8]>::to_vec).collect()
    }

    fn messages() -> Vec<PromptMessage> {
        vec![
            PromptMessage::text(PromptRole::System, "system"),
            PromptMessage {
                role: PromptRole::User,
                content: PromptContent::TextParts(vec!["question".to_owned()]),
                tool_call_id: None,
                tool_calls: Vec::new(),
                reasoning: None,
                reasoning_details: Vec::new(),
            },
        ]
    }

    #[test]
    fn rounds_that_read_tool_results_keep_the_default_reasoning_depth()
    -> crate::test_env::TestResult {
        let provider = OpenRouterChatStreamer::new(
            Transport {
                chunks: stream_body(false),
                failure: None,
                requests: RefCell::new(Vec::new()),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        );
        let mut conversation = messages();
        conversation.push(PromptMessage {
            role: PromptRole::Tool,
            content: PromptContent::Text("Netanyahu 50.5% (24h +24)".to_owned()),
            tool_call_id: Some("call-1".to_owned()),
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        });
        let request = provider.request(&conversation, &[json!({"type": "function"})], false)?;
        assert_eq!(
            serde_json::to_value(&request.reasoning)?,
            json!({"enabled": true})
        );
        Ok(())
    }

    #[test]
    fn stream_round_accumulates_text_tools_and_billable_usage() -> crate::test_env::TestResult {
        let transport = Transport {
            chunks: stream_body(true),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        );
        let mut emitted = Vec::new();
        let result = provider.stream_round(&messages(), &[json!({"type": "function"})], |text| {
            emitted.push(text.to_owned());
            Ok(())
        });
        let result = result?;
        assert_eq!(result.text, "hello world");
        assert_eq!(result.reasoning, "checking ");
        assert_eq!(
            result.reasoning_details,
            [json!({
                "type": "reasoning.text",
                "text": "checking "
            })]
        );
        assert_eq!(emitted, ["hello ", "world"]);
        assert_eq!(result.tool_calls[0].name, "weather");
        assert_eq!(result.tool_calls[0].arguments, "{\"city\":\"x\"}");
        assert_eq!(result.finish_reason.as_deref(), Some("tool_calls"));
        let segment = result.billing_segment.unwrap_or(Value::Null);
        assert_eq!(segment["model"], "resolved/model");
        assert_eq!(segment["metadata"]["requested_model"], "requested/model");
        assert_eq!(
            segment["metadata"]["provider_generation_id"],
            "generation-1"
        );
        assert_eq!(segment["metadata"]["web_search_citation_count"], 1);
        assert_eq!(segment["usage"]["cost"], "0.001");
        let body: Value = serde_json::from_str(&provider.transport.requests.borrow()[0].body)
            .unwrap_or(Value::Null);
        assert_eq!(body["stream"], true);
        assert_eq!(body["reasoning"]["enabled"], true);
        assert!(body["reasoning"].get("effort").is_none());
        assert_eq!(body["messages"][1]["content"][0]["type"], "text");
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["provider"]["preferred_min_throughput"]["p90"], 30.0);
        assert_eq!(body["provider"]["preferred_max_latency"]["p90"], 5.0);
        Ok(())
    }

    /// Sends each SSE frame after a pause, like a slow provider.
    struct PacedTransport {
        frames: Vec<Value>,
        pause: Duration,
    }

    impl OpenRouterStreamTransport for PacedTransport {
        fn post_stream(
            &self,
            _request: &HttpRequest,
            on_bytes: &mut dyn FnMut(&[u8]) -> Result<(), OpenRouterChatError>,
        ) -> Result<(), OpenRouterChatError> {
            for (index, frame) in self.frames.iter().enumerate() {
                if index > 0 {
                    std::thread::sleep(self.pause);
                }
                on_bytes(format!("data: {frame}\n\n").as_bytes())?;
            }
            on_bytes(b"data: [DONE]\n\n")
        }
    }

    fn paced_provider(frames: Vec<Value>) -> OpenRouterChatStreamer<PacedTransport> {
        OpenRouterChatStreamer::new(
            PacedTransport {
                frames,
                pause: Duration::from_millis(60),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        )
        .with_thinking_limit(Duration::from_millis(30))
    }

    fn reasoning_frame(text: &str) -> Value {
        json!({"choices": [{"delta": {"reasoning": text}}]})
    }

    #[test]
    fn a_round_that_only_reasons_past_the_limit_is_cut() {
        let provider = paced_provider(vec![reasoning_frame("hmm "), reasoning_frame("still")]);
        let error = provider
            .stream_round_events(&messages(), &[], ignore_event)
            .err()
            .map(|error| (error.source, error.partial.reasoning));
        assert_eq!(
            error,
            Some((OpenRouterChatError::ThinkingTimeout, "hmm ".to_owned()))
        );
    }

    #[test]
    fn null_reasoning_fields_preserve_previous_fragment_values() {
        let mut details = Vec::new();
        super::accumulate_reasoning_details(
            &mut details,
            vec![json!({
                "type": "reasoning.text", "index": 0, "text": "first", "id": "provider-id"
            })],
        );
        super::accumulate_reasoning_details(
            &mut details,
            vec![json!({
                "type": "reasoning.text", "index": 0, "text": " second", "id": null
            })],
        );
        assert_eq!(
            details,
            [json!({
                "type": "reasoning.text", "index": 0, "text": "first second", "id": "provider-id"
            })]
        );
    }

    #[test]
    fn the_thinking_limit_stops_once_the_round_answers_or_calls_a_tool() {
        for first in [
            json!({"choices": [{"delta": {"content": "hola"}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {"name": "weather", "arguments": "{}"}
            }]}}]}),
        ] {
            let provider = paced_provider(vec![first, reasoning_frame("late")]);
            let round = provider.stream_round_events(&messages(), &[], ignore_event);
            assert!(round.is_ok(), "{round:?}");
        }
    }

    #[test]
    fn answer_round_keeps_tools_declared_but_forbids_calls() -> crate::test_env::TestResult {
        let provider = OpenRouterChatStreamer::new(
            Transport {
                chunks: stream_body(true),
                failure: None,
                requests: RefCell::new(Vec::new()),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        );
        let mut emitted = Vec::new();
        // Through the loop's trait, as the tool loop calls it.
        let result = crate::chat_tool_loop::ChatRoundStream::stream_answer_round_events(
            &provider,
            &messages(),
            &[json!({"type": "function"})],
            &mut |event| {
                emitted.push(event);
                Ok(())
            },
        );
        assert_eq!(
            result.ok().map(|round| round.text).as_deref(),
            Some("hello world")
        );
        assert!(emitted.contains(&ProviderStreamEvent::TextDelta("hello ".to_owned())));
        // Without tools the request has nothing to forbid, and a plain round
        // never sends a tool choice.
        let without_tools = provider.stream_answer_round_events(&messages(), &[], |_| Ok(()));
        assert!(without_tools.is_ok());
        let plain = provider.stream_round(&messages(), &[json!({"type": "function"})], ignore_text);
        assert!(plain.is_ok());

        let requests = provider.transport.requests.borrow();
        let bodies = requests
            .iter()
            .map(|request| serde_json::from_str::<Value>(&request.body).unwrap_or(Value::Null))
            .collect::<Vec<_>>();
        assert_eq!(bodies[0]["tool_choice"], "none");
        assert_eq!(bodies[0]["tools"][0]["type"], "function");
        assert_eq!(
            bodies[0]["reasoning"],
            json!({"enabled": true, "effort": "low"})
        );
        assert!(bodies[1].get("tool_choice").is_none());
        assert!(bodies[1].get("tools").is_none());
        assert_eq!(bodies[1]["reasoning"]["effort"], "low");
        assert!(bodies[2].get("tool_choice").is_none());
        assert!(bodies[2]["reasoning"].get("effort").is_none());
        Ok(())
    }

    #[test]
    fn pricing_lookup_failure_stops_streaming_before_transport_io() -> crate::test_env::TestResult {
        let transport = Transport {
            chunks: Vec::new(),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let pricing = Arc::new(OpenRouterPricingCache::new("synthetic-key", "not-a-url")?);
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        )
        .with_openrouter_pricing(pricing);

        let result = provider.stream_round(&messages(), &[], ignore_text);
        let error = result.err().ok_or("invalid pricing URL fails")?;
        assert_eq!(error.source, OpenRouterChatError::InvalidBaseUrl);
        assert!(error.partial.text.is_empty());
        assert!(provider.transport.requests.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn request_conversion_encodes_prompt_images_as_multimodal_content() {
        let transport = Transport {
            chunks: vec![b"data: [DONE]\n\n".to_vec()],
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid",
            "requested/model",
        );
        let messages = [PromptMessage {
            role: PromptRole::User,
            content: PromptContent::Image {
                text_parts: vec!["inspect this".to_owned()],
                image: PromptImage {
                    bytes: Arc::from(b"synthetic".to_vec()),
                    mime: "image/png".to_owned(),
                },
            },
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            reasoning_details: Vec::new(),
        }];

        assert!(provider.stream_round(&messages, &[], ignore_text).is_ok());
        let body = serde_json::from_str::<Value>(&provider.transport.requests.borrow()[0].body)
            .unwrap_or(Value::Null);
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(body["messages"][0]["content"][0]["text"], "inspect this");
        assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
        assert_eq!(body["provider"]["ignore"], serde_json::json!(["Relace"]));
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,c3ludGhldGlj"
        );
    }

    #[test]
    fn stream_round_events_exposes_reasoning_before_text_and_keeps_tool_context()
    -> crate::test_env::TestResult {
        let transport = Transport {
            chunks: stream_body(true),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        );
        let mut events = Vec::new();
        let result = provider.stream_round_events(&messages(), &[], |event| {
            events.push(event);
            Ok(())
        });
        let result = result?;

        assert_eq!(
            events[..3],
            [
                ProviderStreamEvent::ReasoningDelta("checking ".to_owned()),
                ProviderStreamEvent::TextDelta("hello ".to_owned()),
                ProviderStreamEvent::TextDelta("world".to_owned()),
            ]
        );
        assert_eq!(result.reasoning, "checking ");
        assert_eq!(result.text, "hello world");
        Ok(())
    }

    #[test]
    fn interrupted_round_returns_partial_text_and_reconcilable_usage() -> crate::test_env::TestResult
    {
        let transport = Transport {
            chunks: stream_body(false),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "key",
            "https://synthetic.invalid",
            "requested/model",
        );
        let result = provider.stream_round(&messages(), &[], ignore_text);
        let error = result.err().ok_or("interrupted round fails")?;
        assert_eq!(error.source, OpenRouterChatError::IncompleteStream);
        assert_eq!(error.partial.text, "hello world");
        let segment = error.partial.billing_segment.unwrap_or(Value::Null);
        assert_eq!(segment["metadata"]["provider_usage_pending"], true);
        assert_eq!(segment["usage"]["completion_tokens"], 4);
        Ok(())
    }

    #[test]
    fn consumer_failure_preserves_the_completed_prefix_without_fake_usage()
    -> crate::test_env::TestResult {
        let transport = Transport {
            chunks: stream_body(true),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "key",
            "https://synthetic.invalid",
            "requested/model",
        );
        let result = provider.stream_round(&messages(), &[], |_text| {
            Err(OpenRouterChatError::Stream("delivery stopped".to_owned()))
        });
        let error = result.err().ok_or("consumer failure stops round")?;
        assert_eq!(
            error.source,
            OpenRouterChatError::Stream("delivery stopped".to_owned())
        );
        assert_eq!(error.partial.text, "");
        assert!(error.partial.billing_segment.is_none());
        Ok(())
    }

    #[test]
    fn request_conversion_preserves_empty_content_roles_and_tool_calls() {
        let transport = Transport {
            chunks: vec![b"data: [DONE]\n\n".to_vec()],
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid",
            "requested/model",
        );
        let messages = [
            PromptMessage {
                role: PromptRole::Assistant,
                content: PromptContent::Empty,
                tool_call_id: None,
                tool_calls: vec![PromptToolCall {
                    id: "synthetic-call".to_owned(),
                    call_type: "function".to_owned(),
                    name: "calculate".to_owned(),
                    arguments: r#"{"expression":"2+2"}"#.to_owned(),
                }],
                reasoning: Some("checking".to_owned()),
                reasoning_details: vec![json!({"type": "reasoning.text", "text": "checking"})],
            },
            PromptMessage {
                role: PromptRole::Tool,
                content: PromptContent::Text("4".to_owned()),
                tool_call_id: Some("synthetic-call".to_owned()),
                tool_calls: Vec::new(),
                reasoning: None,
                reasoning_details: Vec::new(),
            },
        ];
        let result = provider.stream_round(&messages, &[], ignore_text);
        assert!(result.is_ok_and(|result| result.text.is_empty()));
        let body = serde_json::from_str::<Value>(&provider.transport.requests.borrow()[0].body)
            .unwrap_or(Value::Null);
        assert_eq!(body["messages"][0]["role"], "assistant");
        assert!(body["messages"][0]["content"].is_null());
        assert!(body["messages"][0].get("reasoning").is_none());
        assert_eq!(
            body["messages"][0]["reasoning_details"][0]["type"],
            "reasoning.text"
        );
        assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "synthetic-call");
        assert_eq!(body["messages"][1]["role"], "tool");
        assert_eq!(body["messages"][1]["tool_call_id"], "synthetic-call");
    }

    #[test]
    fn stream_round_events_exposes_textual_reasoning_details_without_legacy_field()
    -> crate::test_env::TestResult {
        let transport = Transport {
            chunks: details_only_stream_body(),
            failure: None,
            requests: RefCell::new(Vec::new()),
        };
        let provider = OpenRouterChatStreamer::new(
            transport,
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "requested/model",
        );
        let mut events = Vec::new();
        let result = provider.stream_round_events(&messages(), &[], |event| {
            events.push(event);
            Ok(())
        });
        let result = result?;

        assert_eq!(
            events,
            [
                ProviderStreamEvent::ReasoningDelta("checking details".to_owned()),
                ProviderStreamEvent::TextDelta("answer".to_owned()),
            ]
        );
        assert_eq!(result.reasoning, "checking details");
        Ok(())
    }
    #[test]
    fn streamed_reasoning_is_reassembled_for_the_tool_continuation() -> crate::test_env::TestResult
    {
        let fragments = vec![
            json!({"type":"reasoning.text","text":"check ","id":"text-1","index":0}),
            json!({"type":"reasoning.text","text":"the fixture","signature":"sig-","index":0}),
            json!({"type":"reasoning.text","signature":"end","index":0}),
            json!({"type":"reasoning.summary","summary":"checking ","index":0}),
            json!({"type":"reasoning.summary","summary":"schedule","index":0}),
            json!({"type":"reasoning.encrypted","data":"opaque-one","index":0}),
            json!({"type":"reasoning.encrypted","data":"opaque-two","index":0}),
            json!({"type":"reasoning.text","text":"new block","id":"text-2","index":0}),
            json!({"type":"reasoning.text","text":"separate block","id":"text-3","index":0}),
        ];
        let mut body = fragments
            .iter()
            .map(|detail| {
                format!(
                    "data: {}\n\n",
                    json!({
                        "choices":[{"delta":{"reasoning_details":[detail]}}]
                    })
                )
            })
            .collect::<String>();
        body.push_str("data: [DONE]\n\n");
        let provider = OpenRouterChatStreamer::new(
            Transport {
                chunks: vec![body.into_bytes()],
                failure: None,
                requests: RefCell::new(Vec::new()),
            },
            "synthetic-key",
            "https://synthetic.invalid/api/v1",
            "synthetic/model",
        );
        let round = provider.stream_round_events(&messages(), &[], ignore_event)?;
        let continuation = PromptMessage::assistant_tool_calls_with_reasoning(
            None,
            vec![],
            Some(round.reasoning),
            round.reasoning_details,
        );
        provider.stream_round(&[continuation], &[], ignore_text)?;
        let requests = provider.transport.requests.borrow();
        let body: Value = serde_json::from_str(&requests[1].body).unwrap_or(Value::Null);
        assert_eq!(
            body["messages"][0]["reasoning_details"],
            json!([
                {"type":"reasoning.text","text":"check the fixture","signature":"sig-end","id":"text-1","index":0},
                {"type":"reasoning.summary","summary":"checking schedule","index":0},
                {"type":"reasoning.encrypted","data":"opaque-one","index":0},
                {"type":"reasoning.encrypted","data":"opaque-two","index":0},
                {"type":"reasoning.text","text":"new block","id":"text-2","index":0},
                {"type":"reasoning.text","text":"separate block","id":"text-3","index":0}
            ])
        );
        assert!(body["messages"][0].get("reasoning").is_none());
        Ok(())
    }

    fn ignore_text(_text: &str) -> Result<(), OpenRouterChatError> {
        Ok(())
    }

    fn ignore_event(_event: ProviderStreamEvent) -> Result<(), OpenRouterChatError> {
        Ok(())
    }

    fn venice_provider(chunks: Vec<Vec<u8>>) -> OpenRouterChatStreamer<Transport> {
        OpenRouterChatStreamer::venice(
            Transport {
                chunks,
                failure: None,
                requests: RefCell::new(Vec::new()),
            },
            &VeniceOptions {
                api_key: "synthetic-venice-key".to_owned(),
                base_url: "https://venice.example.test/api/v1".to_owned(),
            },
        )
    }

    fn venice_frames(frames: &[Value]) -> Vec<Vec<u8>> {
        frames
            .iter()
            .map(|frame| format!("data: {frame}\n\n").into_bytes())
            .chain([b"data: [DONE]\n\n".to_vec()])
            .collect()
    }

    #[test]
    fn venice_rounds_send_its_own_request_and_bill_the_cost_it_reports()
    -> crate::test_env::TestResult {
        let provider = venice_provider(venice_frames(&[
            json!({
                "id": "chatcmpl-1",
                "model": "deepseek-v4-1-flash-1214-unrestricted",
                "choices": [{"delta": {"reasoning_content": "checking"}}]
            }),
            json!({"choices": [{"delta": {"content": "hola"}, "finish_reason": "stop"}]}),
            json!({
                "choices": [],
                "usage": {"prompt_tokens": 612, "completion_tokens": 146},
                "cost": {"usd": 0.000_2, "diem": 0}
            }),
        ]));
        let mut conversation = messages();
        conversation[1].reasoning = Some("earlier thought".to_owned());
        let result = provider.stream_round(&conversation, &[], |_text| Ok(()))?;

        assert_eq!(result.text, "hola");
        assert_eq!(result.reasoning, "checking");
        assert_eq!(
            result.billing_segment,
            Some(json!({
                "kind": "chat",
                "model": "deepseek-v4-1-flash-1214-unrestricted",
                "usage": {"prompt_tokens": 612, "completion_tokens": 146, "cost": "0.000200000000"},
                "source": "venice",
                "metadata": {
                    "provider": "venice",
                    "provider_generation_id": "chatcmpl-1"
                }
            }))
        );
        let request = &provider.transport.requests.borrow()[0];
        assert_eq!(
            request.url,
            "https://venice.example.test/api/v1/chat/completions"
        );
        assert_eq!(request.bearer_token, "synthetic-venice-key");
        let body: Value = serde_json::from_str(&request.body)?;
        assert_eq!(body["model"], "deepseek-v4-1-flash-1214-unrestricted");
        assert_eq!(body["max_tokens"], 8_192);
        assert_eq!(body["stream"], true);
        assert_eq!(
            body["venice_parameters"],
            json!({"include_venice_system_prompt": false})
        );
        assert!(body.get("provider").is_none());
        assert_eq!(body["messages"][1]["reasoning_content"], "earlier thought");
        Ok(())
    }

    #[test]
    fn an_interrupted_venice_round_does_not_wait_for_a_cost_nobody_can_look_up()
    -> crate::test_env::TestResult {
        let mut provider = venice_provider(vec![
            b"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"ho\"}}]}\n\n"
                .to_vec(),
        ]);
        provider.transport.failure = Some(OpenRouterChatError::IncompleteStream);
        let error = provider
            .stream_round(&messages(), &[], |_text| Ok(()))
            .err()
            .ok_or("the round fails")?;
        assert_eq!(error.partial.text, "ho");
        assert_eq!(
            error.partial.billing_segment,
            Some(json!({
                "kind": "chat",
                "model": "deepseek-v4-1-flash-1214-unrestricted",
                "usage": {},
                "source": "venice",
                "metadata": {
                    "provider": "venice",
                    "provider_generation_id": "chatcmpl-1"
                }
            }))
        );
        Ok(())
    }

    #[test]
    fn only_openrouter_calls_with_unknown_usage_wait_for_their_cost() {
        let usage = Map::from_iter([("cost".to_owned(), json!(0.000_1))]);
        for (gateway, usage, interrupted, pending) in [
            (super::ChatGateway::OpenRouter, usage.clone(), false, false),
            (super::ChatGateway::OpenRouter, usage.clone(), true, true),
            (super::ChatGateway::OpenRouter, Map::new(), false, true),
            (super::ChatGateway::Venice, usage, true, false),
            (super::ChatGateway::Venice, Map::new(), false, false),
        ] {
            let metadata = super::ProviderRoundMetadata {
                generation_id: Some("generation-9".to_owned()),
                ..super::ProviderRoundMetadata::default()
            };
            let segment =
                super::provider_segment(gateway, "requested/model", metadata, usage, interrupted)
                    .unwrap_or(Value::Null);
            assert_eq!(
                segment["metadata"]["provider_usage_pending"] == true,
                pending,
                "{segment}"
            );
        }
    }

    #[test]
    fn segments_without_a_resolved_model_are_billed_to_the_requested_model() {
        let metadata = super::ProviderRoundMetadata {
            generation_id: Some("generation-9".to_owned()),
            ..super::ProviderRoundMetadata::default()
        };
        let segment = super::provider_segment(
            super::ChatGateway::OpenRouter,
            "requested/model",
            metadata,
            Map::new(),
            true,
        )
        .unwrap_or(Value::Null);
        assert_eq!(segment["model"], "requested/model");
        assert!(segment["metadata"].get("requested_model").is_none());
        assert_eq!(
            segment["metadata"]["provider_generation_id"],
            "generation-9"
        );
    }
}
