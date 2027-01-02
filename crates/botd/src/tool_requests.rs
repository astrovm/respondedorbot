//! Validation of provider tool arguments into typed external requests.

use std::collections::BTreeMap;

use bot_adapters::web_fetch::normalize_http_url;
use bot_core::image_model::{AutoImageModel, ResolvedImageModel};
use bot_core::locale::Locale;
use bot_core::media_reply::CAPTION_MAX_CHARS;
use bot_core::polls::{MAX_POLL_OPTIONS, PollRequest};
use serde_json::Value;

use crate::chat_tool_loop::{ConcurrentToolCall, ToolExecutionResult};
use crate::native_tools::{NativeTool, NativeToolPorts};
use crate::tool_output;

#[derive(Debug, Clone, PartialEq)]
pub enum ExternalToolRequest {
    CryptoPrices {
        query: String,
    },
    WebFetch {
        url: String,
        render: bool,
    },
    WebSearch {
        query: String,
    },
    TaskSet {
        text: String,
        delay_seconds: Option<i64>,
        interval_seconds: Option<i64>,
        trigger_config: Option<Value>,
    },
    TaskList,
    TaskCancel {
        task_id: String,
    },
    GetChatMembers,
    StockPrices {
        query: String,
    },
    RandomChoice {
        request: String,
    },
    DollarRates {
        timeframe: String,
    },
    Weather {
        location: String,
    },
    HackerNews {
        limit: u8,
    },
    Polymarket {
        query: String,
    },
    CreatePoll(PollRequest),
    GetPolls,
    SendMedia {
        url: String,
        caption: String,
    },
    PageScreenshot {
        url: String,
        full_page: bool,
        caption: String,
    },
    GenerateImage {
        prompt: String,
        aspect_ratio: Option<String>,
        /// Start from the photo in the message or the one it replies to.
        edit_photo: bool,
        caption: String,
        /// Optional low-cost model picked by the chat in Auto mode.
        model: Option<AutoImageModel>,
    },
    BotCapabilities,
}

impl ExternalToolRequest {
    #[must_use]
    pub const fn tool(&self) -> NativeTool {
        match self {
            Self::CryptoPrices { .. } => NativeTool::CryptoPrices,
            Self::WebFetch { .. } => NativeTool::WebFetch,
            Self::WebSearch { .. } => NativeTool::WebSearch,
            Self::TaskSet { .. } => NativeTool::TaskSet,
            Self::TaskList => NativeTool::TaskList,
            Self::TaskCancel { .. } => NativeTool::TaskCancel,
            Self::GetChatMembers => NativeTool::GetChatMembers,
            Self::StockPrices { .. } => NativeTool::StockPrices,
            Self::RandomChoice { .. } => NativeTool::RandomChoice,
            Self::DollarRates { .. } => NativeTool::DollarRates,
            Self::Weather { .. } => NativeTool::Weather,
            Self::HackerNews { .. } => NativeTool::HackerNews,
            Self::Polymarket { .. } => NativeTool::Polymarket,
            Self::CreatePoll(_) => NativeTool::CreatePoll,
            Self::GetPolls => NativeTool::GetPolls,
            Self::SendMedia { .. } => NativeTool::SendMedia,
            Self::PageScreenshot { .. } => NativeTool::PageScreenshot,
            Self::GenerateImage { .. } => NativeTool::GenerateImage,
            Self::BotCapabilities => NativeTool::BotCapabilities,
        }
    }
}

pub trait ExternalToolServices {
    fn is_available(&self, tool: NativeTool) -> bool;

    fn execute(&mut self, request: ExternalToolRequest, tool_call_id: &str) -> ToolExecutionResult;

    /// See [`crate::chat_tool_loop::NativeToolRuntime::concurrent_call`].
    fn concurrent(
        &mut self,
        _request: ExternalToolRequest,
        _tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        None
    }
}

pub trait ExternalToolExecutor {
    fn execute(&mut self, request: ExternalToolRequest, tool_call_id: &str) -> ToolExecutionResult;

    /// Only read-only executors override this; anything with side effects
    /// keeps running sequentially through `execute`.
    fn concurrent(
        &mut self,
        _request: ExternalToolRequest,
        _tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        None
    }
}

pub struct ExternalToolbox {
    executors: BTreeMap<NativeTool, Box<dyn ExternalToolExecutor>>,
    locale: Locale,
}

impl ExternalToolbox {
    #[must_use]
    pub const fn new(locale: Locale) -> Self {
        Self {
            executors: BTreeMap::new(),
            locale,
        }
    }

    #[must_use]
    pub fn with_executor(
        mut self,
        tool: NativeTool,
        executor: Box<dyn ExternalToolExecutor>,
    ) -> Self {
        self.executors.insert(tool, executor);
        self
    }
}

impl ExternalToolServices for ExternalToolbox {
    fn is_available(&self, tool: NativeTool) -> bool {
        self.executors.contains_key(&tool)
    }

    fn execute(&mut self, request: ExternalToolRequest, tool_call_id: &str) -> ToolExecutionResult {
        let tool = request.tool();
        self.executors.get_mut(&tool).map_or_else(
            || ToolExecutionResult::output(tool_output::unavailable(self.locale, tool.name())),
            |executor| executor.execute(request, tool_call_id),
        )
    }

    fn concurrent(
        &mut self,
        request: ExternalToolRequest,
        tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        self.executors
            .get_mut(&request.tool())?
            .concurrent(request, tool_call_id)
    }
}

pub struct ValidatedNativeToolPorts<Services> {
    services: Services,
    locale: Locale,
}

impl<Services> ValidatedNativeToolPorts<Services> {
    #[must_use]
    pub const fn new(services: Services, locale: Locale) -> Self {
        Self { services, locale }
    }

    #[must_use]
    pub const fn services(&self) -> &Services {
        &self.services
    }
}

impl<Services: ExternalToolServices> NativeToolPorts for ValidatedNativeToolPorts<Services> {
    fn is_available(&self, tool: NativeTool) -> bool {
        self.services.is_available(tool)
    }

    fn execute_external(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> ToolExecutionResult {
        match validate_request(tool, arguments, self.locale) {
            Ok(request) => self.services.execute(request, tool_call_id),
            Err(output) => ToolExecutionResult::output(output),
        }
    }

    fn concurrent_external(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        let request = validate_request(tool, arguments, self.locale).ok()?;
        self.services.concurrent(request, tool_call_id)
    }
}

pub(crate) fn validate_request(
    tool: NativeTool,
    arguments: &Value,
    locale: Locale,
) -> Result<ExternalToolRequest, String> {
    match tool {
        NativeTool::CryptoPrices => {
            let assets = bounded_string_list(arguments.get("assets"), 20);
            if assets.is_empty() {
                return Err(localized(
                    locale,
                    "indicá al menos una crypto",
                    "provide at least one cryptocurrency",
                ));
            }
            let convert = text(arguments, "convert");
            let timeframe = text(arguments, "timeframe");
            Ok(ExternalToolRequest::CryptoPrices {
                query: format!(
                    "{} in {} {}",
                    assets.join(","),
                    if convert.is_empty() {
                        "USD".to_owned()
                    } else {
                        convert.to_uppercase()
                    },
                    if timeframe.is_empty() {
                        "24h".to_owned()
                    } else {
                        timeframe.to_lowercase()
                    }
                ),
            })
        }
        NativeTool::Calculate => Err("calculate is handled by bot-core".to_owned()),
        NativeTool::WebFetch => required_text(arguments, "url").map_or_else(
            || {
                Err(localized(
                    locale,
                    "no se proporcionó una URL",
                    "no URL was provided",
                ))
            },
            |url| {
                Ok(ExternalToolRequest::WebFetch {
                    url,
                    render: arguments
                        .get("render")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                })
            },
        ),
        NativeTool::WebSearch => {
            let query = collapse_and_limit(&text(arguments, "query"), 500);
            if query.is_empty() {
                Err(localized(
                    locale,
                    "Error de búsqueda: falta la consulta.",
                    "Search error: missing query.",
                ))
            } else {
                Ok(ExternalToolRequest::WebSearch { query })
            }
        }
        NativeTool::TaskSet => required_text(arguments, "text").map_or_else(
            || {
                Err(localized(
                    locale,
                    "no se que tarea crear, pasame el texto",
                    "send the task text",
                ))
            },
            |text| {
                Ok(ExternalToolRequest::TaskSet {
                    text,
                    delay_seconds: integer(arguments, "delay_seconds"),
                    interval_seconds: integer(arguments, "interval_seconds"),
                    trigger_config: arguments
                        .get("trigger_config")
                        .filter(|value| value.is_object())
                        .cloned(),
                })
            },
        ),
        NativeTool::TaskList => Ok(ExternalToolRequest::TaskList),
        NativeTool::TaskCancel => required_text(arguments, "task_id").map_or_else(
            || {
                Err(localized(
                    locale,
                    "necesito el ID de la tarea, usá /tareas para verlas",
                    "provide the task ID; use /tasks to list them",
                ))
            },
            |task_id| Ok(ExternalToolRequest::TaskCancel { task_id }),
        ),
        NativeTool::GetChatMembers => Ok(ExternalToolRequest::GetChatMembers),
        NativeTool::StockPrices => {
            let queries = bounded_string_list(arguments.get("queries"), 20);
            if queries.is_empty() {
                Err(localized(
                    locale,
                    "indicá al menos un símbolo o empresa",
                    "provide at least one symbol or company",
                ))
            } else {
                Ok(ExternalToolRequest::StockPrices {
                    query: queries.join(","),
                })
            }
        }
        NativeTool::RandomChoice => required_text(arguments, "request").map_or_else(
            || {
                Err(localized(
                    locale,
                    "indicá opciones o un rango numérico",
                    "provide options or a numeric range",
                ))
            },
            |request| Ok(ExternalToolRequest::RandomChoice { request }),
        ),
        NativeTool::DollarRates => Ok(ExternalToolRequest::DollarRates {
            timeframe: text(arguments, "timeframe"),
        }),
        NativeTool::Weather => required_text(arguments, "location").map_or_else(
            || {
                Err(localized(
                    locale,
                    "indicá una ciudad o ubicación",
                    "provide a city or location",
                ))
            },
            |location| Ok(ExternalToolRequest::Weather { location }),
        ),
        NativeTool::HackerNews => {
            let limit = integer(arguments, "limit").unwrap_or(5).clamp(1, 10);
            Ok(ExternalToolRequest::HackerNews {
                limit: u8::try_from(limit).unwrap_or(5),
            })
        }
        NativeTool::Polymarket => {
            let query = collapse_and_limit(&text(arguments, "query"), 200);
            if query.is_empty() {
                Err(localized(
                    locale,
                    "indicá qué buscar en Polymarket",
                    "provide what to search on Polymarket",
                ))
            } else {
                Ok(ExternalToolRequest::Polymarket { query })
            }
        }
        NativeTool::CreatePoll => PollRequest::new(
            &text(arguments, "question"),
            &bounded_string_list(arguments.get("options"), MAX_POLL_OPTIONS + 1),
            arguments
                .get("anonymous")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            arguments
                .get("multiple_answers")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        )
        .map(ExternalToolRequest::CreatePoll)
        .map_err(|error| error.message(locale).to_owned()),
        NativeTool::GetPolls => Ok(ExternalToolRequest::GetPolls),
        NativeTool::SendMedia => {
            let (url, caption) = media_target(arguments, locale)?;
            Ok(ExternalToolRequest::SendMedia { url, caption })
        }
        NativeTool::PageScreenshot => {
            let (url, caption) = media_target(arguments, locale)?;
            Ok(ExternalToolRequest::PageScreenshot {
                url,
                full_page: arguments
                    .get("full_page")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                caption,
            })
        }
        NativeTool::GenerateImage => image_request(arguments, locale, None),
        NativeTool::BotCapabilities => Ok(ExternalToolRequest::BotCapabilities),
    }
}

const IMAGE_ASPECT_RATIOS: &[&str] = &["1:1", "4:3", "3:4", "16:9", "9:16"];

pub(crate) fn image_request(
    arguments: &Value,
    locale: Locale,
    selection: Option<ResolvedImageModel>,
) -> Result<ExternalToolRequest, String> {
    let prompt = text(arguments, "prompt");
    if prompt.is_empty() {
        return Err(localized(
            locale,
            "necesito una descripción de la imagen",
            "provide a picture description",
        ));
    }
    let aspect_ratio = match arguments.get("aspect_ratio").and_then(Value::as_str) {
        None => None,
        Some(ratio) if IMAGE_ASPECT_RATIOS.contains(&ratio) => Some(ratio.to_owned()),
        Some(_) => {
            return Err(localized(
                locale,
                "la proporción tiene que ser 1:1, 4:3, 3:4, 16:9 o 9:16",
                "aspect_ratio must be 1:1, 4:3, 3:4, 16:9 or 9:16",
            ));
        }
    };
    let model = match arguments.get("model") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .and_then(AutoImageModel::from_key)
                .ok_or_else(|| {
                    localized(
                        locale,
                        "el modelo tiene que ser seedream, chroma, lustify o anime",
                        "model must be seedream, chroma, lustify or anime",
                    )
                })?,
        ),
    };
    let edit_photo = arguments
        .get("edit_photo")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(selection) = selection {
        crate::image_tool::checked_image_model(selection, model, edit_photo, &prompt, locale)?;
    }
    Ok(ExternalToolRequest::GenerateImage {
        prompt,
        aspect_ratio,
        edit_photo,
        caption: caption(arguments, locale)?,
        model,
    })
}

/// The web link and optional caption of a media tool call.
fn media_target(arguments: &Value, locale: Locale) -> Result<(String, String), String> {
    let url = normalize_http_url(&text(arguments, "url")).ok_or_else(|| {
        localized(
            locale,
            "necesito un link http o https",
            "provide an http or https link",
        )
    })?;
    Ok((url.to_string(), caption(arguments, locale)?))
}

/// The optional text under a file, within Telegram's limit.
fn caption(arguments: &Value, locale: Locale) -> Result<String, String> {
    let caption = text(arguments, "caption");
    if caption.chars().count() > CAPTION_MAX_CHARS {
        return Err(localized(
            locale,
            "el texto de abajo puede tener hasta 1024 caracteres",
            "the caption can have at most 1024 characters",
        ));
    }
    Ok(caption)
}

fn localized(locale: Locale, spanish: &str, english: &str) -> String {
    match locale {
        Locale::Es => spanish.to_owned(),
        Locale::En => english.to_owned(),
    }
}

fn text(arguments: &Value, key: &str) -> String {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned()
}

fn required_text(arguments: &Value, key: &str) -> Option<String> {
    let value = text(arguments, key);
    (!value.is_empty()).then_some(value)
}

fn integer(arguments: &Value, key: &str) -> Option<i64> {
    arguments.get(key).and_then(json_integer)
}

/// Read a whole number the model sent as an integer, a whole float such as
/// `10800.0`, or a numeric string.
pub(crate) fn json_integer(value: &Value) -> Option<i64> {
    if let Some(integer) = value.as_i64() {
        return Some(integer);
    }
    if let Some(text) = value.as_str() {
        return text.trim().parse().ok();
    }
    value
        .as_f64()
        .filter(|float| float.fract() == 0.0 && float.abs() < 9.0e18)
        // The filter keeps whole floats inside the i64 range.
        .map(|float| float as i64)
}

fn bounded_string_list(value: Option<&Value>, limit: usize) -> Vec<String> {
    match value {
        Some(Value::String(value)) => nonempty(value).into_iter().collect(),
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(Value::as_str)
            .filter_map(nonempty)
            .take(limit)
            .collect(),
        _ => Vec::new(),
    }
}

fn nonempty(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn collapse_and_limit(value: &str, limit: usize) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::native_tools::{NativeToolRegistry, StandardNativeToolBackend};

    #[derive(Default)]
    struct Services {
        calls: Vec<(ExternalToolRequest, String)>,
    }

    impl ExternalToolServices for Services {
        fn is_available(&self, tool: NativeTool) -> bool {
            !matches!(tool, NativeTool::WebFetch)
        }

        fn execute(
            &mut self,
            request: ExternalToolRequest,
            tool_call_id: &str,
        ) -> ToolExecutionResult {
            self.calls.push((request, tool_call_id.to_owned()));
            ToolExecutionResult::output("synthetic result")
        }
    }

    fn ports(locale: Locale) -> ValidatedNativeToolPorts<Services> {
        ValidatedNativeToolPorts::new(Services::default(), locale)
    }

    #[test]
    fn json_integers_accept_whole_floats_and_numeric_strings() {
        for (value, expected) in [
            (json!(10_800), Some(10_800)),
            (json!(10_800.0), Some(10_800)),
            (json!(" 10800 "), Some(10_800)),
            (json!(-5.0), Some(-5)),
            (json!(10_800.5), None),
            (json!(1.0e19), None),
            (json!(u64::MAX), None),
            (json!("3h"), None),
            (json!(true), None),
            (json!(null), None),
        ] {
            assert_eq!(json_integer(&value), expected, "{value}");
        }
    }

    #[test]
    fn validates_and_normalizes_market_weather_random_and_news_requests() {
        let cases = [
            (
                NativeTool::CryptoPrices,
                json!({"assets": [" BTC ", "", "ETH"], "convert": "ars", "timeframe": "7D"}),
                ExternalToolRequest::CryptoPrices {
                    query: "BTC,ETH in ARS 7d".to_owned(),
                },
            ),
            (
                NativeTool::StockPrices,
                json!({"queries": " AAPL "}),
                ExternalToolRequest::StockPrices {
                    query: "AAPL".to_owned(),
                },
            ),
            (
                NativeTool::RandomChoice,
                json!({"request": " one, two "}),
                ExternalToolRequest::RandomChoice {
                    request: "one, two".to_owned(),
                },
            ),
            (
                NativeTool::DollarRates,
                json!({"timeframe": " 6h "}),
                ExternalToolRequest::DollarRates {
                    timeframe: "6h".to_owned(),
                },
            ),
            (
                NativeTool::Weather,
                json!({"location": " Synthetic City "}),
                ExternalToolRequest::Weather {
                    location: "Synthetic City".to_owned(),
                },
            ),
            (
                NativeTool::HackerNews,
                json!({"limit": 100}),
                ExternalToolRequest::HackerNews { limit: 10 },
            ),
            (
                NativeTool::WebFetch,
                json!({"url": "https://example.com/app"}),
                ExternalToolRequest::WebFetch {
                    url: "https://example.com/app".to_owned(),
                    render: false,
                },
            ),
            (
                NativeTool::WebFetch,
                json!({"url": "https://example.com/app", "render": true}),
                ExternalToolRequest::WebFetch {
                    url: "https://example.com/app".to_owned(),
                    render: true,
                },
            ),
            (
                NativeTool::Polymarket,
                json!({"query": format!("  fed\n  rates {}", "x".repeat(300))}),
                ExternalToolRequest::Polymarket {
                    query: format!("fed rates {}", "x".repeat(190)),
                },
            ),
        ];
        let mut ports = ports(Locale::En);
        for (tool, arguments, expected) in cases {
            let result = ports.execute_external(tool, &arguments, "call-1");
            assert_eq!(result.output, "synthetic result");
            assert_eq!(expected.tool(), tool);
            assert_eq!(
                ports.services().calls.last().map(|call| &call.0),
                Some(&expected)
            );
        }
    }

    #[test]
    fn validates_web_and_task_requests_without_leaking_raw_provider_shapes() {
        let mut ports = ports(Locale::En);
        let long_query = format!("  {}\n next  ", "x".repeat(510));
        ports.execute_external(
            NativeTool::WebSearch,
            &json!({"query": long_query}),
            "search-1",
        );
        ports.execute_external(
            NativeTool::TaskSet,
            &json!({
                "text": " remind me ",
                "delay_seconds": "60",
                "interval_seconds": 120,
                "trigger_config": {"type": "interval", "days": 1}
            }),
            "task-1",
        );
        ports.execute_external(
            NativeTool::TaskCancel,
            &json!({"task_id": " task-7 "}),
            "task-2",
        );
        assert!(matches!(
            &ports.services().calls[0].0,
            ExternalToolRequest::WebSearch { query } if query.chars().count() == 500
        ));
        assert_eq!(
            ports.services().calls[1].0,
            ExternalToolRequest::TaskSet {
                text: "remind me".to_owned(),
                delay_seconds: Some(60),
                interval_seconds: Some(120),
                trigger_config: Some(json!({"type": "interval", "days": 1})),
            }
        );
        assert_eq!(
            ports.services().calls[2].0,
            ExternalToolRequest::TaskCancel {
                task_id: "task-7".to_owned()
            }
        );
        assert_eq!(ports.services().calls[0].0.tool(), NativeTool::WebSearch);
        assert_eq!(ports.services().calls[1].0.tool(), NativeTool::TaskSet);
        assert_eq!(ports.services().calls[2].0.tool(), NativeTool::TaskCancel);
    }

    #[test]
    fn missing_arguments_return_exact_localized_results_without_side_effects() {
        for (tool, arguments, spanish, english) in [
            (
                NativeTool::CryptoPrices,
                json!({"assets": []}),
                "indicá al menos una crypto",
                "provide at least one cryptocurrency",
            ),
            (
                NativeTool::StockPrices,
                json!({}),
                "indicá al menos un símbolo o empresa",
                "provide at least one symbol or company",
            ),
            (
                NativeTool::Weather,
                json!({"location": " "}),
                "indicá una ciudad o ubicación",
                "provide a city or location",
            ),
            (
                NativeTool::RandomChoice,
                json!({}),
                "indicá opciones o un rango numérico",
                "provide options or a numeric range",
            ),
            (
                NativeTool::WebFetch,
                json!({}),
                "no se proporcionó una URL",
                "no URL was provided",
            ),
            (
                NativeTool::WebSearch,
                json!({"query": " \n "}),
                "Error de búsqueda: falta la consulta.",
                "Search error: missing query.",
            ),
            (
                NativeTool::Polymarket,
                json!({"query": " "}),
                "indicá qué buscar en Polymarket",
                "provide what to search on Polymarket",
            ),
            (
                NativeTool::TaskSet,
                json!({}),
                "no se que tarea crear, pasame el texto",
                "send the task text",
            ),
            (
                NativeTool::TaskCancel,
                json!({}),
                "necesito el ID de la tarea, usá /tareas para verlas",
                "provide the task ID; use /tasks to list them",
            ),
        ] {
            let mut spanish_ports = ports(Locale::Es);
            let mut english_ports = ports(Locale::En);
            assert_eq!(
                spanish_ports
                    .execute_external(tool, &arguments, "call")
                    .output,
                spanish
            );
            assert_eq!(
                english_ports
                    .execute_external(tool, &arguments, "call")
                    .output,
                english
            );
            assert!(spanish_ports.services().calls.is_empty());
            assert!(english_ports.services().calls.is_empty());
        }
    }

    #[test]
    fn registry_filters_unavailable_services_and_keeps_pure_calculation() {
        let ports = ports(Locale::En);
        let backend = StandardNativeToolBackend::new(ports, Locale::En);
        let registry = NativeToolRegistry::new(backend, Locale::En);
        assert!(!NativeToolPorts::is_available(
            registry.backend().ports(),
            NativeTool::WebFetch
        ));
        assert!(NativeToolPorts::is_available(
            registry.backend().ports(),
            NativeTool::Weather
        ));
    }

    struct Executor;

    impl ExternalToolExecutor for Executor {
        fn execute(
            &mut self,
            request: ExternalToolRequest,
            tool_call_id: &str,
        ) -> ToolExecutionResult {
            ToolExecutionResult::output(format!("{}:{tool_call_id}", request.tool().name()))
        }
    }

    #[test]
    fn toolbox_has_one_executor_per_typed_tool() {
        let mut toolbox = ExternalToolbox::new(Locale::En)
            .with_executor(NativeTool::BotCapabilities, Box::new(Executor));
        assert!(toolbox.is_available(NativeTool::BotCapabilities));
        assert!(!toolbox.is_available(NativeTool::Weather));
        assert_eq!(
            toolbox
                .execute(ExternalToolRequest::BotCapabilities, "call-1")
                .output,
            "bot_capabilities:call-1"
        );
        assert_eq!(
            toolbox
                .execute(
                    ExternalToolRequest::Weather {
                        location: "Synthetic City".to_owned()
                    },
                    "call-2"
                )
                .output,
            "tool 'weather' is unavailable"
        );
    }
    struct ReadOnlyExecutor;

    impl ExternalToolExecutor for ReadOnlyExecutor {
        fn execute(
            &mut self,
            request: ExternalToolRequest,
            tool_call_id: &str,
        ) -> ToolExecutionResult {
            ToolExecutionResult::output(format!("{}:{tool_call_id}", request.tool().name()))
        }

        fn concurrent(
            &mut self,
            request: ExternalToolRequest,
            tool_call_id: &str,
        ) -> Option<ConcurrentToolCall> {
            let output = format!("concurrent {}:{tool_call_id}", request.tool().name());
            Some(Box::new(move || ToolExecutionResult::output(output)))
        }
    }

    #[test]
    fn only_validated_read_only_executors_prepare_concurrent_calls() -> crate::test_env::TestResult
    {
        use crate::chat_tool_loop::NativeToolRuntime;

        let toolbox = ExternalToolbox::new(Locale::En)
            .with_executor(NativeTool::WebFetch, Box::new(ReadOnlyExecutor))
            .with_executor(NativeTool::TaskList, Box::new(Executor));
        let mut registry = NativeToolRegistry::new(
            StandardNativeToolBackend::new(
                ValidatedNativeToolPorts::new(toolbox, Locale::En),
                Locale::En,
            ),
            Locale::En,
        );
        let run = registry
            .concurrent_call(
                "web_fetch",
                &json!({"url": "https://example.com"}),
                "call-1",
            )
            .ok_or("read-only fetch runs concurrently")?;
        assert_eq!(run().output, "concurrent web_fetch:call-1");
        assert_eq!(
            registry
                .execute(
                    "web_fetch",
                    &json!({"url": "https://example.com"}),
                    "call-0"
                )
                .output,
            "web_fetch:call-0"
        );
        // Invalid arguments, side-effecting executors, missing executors and
        // unknown names all fall back to sequential execution.
        assert!(
            registry
                .concurrent_call("web_fetch", &json!({}), "call-2")
                .is_none()
        );
        assert!(
            registry
                .concurrent_call("task_list", &json!({}), "call-3")
                .is_none()
        );
        assert!(
            registry
                .concurrent_call("weather", &json!({"location": "x"}), "call-4")
                .is_none()
        );
        assert!(
            registry
                .concurrent_call("unknown", &json!({}), "call-5")
                .is_none()
        );

        let mut ports = ports(Locale::En);
        assert!(
            ports
                .concurrent_external(NativeTool::WebSearch, &json!({"query": "x"}), "call-6")
                .is_none()
        );
        assert!(ports.services().calls.is_empty());
        Ok(())
    }

    #[test]
    fn media_requests_need_a_web_link_and_a_short_caption() {
        let validate =
            |tool, arguments: Value, locale| super::validate_request(tool, &arguments, locale);
        assert_eq!(
            validate(
                NativeTool::SendMedia,
                json!({"url": " example.com/cat.jpg#top ", "caption": " A cat "}),
                Locale::En
            ),
            Ok(ExternalToolRequest::SendMedia {
                url: "https://example.com/cat.jpg".to_owned(),
                caption: "A cat".to_owned(),
            })
        );
        assert_eq!(
            validate(
                NativeTool::PageScreenshot,
                json!({"url": "http://example.com/", "full_page": true}),
                Locale::En
            ),
            Ok(ExternalToolRequest::PageScreenshot {
                url: "http://example.com/".to_owned(),
                full_page: true,
                caption: String::new(),
            })
        );
        assert_eq!(
            validate(
                NativeTool::PageScreenshot,
                json!({"url": "example.com"}),
                Locale::En
            )
            .map(|request| request.tool()),
            Ok(NativeTool::PageScreenshot)
        );
        assert_eq!(
            ExternalToolRequest::SendMedia {
                url: String::new(),
                caption: String::new()
            }
            .tool(),
            NativeTool::SendMedia
        );
        for (arguments, locale, error) in [
            (json!({}), Locale::Es, "necesito un link http o https"),
            (
                json!({"url": "file:///etc/passwd"}),
                Locale::En,
                "provide an http or https link",
            ),
            (
                json!({"url": "example.com", "caption": "a".repeat(1025)}),
                Locale::Es,
                "el texto de abajo puede tener hasta 1024 caracteres",
            ),
            (
                json!({"url": "example.com", "caption": "a".repeat(1025)}),
                Locale::En,
                "the caption can have at most 1024 characters",
            ),
        ] {
            assert_eq!(
                validate(NativeTool::SendMedia, arguments.clone(), locale),
                Err(error.to_owned())
            );
            assert_eq!(
                validate(NativeTool::PageScreenshot, arguments, locale),
                Err(error.to_owned())
            );
        }
    }

    #[test]
    fn image_requests_need_a_description_and_known_options() {
        let validate = |arguments: Value, locale| {
            super::validate_request(NativeTool::GenerateImage, &arguments, locale)
        };
        assert_eq!(
            validate(json!({"prompt": " a red cube "}), Locale::En),
            Ok(ExternalToolRequest::GenerateImage {
                prompt: "a red cube".to_owned(),
                aspect_ratio: None,
                edit_photo: false,
                caption: String::new(),
                model: None,
            })
        );
        let request = validate(
            json!({"prompt": "make it blue", "aspect_ratio": "9:16", "edit_photo": true, "caption": "Blue", "model": "chroma"}),
            Locale::Es,
        );
        assert_eq!(
            request,
            Ok(ExternalToolRequest::GenerateImage {
                prompt: "make it blue".to_owned(),
                aspect_ratio: Some("9:16".to_owned()),
                edit_photo: true,
                caption: "Blue".to_owned(),
                model: Some(AutoImageModel::Chroma),
            })
        );
        assert_eq!(
            request.map(|request| request.tool()),
            Ok(NativeTool::GenerateImage)
        );
        // Long prompts pass request parsing so `ImageTool` can report the
        // selected model's exact character limit.
        assert_eq!(
            validate(json!({"prompt": "a".repeat(4001)}), Locale::En),
            Ok(ExternalToolRequest::GenerateImage {
                prompt: "a".repeat(4001),
                aspect_ratio: None,
                edit_photo: false,
                caption: String::new(),
                model: None,
            })
        );
        for (key, expected) in [
            ("seedream", AutoImageModel::Seedream),
            ("chroma", AutoImageModel::Chroma),
            ("lustify", AutoImageModel::Lustify),
            ("anime", AutoImageModel::Anime),
        ] {
            assert_eq!(
                validate(json!({"prompt": "x", "model": key}), Locale::En),
                Ok(ExternalToolRequest::GenerateImage {
                    prompt: "x".to_owned(),
                    aspect_ratio: None,
                    edit_photo: false,
                    caption: String::new(),
                    model: Some(expected),
                }),
                "{key}"
            );
        }
        assert_eq!(
            validate(json!({"prompt": "x", "model": null}), Locale::En),
            Ok(ExternalToolRequest::GenerateImage {
                prompt: "x".to_owned(),
                aspect_ratio: None,
                edit_photo: false,
                caption: String::new(),
                model: None,
            })
        );
        for (arguments, locale, error) in [
            (
                json!({}),
                Locale::Es,
                "necesito una descripción de la imagen",
            ),
            (json!({}), Locale::En, "provide a picture description"),
            (
                json!({"prompt": "x", "aspect_ratio": "21:9"}),
                Locale::Es,
                "la proporción tiene que ser 1:1, 4:3, 3:4, 16:9 o 9:16",
            ),
            (
                json!({"prompt": "x", "aspect_ratio": "21:9"}),
                Locale::En,
                "aspect_ratio must be 1:1, 4:3, 3:4, 16:9 or 9:16",
            ),
            (
                json!({"prompt": "x", "model": "flux"}),
                Locale::Es,
                "el modelo tiene que ser seedream, chroma, lustify o anime",
            ),
            (
                json!({"prompt": "x", "model": "gpt_image"}),
                Locale::En,
                "model must be seedream, chroma, lustify or anime",
            ),
            (
                json!({"prompt": "x", "model": ""}),
                Locale::En,
                "model must be seedream, chroma, lustify or anime",
            ),
            (
                json!({"prompt": "x", "model": ["anime"]}),
                Locale::Es,
                "el modelo tiene que ser seedream, chroma, lustify o anime",
            ),
            (
                json!({"prompt": "x", "model": 123}),
                Locale::En,
                "model must be seedream, chroma, lustify or anime",
            ),
            (
                json!({"prompt": "x", "caption": "a".repeat(1025)}),
                Locale::En,
                "the caption can have at most 1024 characters",
            ),
        ] {
            assert_eq!(validate(arguments, locale), Err(error.to_owned()));
        }
    }

    #[test]
    fn poll_requests_validate_limits_and_default_to_public_single_answer() {
        assert_eq!(
            super::validate_request(
                NativeTool::CreatePoll,
                &json!({"question": " ¿Asado? ", "options": ["Sí", " No "]}),
                Locale::Es
            ),
            Ok(ExternalToolRequest::CreatePoll(PollRequest {
                question: "¿Asado?".to_owned(),
                options: vec!["Sí".to_owned(), "No".to_owned()],
                anonymous: false,
                multiple_answers: false,
            }))
        );
        assert_eq!(
            super::validate_request(
                NativeTool::CreatePoll,
                &json!({"question": "q", "options": ["a", "b"], "anonymous": true, "multiple_answers": true}),
                Locale::En
            )
            .map(|request| request.tool()),
            Ok(NativeTool::CreatePoll)
        );
        assert_eq!(
            super::validate_request(
                NativeTool::CreatePoll,
                &json!({"question": "q", "options": (0..13).map(|index| index.to_string()).collect::<Vec<_>>()}),
                Locale::En
            ),
            Err("Telegram accepts up to 12 options".to_owned())
        );
        assert_eq!(
            super::validate_request(
                NativeTool::CreatePoll,
                &json!({"options": ["a", "b"]}),
                Locale::Es
            ),
            Err("falta la pregunta de la encuesta".to_owned())
        );
        assert_eq!(
            super::validate_request(NativeTool::GetPolls, &json!({}), Locale::Es),
            Ok(ExternalToolRequest::GetPolls)
        );
        assert_eq!(ExternalToolRequest::GetPolls.tool(), NativeTool::GetPolls);
    }

    #[test]
    fn argument_free_tools_and_crypto_defaults_validate_without_io() {
        assert_eq!(
            super::validate_request(
                NativeTool::CryptoPrices,
                &json!({"assets": ["btc"]}),
                Locale::En
            ),
            Ok(ExternalToolRequest::CryptoPrices {
                query: "btc in USD 24h".to_owned(),
            })
        );
        assert_eq!(
            super::validate_request(
                NativeTool::GetChatMembers,
                &json!({"ignored": 1}),
                Locale::Es
            ),
            Ok(ExternalToolRequest::GetChatMembers)
        );
        assert_eq!(
            ExternalToolRequest::GetChatMembers.tool(),
            NativeTool::GetChatMembers
        );
        assert_eq!(
            super::validate_request(NativeTool::BotCapabilities, &json!({}), Locale::En),
            Ok(ExternalToolRequest::BotCapabilities)
        );
        assert_eq!(
            super::validate_request(
                NativeTool::Calculate,
                &json!({"expression": "1+1"}),
                Locale::En
            ),
            Err("calculate is handled by bot-core".to_owned())
        );
        let mut ports = ports(Locale::En);
        assert_eq!(
            ports
                .execute_external(NativeTool::GetChatMembers, &json!({}), "members-1")
                .output,
            "synthetic result"
        );
        assert_eq!(
            ports.services().calls,
            [(ExternalToolRequest::GetChatMembers, "members-1".to_owned())]
        );
    }
}
