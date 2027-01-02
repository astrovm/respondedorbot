//! Declarative native AI tool catalog and side-effect boundary.

use serde_json::{Value, json};

use bot_core::ai_calculator::calculate_expression;
use bot_core::ai_capabilities::render_ai_capabilities;
use bot_core::image_model::{AutoImageModel, ResolvedImageModel};
use bot_core::locale::Locale;
use bot_core::provider_pricing::{
    SEEDREAM_IMAGE_MODEL, VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL,
    VENICE_LUSTIFY_IMAGE_MODEL, VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
};

use crate::chat_tool_loop::{ConcurrentToolCall, NativeToolRuntime, ToolExecutionResult};
use crate::tool_arguments::check_arguments;
use crate::tool_output;

/// Declares every tool once: its variant, its provider-facing name, and its
/// place in the catalog order. The enum and the catalog cannot drift apart,
/// so a new tool is never silently left out of the schemas.
macro_rules! native_tools {
    ($($variant:ident => $name:literal,)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        pub enum NativeTool {
            $($variant,)+
        }

        impl NativeTool {
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }
        }

        pub(crate) const ALL_TOOLS: &[NativeTool] = &[$(NativeTool::$variant,)+];
    };
}

native_tools! {
    CryptoPrices => "crypto_prices",
    Calculate => "calculate",
    WebFetch => "web_fetch",
    WebSearch => "web_search",
    TaskSet => "task_set",
    TaskList => "task_list",
    TaskCancel => "task_cancel",
    GetChatMembers => "get_chat_members",
    StockPrices => "stock_prices",
    RandomChoice => "random_choice",
    DollarRates => "dollar_rates",
    Weather => "weather",
    HackerNews => "hacker_news",
    Polymarket => "polymarket",
    CreatePoll => "create_poll",
    GetPolls => "get_polls",
    SendMedia => "send_media",
    PageScreenshot => "page_screenshot",
    GenerateImage => "generate_image",
    BotCapabilities => "bot_capabilities",
}

impl NativeTool {
    #[must_use]
    pub const fn acts(self) -> bool {
        // Tools that post to the chat, change tasks or spend credits. A run
        // that already used one must not use it again when it is retried.
        matches!(
            self,
            Self::TaskSet
                | Self::TaskCancel
                | Self::CreatePoll
                | Self::SendMedia
                | Self::PageScreenshot
                | Self::GenerateImage
        )
    }

    /// Reads whose result cannot change within one message, so a repeated
    /// call with the same arguments reuses it. Random picks and anything
    /// that acts always run again.
    #[must_use]
    pub const fn reusable(self) -> bool {
        !self.acts() && !matches!(self, Self::RandomChoice)
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        ALL_TOOLS.iter().copied().find(|tool| tool.name() == name)
    }
}

pub trait NativeToolBackend {
    fn is_available(&self, tool: NativeTool) -> bool;

    fn execute(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> ToolExecutionResult;

    /// See [`NativeToolRuntime::concurrent_call`].
    fn concurrent_call(
        &mut self,
        _tool: NativeTool,
        _arguments: &Value,
        _tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        None
    }
}

pub trait NativeToolPorts {
    fn is_available(&self, tool: NativeTool) -> bool;

    fn execute_external(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> ToolExecutionResult;

    /// See [`NativeToolRuntime::concurrent_call`].
    fn concurrent_external(
        &mut self,
        _tool: NativeTool,
        _arguments: &Value,
        _tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        None
    }
}

pub struct StandardNativeToolBackend<Ports> {
    ports: Ports,
    locale: Locale,
}

impl<Ports> StandardNativeToolBackend<Ports> {
    #[must_use]
    pub const fn new(ports: Ports, locale: Locale) -> Self {
        Self { ports, locale }
    }

    #[must_use]
    pub const fn ports(&self) -> &Ports {
        &self.ports
    }
}

impl<Ports: NativeToolPorts> NativeToolBackend for StandardNativeToolBackend<Ports> {
    fn is_available(&self, tool: NativeTool) -> bool {
        matches!(tool, NativeTool::Calculate | NativeTool::BotCapabilities)
            || self.ports.is_available(tool)
    }

    fn execute(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> ToolExecutionResult {
        if tool == NativeTool::Calculate {
            let expression = arguments
                .get("expression")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return ToolExecutionResult::output(calculate_expression(expression, self.locale));
        }
        if tool == NativeTool::BotCapabilities {
            return ToolExecutionResult::output(render_ai_capabilities(self.locale));
        }
        self.ports.execute_external(tool, arguments, tool_call_id)
    }

    fn concurrent_call(
        &mut self,
        tool: NativeTool,
        arguments: &Value,
        tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        self.ports
            .concurrent_external(tool, arguments, tool_call_id)
    }
}

pub struct NativeToolRegistry<Backend> {
    backend: Backend,
    locale: Locale,
    image_model: Option<ResolvedImageModel>,
}

impl<Backend> NativeToolRegistry<Backend> {
    #[must_use]
    pub const fn new(backend: Backend, locale: Locale) -> Self {
        Self {
            backend,
            locale,
            image_model: None,
        }
    }

    /// Expose Auto choices and the longer Chroma prompt limit when available.
    #[must_use]
    pub const fn with_image_model(mut self, selection: Option<ResolvedImageModel>) -> Self {
        self.image_model = selection;
        self
    }

    #[must_use]
    pub const fn backend(&self) -> &Backend {
        &self.backend
    }

    fn schema_for(&self, tool: NativeTool) -> Value {
        let mut schema = tool_schema(tool);
        if let (NativeTool::GenerateImage, Some(selection)) = (tool, self.image_model) {
            let properties = &mut schema["function"]["parameters"]["properties"];
            let (generate, edit) = selection.models_for(None);
            if selection.is_auto() {
                properties["prompt"]["maxLength"] =
                    json!(VENICE_CHROMA_IMAGE_MODEL.max_prompt_chars);
                properties["model"] = auto_image_model_parameter();
                schema["function"]["description"] = json!(AUTO_IMAGE_DESCRIPTION);
            } else if generate == VENICE_CHROMA_IMAGE_MODEL {
                properties["prompt"]["maxLength"] = json!(generate.max_prompt_chars);
                properties["prompt"]["description"] = json!(format!(
                    "What the picture shows. For photo edits, describe what to change and preserve (max {} characters).",
                    edit.max_prompt_chars
                ));
            }
        }
        schema
    }
}

impl<Backend: NativeToolBackend> NativeToolRuntime for NativeToolRegistry<Backend> {
    fn schemas(&self) -> Vec<Value> {
        ALL_TOOLS
            .iter()
            .copied()
            .filter(|tool| self.backend.is_available(*tool))
            .map(|tool| self.schema_for(tool))
            .collect()
    }

    fn contains(&self, name: &str) -> bool {
        NativeTool::from_name(name).is_some_and(|tool| self.backend.is_available(tool))
    }

    fn execute(
        &mut self,
        name: &str,
        arguments: &Value,
        tool_call_id: &str,
    ) -> ToolExecutionResult {
        NativeTool::from_name(name).map_or_else(
            || ToolExecutionResult::output(tool_output::unknown(self.locale, name)),
            |tool| self.backend.execute(tool, arguments, tool_call_id),
        )
    }

    fn reusable(&self, name: &str) -> bool {
        NativeTool::from_name(name).is_some_and(NativeTool::reusable)
    }

    fn check_arguments(&self, name: &str, arguments: Value) -> Result<Value, String> {
        let Some(tool) = NativeTool::from_name(name) else {
            return Ok(arguments);
        };
        let checked = check_arguments(
            name,
            &self.schema_for(tool)["function"]["parameters"],
            arguments,
        )?;
        if tool == NativeTool::GenerateImage {
            crate::tool_requests::image_request(&checked, self.locale, self.image_model)?;
        }
        Ok(checked)
    }

    fn concurrent_call(
        &mut self,
        name: &str,
        arguments: &Value,
        tool_call_id: &str,
    ) -> Option<ConcurrentToolCall> {
        let tool = NativeTool::from_name(name)?;
        self.backend.concurrent_call(tool, arguments, tool_call_id)
    }
}

/// Every tool's provider schema, in catalog order, as a fully configured
/// chat offers them. Used by the tool-choice evals.
#[must_use]
pub fn catalog_schemas() -> Vec<Value> {
    ALL_TOOLS.iter().copied().map(tool_schema).collect()
}

const AUTO_IMAGE_DESCRIPTION: &str = "Make a new picture from a text description and send it to the current chat, or change the photo in the user's message or the message they replied to. Use it only when someone asks you to draw, create, generate or edit an image; to show something that exists, find it with web_search and send it with send_media. Pick the optional model per call (defaults to seedream); each picture costs credits. Write the prompt in English with the subject, style, setting and any text to show. It takes from a few seconds to a minute. After sending, reply briefly.";

fn auto_image_model_parameter() -> Value {
    json!({
        "type": "string",
        "enum": AutoImageModel::ALL.map(AutoImageModel::key),
        "default": AutoImageModel::default().key(),
        "description": format!(
            "Choose the image model that best fits the request. seedream (default, filtered) for general images, typography, posters and precise edits. Use natural language (max {} characters). chroma (unrestricted) for varied scenes, photography and artistic styles. Describe the visual style explicitly (max {} characters). lustify (unrestricted) for photorealistic people and portraits. Use natural language or descriptive tags (max {} characters). anime (unrestricted) for anime and manga illustrations. Use comma-separated Danbooru tags (max {} characters). With edit_photo=true, all non-seedream choices use Qwen Edit. Describe what to change and what to preserve (max {} characters).",
            SEEDREAM_IMAGE_MODEL.max_prompt_chars,
            VENICE_CHROMA_IMAGE_MODEL.max_prompt_chars,
            VENICE_LUSTIFY_IMAGE_MODEL.max_prompt_chars,
            VENICE_ANIME_IMAGE_MODEL.max_prompt_chars,
            VENICE_QWEN_UNRESTRICTED_EDIT_MODEL.max_prompt_chars,
        )
    })
}

pub(crate) fn tool_schema(tool: NativeTool) -> Value {
    let (description, parameters) = match tool {
        NativeTool::CryptoPrices => (
            "Get cryptocurrency prices from CoinMarketCap by symbol or slug, with a quote currency and change timeframe.",
            json!({
                "type": "object",
                "properties": {
                    "assets": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20, "description": "CoinMarketCap symbols or slugs, such as BTC or bitcoin-cash."},
                    "convert": {"type": "string", "description": "Quote currency symbol, such as USD, EUR, ARS, or BTC.", "default": "USD"},
                    "timeframe": {"type": "string", "enum": ["1h", "24h", "7d", "30d"], "default": "24h"}
                },
                "required": ["assets"]
            }),
        ),
        NativeTool::Calculate => (
            "Evaluate a mathematical expression safely. Supports +, -, *, /, %, **. Example: '2 ** 10' or '100 / 35000 * 100'.",
            json!({
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression to evaluate, e.g. '150000 / 35000 * 100'"}},
                "required": ["expression"]
            }),
        ),
        NativeTool::WebFetch => (
            "Fetch and extract text content from a URL. Returns the page title and visible text content. Pages that are mostly built by JavaScript are loaded in a browser automatically.",
            json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch and read"},
                    "render": {"type": "boolean", "description": "Load the page in a browser so its JavaScript runs. Use it when an earlier fetch of the same page showed loading placeholders or was missing the data you need. Takes a few seconds.", "default": false}
                },
                "required": ["url"]
            }),
        ),
        NativeTool::WebSearch => (
            "Search the public web and recent news with Firecrawl. Do not add dates, months or years to the query unless the user named them: news results already show how old they are, and extra date words hide them. Results are discovery snippets; for dates and schedules, use web_fetch on an official source if a date is past or sources conflict before answering.",
            json!({
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A concise web search query", "maxLength": 500}},
                "required": ["query"],
                "additionalProperties": false
            }),
        ),
        NativeTool::TaskSet => (
            "Create a scheduled task. Put only the future instruction in text and preserve its subject, perspective, and pronouns. Put time or frequency only in delay_seconds (run once), interval_seconds (repeat every few minutes, hours, or days), or trigger_config (repeat at a clock time). For example, 'tomorrow remind me to pay' uses text='remind me to pay' plus a delay; 'every 3 hours tell me the score' uses text='tell me the score' plus interval_seconds=10800; 'every day at 20:30 tell me the score' uses text='tell me the score' plus a cron trigger. Choose a reasonable hour if the user omits one. To change a task, cancel the old one with task_cancel first.",
            task_set_parameters(),
        ),
        NativeTool::TaskList => (
            "List all tasks (one-shot and recurring) for the current chat.",
            empty_parameters(),
        ),
        NativeTool::TaskCancel => (
            "Cancel a task by its ID. Use task_list or /tareas to get the ID.",
            json!({
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "The task ID to cancel"}},
                "required": ["task_id"]
            }),
        ),
        NativeTool::GetChatMembers => (
            "Get list of known chat members. Returns users who have sent messages in this group.",
            empty_parameters(),
        ),
        NativeTool::StockPrices => (
            "Get prices for stocks, ETFs, indexes, or futures from Yahoo Finance. Use exact Yahoo symbols when known; company names are also accepted. Each price is the latest trade, pre-market and after-hours included, and its change covers the last 24 hours (labeled 24h). Futures, and listings without 24 hours of trades, show the change from the previous regular-session close instead (labeled 1d).",
            json!({
                "type": "object",
                "properties": {"queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20, "description": "Yahoo symbols or company names."}},
                "required": ["queries"]
            }),
        ),
        NativeTool::RandomChoice => (
            "Choose one item at random or generate a random integer. This has the same behavior as the /random command.",
            json!({
                "type": "object",
                "properties": {"request": {"type": "string", "description": "Comma-separated options, such as 'option-alpha, option-beta', or an inclusive integer range, such as '1-10'."}},
                "required": ["request"]
            }),
        ),
        NativeTool::DollarRates => (
            "Get current Argentine dollar exchange rates and their change over an optional historical timeframe.",
            json!({
                "type": "object",
                "properties": {"timeframe": {"type": "string", "description": "Optional comparison timeframe: a count and a unit (h hours, d days, w weeks, m months, y years), from 1h to 100y, such as 6h, 7d, 30d, 1y or 10y. Defaults to 24h. Daily history goes back to 2011 for most rates and to 2002 for the wholesale rate and TCRM."}},
                "required": []
            }),
        ),
        NativeTool::Weather => (
            "Get the current weather for any city or location.",
            json!({
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City or location, including region or country when ambiguous."}},
                "required": ["location"]
            }),
        ),
        NativeTool::HackerNews => (
            "Get current top technology stories from Hacker News.",
            json!({
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of stories to return. Defaults to 5."}},
                "required": []
            }),
        ),
        NativeTool::Polymarket => (
            "Search open Polymarket prediction markets on any topic: elections, sports, crypto, economy, world events. Returns events with implied probabilities, 24h and 7d moves, liquidity, volume, the date betting closes (not when the event happens), and links. Polymarket only matches English keywords, so translate the topic into a short English query, such as 'argentina election' or 'world cup'. Search for the event, not only a person: 'israel election' finds the election markets, while 'netanyahu' alone mostly finds side bets.",
            json!({
                "type": "object",
                "properties": {"query": {"type": "string", "maxLength": 200, "description": "Short English keywords for the market, such as 'fed rates' or 'lakers'."}},
                "required": ["query"],
                "additionalProperties": false
            }),
        ),
        NativeTool::CreatePoll => (
            "Send a native Telegram poll to the current chat. Use it only when someone asks for a poll or vote. Polls are public by default so get_polls can show who voted; make one anonymous only when asked. After sending, reply briefly without repeating the options.",
            json!({
                "type": "object",
                "properties": {
                    "question": {"type": "string", "maxLength": 300, "description": "The poll question."},
                    "options": {"type": "array", "items": {"type": "string", "maxLength": 100}, "minItems": 2, "maxItems": 12, "description": "Distinct answer options."},
                    "anonymous": {"type": "boolean", "default": false, "description": "Hide who voted. Telegram then only reports counts."},
                    "multiple_answers": {"type": "boolean", "default": false, "description": "Let each person pick more than one option."}
                },
                "required": ["question", "options"],
                "additionalProperties": false
            }),
        ),
        NativeTool::GetPolls => (
            "Read the polls you sent in this chat, newest first, with vote counts and who voted for each option. Telegram never tells bots who voted in polls that users created.",
            empty_parameters(),
        ),
        NativeTool::SendMedia => (
            "Send a file from a public link to the current chat: an image, GIF, video, audio track, PDF or any other file up to 50 MB. The file's type decides how it shows. A link to a web page sends the page's main picture, such as an article's or a post's image. Use it when someone asks to see or get something, or when a picture shows the answer better than words. Find links with web_search or web_fetch first; never invent one. After sending, reply briefly without pasting the link.",
            json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "maxLength": 2000, "description": "Public http or https link to the file or to a page with a main picture."},
                    "caption": {"type": "string", "maxLength": 1024, "description": "Optional short text shown under the file."}
                },
                "required": ["url"],
                "additionalProperties": false
            }),
        ),
        NativeTool::PageScreenshot => (
            "Load a public web page in a browser and send a screenshot of it to the current chat. Use it when someone asks to see a page or how a site looks. It shows the first screen by default; set full_page to show the page from the top down, up to 8000 pixels. Takes a few seconds. After sending, reply briefly.",
            json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "maxLength": 2000, "description": "Public http or https link to the page."},
                    "full_page": {"type": "boolean", "default": false, "description": "Capture the whole page from the top, not only the first screen."},
                    "caption": {"type": "string", "maxLength": 1024, "description": "Optional short text shown under the screenshot."}
                },
                "required": ["url"],
                "additionalProperties": false
            }),
        ),
        NativeTool::GenerateImage => (
            "Make a new picture from a text description and send it to the current chat, or change the photo in the user's message or the message they replied to. Use it only when someone asks you to draw, create, generate or edit an image; to show something that exists, find it with web_search and send it with send_media. Each picture uses the chat's image model configured in /config and costs credits. Write the prompt in English with the subject, style, setting and any text to show. It takes from a few seconds to a minute. After sending, reply briefly.",
            json!({
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "maxLength": SEEDREAM_IMAGE_MODEL.max_prompt_chars, "description": "What the picture shows, or what to change in the photo. Keep it concise (at most 1500 characters for some models)."},
                    "aspect_ratio": {"type": "string", "enum": ["1:1", "4:3", "3:4", "16:9", "9:16"], "description": "Output aspect ratio. Defaults to 1:1 for new pictures; omit on edits to keep the photo's shape."},
                    "edit_photo": {"type": "boolean", "default": false, "description": "Start from the photo in the user's message or the message they replied to."},
                    "caption": {"type": "string", "maxLength": 1024, "description": "Optional short text shown under the picture."}
                },
                "required": ["prompt"],
                "additionalProperties": false
            }),
        ),
        NativeTool::BotCapabilities => (
            "Get the authoritative list of bot features and commands. Use when a user asks what the bot can do or which command to use.",
            empty_parameters(),
        ),
    };
    json!({
        "type": "function",
        "function": {
            "name": tool.name(),
            "description": description,
            "parameters": parameters
        }
    })
}

fn empty_parameters() -> Value {
    json!({"type": "object", "properties": {}, "required": []})
}

fn task_set_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Content-only future instruction the bot will execute later. Preserve perspective, subject, and pronouns, but exclude scheduling/time expressions that belong in delay_seconds, interval_seconds, or trigger_config."},
            "delay_seconds": {"type": "integer", "description": "Delay in seconds for one-shot task. 60=1min, 3600=1h, 86400=1d. Max 315360000 (10y)."},
            "interval_seconds": {"type": "integer", "minimum": 300, "maximum": 7776000, "description": "Repeat every N seconds, from 5 minutes to 90 days. 300=5min, 3600=1h, 10800=3h, 86400=1d, 604800=1w. Over 7 days, use whole days."},
            "trigger_config": {
                "type": "object",
                "description": "Only for a clock time: {type:'cron', hour:0-23, minute:0-59, day_of_week:'mon,wed' or 'lun,mie', day:1-31}. For every N minutes, hours, or days, use interval_seconds instead.",
                "properties": {
                    "type": {"type": "string", "enum": ["cron"]},
                    "hour": {"type": "integer", "description": "Hour (0-23)"},
                    "minute": {"type": "integer", "description": "Minute (0-59)"},
                    "day_of_week": {"type": "string", "description": "Optional days of week in English or Spanish abbreviations (mon,wed,fri or lun,mie,vie)"},
                    "day": {"type": "integer", "description": "Optional day of month (1-31)"}
                },
                "required": ["type", "hour", "minute"],
                "additionalProperties": false
            }
        },
        "required": ["text"]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Backend {
        unavailable: Option<NativeTool>,
        calls: Vec<(NativeTool, Value, String)>,
    }

    impl NativeToolBackend for Backend {
        fn is_available(&self, tool: NativeTool) -> bool {
            self.unavailable != Some(tool)
        }

        fn execute(
            &mut self,
            tool: NativeTool,
            arguments: &Value,
            tool_call_id: &str,
        ) -> ToolExecutionResult {
            self.calls
                .push((tool, arguments.clone(), tool_call_id.to_owned()));
            ToolExecutionResult::output(tool.name())
        }
    }

    fn registry(unavailable: Option<NativeTool>) -> NativeToolRegistry<Backend> {
        NativeToolRegistry::new(
            Backend {
                unavailable,
                calls: Vec::new(),
            },
            Locale::En,
        )
    }

    #[test]
    fn arguments_are_checked_against_each_tools_own_schema() {
        let registry = registry(None);
        // The privacy case: a string "true" must not become a public poll.
        assert_eq!(
            registry.check_arguments(
                "create_poll",
                json!({"question": "synthetic?", "options": ["a", "b"], "anonymous": "true"}),
            ),
            Ok(json!({"question": "synthetic?", "options": ["a", "b"], "anonymous": true}))
        );
        assert_eq!(
            registry.check_arguments(
                "crypto_prices",
                json!({"assets": ["BTC"], "timeframe": "7D"})
            ),
            Ok(json!({"assets": ["BTC"], "timeframe": "7d"}))
        );
        // Dollar periods are free text; the dollar command lowercases them.
        assert_eq!(
            registry.check_arguments("dollar_rates", json!({"timeframe": "10Y"})),
            Ok(json!({"timeframe": "10Y"}))
        );
        let rejected = registry.check_arguments(
            "task_set",
            json!({"text": "synthetic", "interval_seconds": "3h", "interval_hours": 3}),
        );
        assert!(
            rejected.as_ref().is_err_and(|error| error
                .contains("'interval_seconds' must be a whole number")
                && error.contains("'interval_hours' is not a parameter")),
            "{rejected:?}"
        );
        assert_eq!(
            registry.check_arguments("synthetic_unknown", json!({"any": 1})),
            Ok(json!({"any": 1}))
        );
    }

    #[test]
    fn every_schema_field_has_a_type_the_argument_check_understands() {
        for schema in catalog_schemas() {
            let name = &schema["function"]["name"];
            let parameters = &schema["function"]["parameters"];
            assert_eq!(parameters["type"], "object", "{name}");
            for (field, property) in parameters["properties"].as_object().into_iter().flatten() {
                assert!(
                    matches!(
                        property["type"].as_str(),
                        Some("string" | "integer" | "boolean" | "array" | "object")
                    ),
                    "{name}.{field}"
                );
            }
        }
    }

    #[test]
    fn catalog_preserves_all_python_names_schemas_and_which_tools_act() {
        let registry = registry(None);
        let normal = registry.schemas();
        let names = normal
            .iter()
            .filter_map(|schema| schema["function"]["name"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "crypto_prices",
                "calculate",
                "web_fetch",
                "web_search",
                "task_set",
                "task_list",
                "task_cancel",
                "get_chat_members",
                "stock_prices",
                "random_choice",
                "dollar_rates",
                "weather",
                "hacker_news",
                "polymarket",
                "create_poll",
                "get_polls",
                "send_media",
                "page_screenshot",
                "generate_image",
                "bot_capabilities"
            ]
        );
        assert_eq!(normal[0]["function"]["parameters"]["required"][0], "assets");
        assert_eq!(
            normal[3]["function"]["parameters"]["additionalProperties"],
            false
        );
        let single_use = ALL_TOOLS
            .iter()
            .filter(|tool| !registry.reusable(tool.name()))
            .map(|tool| tool.name())
            .collect::<Vec<_>>();
        assert_eq!(
            single_use,
            [
                "task_set",
                "task_cancel",
                "random_choice",
                "create_poll",
                "send_media",
                "page_screenshot",
                "generate_image"
            ]
        );
        assert!(!registry.reusable("unknown"));
        assert_eq!(catalog_schemas(), normal);
        assert!(registry.contains("task_set"));
        let acting = ALL_TOOLS
            .iter()
            .filter(|tool| tool.acts())
            .map(|tool| tool.name())
            .collect::<Vec<_>>();
        assert_eq!(
            acting,
            [
                "task_set",
                "task_cancel",
                "create_poll",
                "send_media",
                "page_screenshot",
                "generate_image"
            ]
        );
    }

    #[test]
    fn availability_and_dispatch_have_one_typed_owner() {
        let mut registry = registry(Some(NativeTool::Weather));
        assert!(!registry.contains("weather"));
        assert!(!registry.contains("unknown"));
        assert_eq!(registry.schemas().len(), ALL_TOOLS.len() - 1);
        let result = registry.execute("calculate", &json!({"expression": "2+2"}), "call-1");
        assert_eq!(result.output, "calculate");
        assert_eq!(registry.backend().calls[0].0, NativeTool::Calculate);
        assert_eq!(registry.backend().calls[0].2, "call-1");
        assert_eq!(
            registry.execute("unknown", &json!({}), "call-2").output,
            "unknown tool: unknown"
        );
    }

    struct Ports {
        calls: Vec<NativeTool>,
    }

    impl NativeToolPorts for Ports {
        fn is_available(&self, tool: NativeTool) -> bool {
            tool == NativeTool::Weather
        }

        fn execute_external(
            &mut self,
            tool: NativeTool,
            _arguments: &Value,
            _tool_call_id: &str,
        ) -> ToolExecutionResult {
            self.calls.push(tool);
            ToolExecutionResult::output("external")
        }
    }

    #[test]
    fn standard_backend_keeps_calculation_pure_and_other_io_behind_ports() {
        let backend = StandardNativeToolBackend::new(Ports { calls: Vec::new() }, Locale::En);
        let mut registry = NativeToolRegistry::new(backend, Locale::En);
        let schemas = registry.schemas();
        assert_eq!(schemas.len(), 3);
        assert!(registry.contains("calculate"));
        assert!(registry.contains("weather"));
        assert!(registry.contains("bot_capabilities"));
        assert!(!registry.contains("web_fetch"));

        assert_eq!(
            registry
                .execute("calculate", &json!({"expression": "2 ** 10"}), "call-1")
                .output,
            "1024"
        );
        assert!(
            registry
                .execute("bot_capabilities", &json!({}), "call-3")
                .output
                .starts_with("BOT CAPABILITIES:")
        );
        assert!(registry.backend().ports().calls.is_empty());
        assert_eq!(
            registry
                .execute("weather", &json!({"location": "Synthetic City"}), "call-2")
                .output,
            "external"
        );
        assert_eq!(registry.backend().ports().calls, [NativeTool::Weather]);
    }
    #[test]
    fn backends_run_every_call_sequentially_unless_they_opt_in() {
        let mut registry = registry(None);
        assert!(
            registry
                .concurrent_call("weather", &json!({}), "call")
                .is_none()
        );
        assert!(
            registry
                .concurrent_call("unknown", &json!({}), "call")
                .is_none()
        );
    }

    #[test]
    fn auto_image_model_adds_optional_model_enum_only_when_enabled() {
        let fixed = registry(None);
        let auto = registry(None).with_image_model(Some(ResolvedImageModel::Auto));

        let find_image = |schemas: &[Value]| {
            schemas
                .iter()
                .find(|schema| schema["function"]["name"] == "generate_image")
                .cloned()
                .unwrap_or_default()
        };
        let fixed_schemas = fixed.schemas();
        let auto_schemas = auto.schemas();
        let fixed_image = find_image(&fixed_schemas);
        let auto_image = find_image(&auto_schemas);

        assert_eq!(fixed_image, tool_schema(NativeTool::GenerateImage));
        assert!(fixed_image["function"]["parameters"]["properties"]["model"].is_null());
        assert!(
            auto_image["function"]["description"]
                .as_str()
                .is_some_and(|text| {
                    text.contains("Pick the optional model per call (defaults to seedream)")
                        && !text.contains("configured in /config")
                })
        );
        assert_eq!(
            auto_image["function"]["parameters"]["properties"]["model"]["type"],
            "string"
        );
        assert_eq!(
            auto_image["function"]["parameters"]["properties"]["model"]["enum"],
            json!(["seedream", "chroma", "lustify", "anime"])
        );
        assert_eq!(
            auto_image["function"]["parameters"]["properties"]["model"]["default"],
            "seedream"
        );
        assert_eq!(
            auto_image["function"]["parameters"]["properties"]["model"]["description"],
            "Choose the image model that best fits the request. seedream (default, filtered) for general images, typography, posters and precise edits. Use natural language (max 4000 characters). chroma (unrestricted) for varied scenes, photography and artistic styles. Describe the visual style explicitly (max 7500 characters). lustify (unrestricted) for photorealistic people and portraits. Use natural language or descriptive tags (max 1500 characters). anime (unrestricted) for anime and manga illustrations. Use comma-separated Danbooru tags (max 1500 characters). With edit_photo=true, all non-seedream choices use Qwen Edit. Describe what to change and what to preserve (max 1500 characters)."
        );
        assert_eq!(
            auto_image["function"]["parameters"]["required"],
            json!(["prompt"])
        );
        // Every non-image tool schema stays identical between fixed and auto.
        for (a, b) in fixed_schemas.iter().zip(auto_schemas.iter()) {
            if a["function"]["name"] != "generate_image" {
                assert_eq!(a, b);
            }
        }

        // Fixed mode rejects a model field; Auto mode accepts and normalizes it
        // while rejecting pricier or unknown models.
        assert!(
            fixed
                .check_arguments(
                    "generate_image",
                    json!({"prompt": "cube", "model": "chroma"})
                )
                .is_err_and(|error| error.contains("'model' is not a parameter"))
        );
        assert_eq!(
            auto.check_arguments(
                "generate_image",
                json!({"prompt": "cube", "model": "Chroma"})
            ),
            Ok(json!({"prompt": "cube", "model": "chroma"}))
        );
        assert_eq!(
            auto.check_arguments("generate_image", json!({"prompt": "cube"})),
            Ok(json!({"prompt": "cube"}))
        );
        assert!(
            auto.check_arguments("generate_image", json!({"prompt": "cube", "model": "flux"}))
                .is_err_and(|error| error
                    .contains("'model' must be one of seedream, chroma, lustify, anime"))
        );
    }

    #[test]
    fn standard_backend_ports_default_to_sequential_execution() {
        let backend = StandardNativeToolBackend::new(Ports { calls: Vec::new() }, Locale::En);
        let mut registry = NativeToolRegistry::new(backend, Locale::En);
        assert!(
            registry
                .concurrent_call("weather", &json!({"location": "Synthetic City"}), "call")
                .is_none()
        );
        assert!(registry.backend().ports().calls.is_empty());
    }
}
