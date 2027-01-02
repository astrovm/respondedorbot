//! Typed chat configuration shared by command routing and settings flows.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::chat_model::ChatModel;
use crate::image_model::{StandardImageModel, UncensoredImageModel};

pub const DEFAULT_TIMEZONE_OFFSET: i64 = -3;
pub const DEFAULT_CREDITLESS_USER_HOURLY_LIMIT: i64 = 5;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatConfig {
    pub language: String,
    pub link_mode: String,
    pub ai_command_followups: bool,
    pub ignore_link_fix_followups: bool,
    pub timezone_offset: i64,
    pub ai_random_replies: bool,
    pub creditless_user_hourly_limit: i64,
    /// Charge the group before a member's own credits, up to their hourly
    /// limit. Off: members pay first and the group covers the rest.
    pub group_pays_first: bool,
    /// Don't answer replies to the bot that carry only media, with no text.
    pub ignore_media_replies: bool,
    /// Pay scheduled task runs in a group like an AI message from the member
    /// who created them (hourly allowance, who pays first, then the group).
    pub group_pays_tasks: bool,
    #[serde(default, deserialize_with = "deserialize_chat_model")]
    pub ai_model: ChatModel,
    #[serde(default, deserialize_with = "deserialize_standard_image_model")]
    pub image_model: StandardImageModel,
    #[serde(default, deserialize_with = "deserialize_uncensored_image_model")]
    pub uncensored_image_model: UncensoredImageModel,
}

fn deserialize_or_default<'de, D, T>(
    deserializer: D,
    from_key: fn(&str) -> Option<T>,
) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default,
{
    let value = Value::deserialize(deserializer)?;
    Ok(value.as_str().and_then(from_key).unwrap_or_default())
}

fn deserialize_chat_model<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<ChatModel, D::Error> {
    deserialize_or_default(deserializer, ChatModel::from_key)
}

fn deserialize_standard_image_model<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<StandardImageModel, D::Error> {
    deserialize_or_default(deserializer, StandardImageModel::from_key)
}

fn deserialize_uncensored_image_model<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<UncensoredImageModel, D::Error> {
    deserialize_or_default(deserializer, UncensoredImageModel::from_key)
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self {
            language: "auto".to_owned(),
            link_mode: "reply".to_owned(),
            ai_command_followups: true,
            ignore_link_fix_followups: true,
            timezone_offset: DEFAULT_TIMEZONE_OFFSET,
            ai_random_replies: true,
            creditless_user_hourly_limit: DEFAULT_CREDITLESS_USER_HOURLY_LIMIT,
            group_pays_first: false,
            ignore_media_replies: false,
            group_pays_tasks: true,
            ai_model: ChatModel::Standard,
            image_model: StandardImageModel::Seedream,
            uncensored_image_model: UncensoredImageModel::Auto,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChatConfigError {
    #[error("chat configuration must be a JSON object")]
    InvalidObject,
    #[error("chat configuration field '{field}' is not a valid integer")]
    InvalidInteger { field: &'static str },
}

fn python_string(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => value.clone(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

fn coerce_bool(value: Option<&Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(value)) => *value,
        Some(Value::String(value)) => match value.trim().to_lowercase().as_str() {
            "true" | "1" | "yes" | "on" | "enabled" => true,
            "false" | "0" | "no" | "off" | "disabled" => false,
            _ => default,
        },
        Some(Value::Number(value)) => value.as_f64().is_some_and(|value| value != 0.0),
        Some(Value::Null | Value::Array(_) | Value::Object(_)) | None => default,
    }
}

fn coerce_integer(
    values: &Map<String, Value>,
    field: &'static str,
    default: i64,
) -> Result<i64, ChatConfigError> {
    let value = values.get(field);
    let Some(value) = value else {
        return Ok(default);
    };
    match value {
        Value::Bool(true) => Ok(1),
        Value::Bool(false) => Ok(0),
        Value::Number(value) => value
            .as_i64()
            .or_else(|| value.as_f64().map(|value| value.trunc() as i64))
            .ok_or(ChatConfigError::InvalidInteger { field }),
        Value::String(value) => value
            .trim()
            .parse()
            .map_err(|_| ChatConfigError::InvalidInteger { field }),
        Value::Null | Value::Array(_) | Value::Object(_) => {
            Err(ChatConfigError::InvalidInteger { field })
        }
    }
}

impl ChatConfig {
    pub fn from_json(value: &Value) -> Result<Self, ChatConfigError> {
        let values = value.as_object().ok_or(ChatConfigError::InvalidObject)?;
        let defaults = Self::default();
        Ok(Self {
            language: values
                .get("language")
                .map_or(defaults.language, python_string),
            link_mode: values
                .get("link_mode")
                .map_or(defaults.link_mode, python_string),
            ai_command_followups: coerce_bool(
                values.get("ai_command_followups"),
                defaults.ai_command_followups,
            ),
            ignore_link_fix_followups: coerce_bool(
                values.get("ignore_link_fix_followups"),
                defaults.ignore_link_fix_followups,
            ),
            timezone_offset: coerce_integer(values, "timezone_offset", defaults.timezone_offset)?,
            ai_random_replies: coerce_bool(
                values.get("ai_random_replies"),
                defaults.ai_random_replies,
            ),
            creditless_user_hourly_limit: coerce_integer(
                values,
                "creditless_user_hourly_limit",
                defaults.creditless_user_hourly_limit,
            )?,
            group_pays_first: coerce_bool(
                values.get("group_pays_first"),
                defaults.group_pays_first,
            ),
            ignore_media_replies: coerce_bool(
                values.get("ignore_media_replies"),
                defaults.ignore_media_replies,
            ),
            group_pays_tasks: coerce_bool(
                values.get("group_pays_tasks"),
                defaults.group_pays_tasks,
            ),
            ai_model: values
                .get("ai_model")
                .and_then(Value::as_str)
                .and_then(ChatModel::from_key)
                .unwrap_or(defaults.ai_model),
            image_model: values
                .get("image_model")
                .and_then(Value::as_str)
                .and_then(StandardImageModel::from_key)
                .unwrap_or(defaults.image_model),
            uncensored_image_model: values
                .get("uncensored_image_model")
                .and_then(Value::as_str)
                .and_then(UncensoredImageModel::from_key)
                .unwrap_or(defaults.uncensored_image_model),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ChatConfig, ChatConfigError, ChatModel, StandardImageModel, UncensoredImageModel};

    #[test]
    fn a_model_this_build_does_not_know_reads_as_the_standard_one() {
        for value in [
            json!("other"),
            json!("qwen"),
            json!(null),
            json!(1),
            json!("Uncensored"),
        ] {
            let config = ChatConfig::from_json(&json!({
                "ai_model": value,
                "image_model": value,
                "uncensored_image_model": value,
            }));
            assert_eq!(config, Ok(ChatConfig::default()));
        }
        // Standard mode does not offer "auto"; uncensored mode does.
        let standard_auto = ChatConfig::from_json(&json!({
            "image_model": "auto",
            "uncensored_image_model": "auto",
        }));
        assert_eq!(standard_auto, Ok(ChatConfig::default()));
        let explicit_seedream = ChatConfig::from_json(&json!({
            "uncensored_image_model": "seedream",
        }));
        assert_eq!(
            explicit_seedream.map(|config| config.uncensored_image_model),
            Ok(UncensoredImageModel::Seedream)
        );
        let stored = serde_json::to_value(ChatConfig {
            ai_model: ChatModel::Uncensored,
            image_model: StandardImageModel::Flux,
            uncensored_image_model: UncensoredImageModel::Lustify,
            ..ChatConfig::default()
        });
        assert!(stored.is_ok_and(|stored| stored["ai_model"] == "uncensored"
            && stored["image_model"] == "flux"
            && stored["uncensored_image_model"] == "lustify"));
    }

    #[test]
    fn direct_serde_deserialization_accepts_legacy_and_unknown_model_fields() {
        let legacy = json!({
            "language": "en",
            "link_mode": "reply",
            "ai_command_followups": true,
            "ignore_link_fix_followups": true,
            "timezone_offset": -3,
            "ai_random_replies": true,
            "creditless_user_hourly_limit": 5,
            "group_pays_first": false,
            "ignore_media_replies": false,
            "group_pays_tasks": true
        });
        assert_eq!(
            serde_json::from_value::<ChatConfig>(legacy.clone()).ok(),
            Some(ChatConfig {
                language: "en".to_owned(),
                ..ChatConfig::default()
            })
        );

        let mut with_unknowns = legacy.clone();
        with_unknowns["ai_model"] = json!("retired_chat");
        with_unknowns["image_model"] = json!("auto");
        with_unknowns["uncensored_image_model"] = json!("qwen");
        assert_eq!(
            serde_json::from_value::<ChatConfig>(with_unknowns).ok(),
            Some(ChatConfig {
                language: "en".to_owned(),
                ..ChatConfig::default()
            })
        );

        let mut with_valid = legacy;
        with_valid["ai_model"] = json!("uncensored");
        with_valid["image_model"] = json!("flux");
        with_valid["uncensored_image_model"] = json!("anime");
        assert_eq!(
            serde_json::from_value::<ChatConfig>(with_valid.clone()).ok(),
            Some(ChatConfig {
                language: "en".to_owned(),
                ai_model: ChatModel::Uncensored,
                image_model: StandardImageModel::Flux,
                uncensored_image_model: UncensoredImageModel::Anime,
                ..ChatConfig::default()
            })
        );
        with_valid["uncensored_image_model"] = json!("auto");
        assert_eq!(
            serde_json::from_value::<ChatConfig>(with_valid).ok(),
            Some(ChatConfig {
                language: "en".to_owned(),
                ai_model: ChatModel::Uncensored,
                image_model: StandardImageModel::Flux,
                uncensored_image_model: UncensoredImageModel::Auto,
                ..ChatConfig::default()
            })
        );
    }

    #[test]
    fn defaults_match_the_existing_python_service() {
        assert_eq!(ChatConfig::from_json(&json!({})), Ok(ChatConfig::default()));
    }

    #[test]
    fn normalizes_supported_stored_shapes() {
        assert_eq!(
            ChatConfig::from_json(&json!({
                "language": "en",
                "link_mode": "replace",
                "ai_command_followups": "off",
                "ignore_link_fix_followups": 0,
                "timezone_offset": "4",
                "ai_random_replies": "enabled",
                "creditless_user_hourly_limit": 9.8,
                "group_pays_first": "on",
                "ignore_media_replies": 1,
                "group_pays_tasks": "off",
                "ai_model": "uncensored",
                "image_model": "nano_banana",
                "uncensored_image_model": "lustify"
            })),
            Ok(ChatConfig {
                language: "en".to_owned(),
                link_mode: "replace".to_owned(),
                ai_command_followups: false,
                ignore_link_fix_followups: false,
                timezone_offset: 4,
                ai_random_replies: true,
                creditless_user_hourly_limit: 9,
                group_pays_first: true,
                ignore_media_replies: true,
                group_pays_tasks: false,
                ai_model: ChatModel::Uncensored,
                image_model: StandardImageModel::NanoBanana,
                uncensored_image_model: UncensoredImageModel::Lustify,
            })
        );
    }

    #[test]
    fn invalid_integer_fields_are_explicit() {
        assert_eq!(
            ChatConfig::from_json(&json!({"timezone_offset": "later"})),
            Err(ChatConfigError::InvalidInteger {
                field: "timezone_offset"
            })
        );
        assert_eq!(
            ChatConfig::from_json(&json!([])),
            Err(ChatConfigError::InvalidObject)
        );
    }

    #[test]
    fn coerces_python_style_scalars_and_rejects_structured_integers() {
        let config = ChatConfig::from_json(&json!({
            "language": null,
            "link_mode": true,
            "ai_command_followups": false,
            "ignore_link_fix_followups": " Disabled ",
            "ai_random_replies": "maybe",
            "timezone_offset": true,
            "creditless_user_hourly_limit": 3.7
        }));
        let defaults = ChatConfig::default();
        assert_eq!(
            config,
            Ok(ChatConfig {
                language: "None".to_owned(),
                link_mode: "True".to_owned(),
                ai_command_followups: false,
                ignore_link_fix_followups: false,
                timezone_offset: 1,
                ai_random_replies: defaults.ai_random_replies,
                creditless_user_hourly_limit: 3,
                group_pays_first: false,
                ignore_media_replies: false,
                group_pays_tasks: true,
                ai_model: ChatModel::Standard,
                image_model: StandardImageModel::Seedream,
                uncensored_image_model: UncensoredImageModel::Auto,
            })
        );
        let mixed = ChatConfig::from_json(&json!({
            "language": false,
            "link_mode": 5,
            "timezone_offset": false,
            "ai_random_replies": [1]
        }));
        assert_eq!(
            mixed.as_ref().map(|config| (
                config.language.as_str(),
                config.link_mode.as_str(),
                config.timezone_offset,
                config.ai_random_replies
            )),
            Ok(("False", "5", 0, defaults.ai_random_replies))
        );
        let structured = ChatConfig::from_json(&json!({"language": ["es"], "link_mode": {"a": 1}}));
        assert_eq!(
            structured
                .as_ref()
                .map(|config| (config.language.as_str(), config.link_mode.as_str())),
            Ok(("[\"es\"]", "{\"a\":1}"))
        );
        for field in ["timezone_offset", "creditless_user_hourly_limit"] {
            assert_eq!(
                ChatConfig::from_json(&json!({ field: null })),
                Err(ChatConfigError::InvalidInteger { field })
            );
        }
    }
}
