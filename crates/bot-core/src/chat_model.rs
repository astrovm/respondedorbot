//! The AI models a chat can pick in its settings.

use serde::{Deserialize, Serialize};

use crate::provider_pricing::{DEEPSEEK_MODEL, VENICE_UNCENSORED_MODEL};

/// The model that writes a chat's replies, summaries and scheduled tasks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatModel {
    /// DeepSeek, through OpenRouter.
    #[default]
    Standard,
    /// The same DeepSeek without content filters, through Venice. Only
    /// offered when the bot has a Venice key.
    Uncensored,
}

impl ChatModel {
    pub const ALL: [Self; 2] = [Self::Standard, Self::Uncensored];

    /// The name in the chat's stored settings and in the menu's buttons.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Uncensored => "uncensored",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.key() == key)
    }

    /// The name its provider knows the model by.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Standard => DEEPSEEK_MODEL,
            Self::Uncensored => VENICE_UNCENSORED_MODEL,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ChatModel;

    #[test]
    fn keys_read_back_and_match_what_settings_store() {
        for (model, key) in [
            (ChatModel::Standard, "standard"),
            (ChatModel::Uncensored, "uncensored"),
        ] {
            assert_eq!(model.key(), key);
            assert_eq!(ChatModel::from_key(key), Some(model));
            assert_eq!(serde_json::to_value(model).ok(), Some(key.into()));
        }
        assert_eq!(ChatModel::from_key("unknown"), None);
        assert_eq!(ChatModel::default(), ChatModel::Standard);
    }

    #[test]
    fn each_model_has_its_provider_id() {
        assert_eq!(
            ChatModel::Standard.id(),
            "deepseek/deepseek-v4.1-flash-1214"
        );
        assert_eq!(
            ChatModel::Uncensored.id(),
            "deepseek-v4-1-flash-1214-unrestricted"
        );
    }
}
