//! The uncensored model, reached through Venice for the chats that pick it.

use std::fmt;
use std::sync::Arc;

use bot_adapters::chat_config::ChatConfigRepository;
use bot_core::chat_model::ChatModel;

/// How to reach Venice. Without it the bot offers no uncensored model.
#[derive(Clone, PartialEq, Eq)]
pub struct VeniceOptions {
    pub api_key: String,
    pub base_url: String,
}

impl fmt::Debug for VeniceOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VeniceOptions")
            .field("api_key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .finish()
    }
}

/// Reads the model a chat picked, for work that starts without a message.
pub type ChatModelSource = Arc<dyn Fn(&str) -> ChatModel + Send + Sync>;

/// Scheduled tasks read the setting on each run, so a change also reaches
/// the tasks a chat already has. A failed read uses the standard model.
#[must_use]
pub fn stored_chat_models(database_url: &str) -> ChatModelSource {
    let configs = ChatConfigRepository::new(database_url);
    Arc::new(move |chat_id| match configs.get(chat_id) {
        Ok(config) => config.unwrap_or_default().ai_model,
        Err(error) => {
            eprintln!("task model lookup chat_id={chat_id}: {error}");
            ChatModel::Standard
        }
    })
}

#[cfg(test)]
mod tests {
    use bot_adapters::chat_config::ChatConfigRepository;
    use bot_core::chat_config::ChatConfig;
    use bot_core::chat_model::ChatModel;

    use super::{VeniceOptions, stored_chat_models};

    #[test]
    fn debug_output_hides_the_key() {
        let options = VeniceOptions {
            api_key: "synthetic-venice-key".to_owned(),
            base_url: "https://venice.example.test".to_owned(),
        };
        let debug = format!("{options:?}");
        assert!(debug.contains("https://venice.example.test"));
        assert!(!debug.contains("synthetic-venice-key"));
    }

    #[test]
    fn a_failed_read_uses_the_standard_model() {
        let models = stored_chat_models("not a connection string");
        assert_eq!(models("1"), ChatModel::Standard);
    }

    #[test]
    fn a_chat_uses_the_model_it_stored() -> crate::test_env::TestResult {
        crate::test_env::database_url().map_or(Ok(()), |url| assert_stored_model(&url))
    }

    fn assert_stored_model(url: &str) -> crate::test_env::TestResult {
        let chat = format!("venice-model-{}", rand::random::<u64>());
        let models = stored_chat_models(url);
        assert_eq!(models(&chat), ChatModel::Standard);
        ChatConfigRepository::new(url).set(
            &chat,
            &ChatConfig {
                ai_model: ChatModel::Uncensored,
                ..ChatConfig::default()
            },
        )?;
        assert_eq!(models(&chat), ChatModel::Uncensored);
        Ok(())
    }
}
