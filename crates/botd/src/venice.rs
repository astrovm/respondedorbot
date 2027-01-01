//! The uncensored model, reached through Venice for the chats that pick it.

use std::fmt;

use bot_adapters::chat_config::ChatConfigRepository;
use bot_core::image_model::{ChatModels, SelectedImageModels};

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

/// Reads the chat and image models a chat picked, for work that starts
/// without a message.
pub type ChatModelSource = Box<dyn Fn(&str) -> Result<ChatModels, String> + Send>;

pub fn stored_chat_models(database_url: &str) -> ChatModelSource {
    let configs = ChatConfigRepository::new(database_url);
    Box::new(move |chat_id| {
        configs
            .get(chat_id)
            .map(|config| {
                let config = config.unwrap_or_default();
                ChatModels {
                    chat: config.ai_model,
                    images: SelectedImageModels {
                        standard: config.image_model,
                        uncensored: config.uncensored_image_model,
                    },
                }
            })
            .map_err(|error| error.to_string())
    })
}

#[cfg(test)]
mod tests {
    use bot_adapters::chat_config::ChatConfigRepository;
    use bot_core::chat_config::ChatConfig;
    use bot_core::chat_model::ChatModel;
    use bot_core::image_model::{
        ChatModels, SelectedImageModels, StandardImageModel, UncensoredImageModel,
    };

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
    fn a_failed_read_picks_no_model() {
        let models = stored_chat_models("not a connection string");
        assert!(models("1").is_err());
    }

    #[test]
    fn a_chat_uses_the_model_it_stored() -> crate::test_env::TestResult {
        crate::test_env::database_url().map_or(Ok(()), |url| assert_stored_model(&url))
    }

    fn assert_stored_model(url: &str) -> crate::test_env::TestResult {
        let chat = format!("venice-model-{}", rand::random::<u64>());
        let models = stored_chat_models(url);
        assert_eq!(models(&chat), Ok(ChatModels::default()));
        ChatConfigRepository::new(url).set(
            &chat,
            &ChatConfig {
                ai_model: ChatModel::Uncensored,
                image_model: StandardImageModel::Flux,
                uncensored_image_model: UncensoredImageModel::Chroma,
                ..ChatConfig::default()
            },
        )?;
        assert_eq!(
            models(&chat),
            Ok(ChatModels {
                chat: ChatModel::Uncensored,
                images: SelectedImageModels {
                    standard: StandardImageModel::Flux,
                    uncensored: UncensoredImageModel::Chroma,
                },
            })
        );
        Ok(())
    }
}
