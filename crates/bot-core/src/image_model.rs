//! The image models a chat can pick in its settings, one choice per mode.

use serde::{Deserialize, Serialize};

use crate::chat_model::ChatModel;
use crate::provider_pricing::{
    FLUX_IMAGE_MODEL, GPT_IMAGE_MODEL, ImageModel, NANO_BANANA_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL,
    VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL, VENICE_LUSTIFY_IMAGE_MODEL,
    VENICE_QWEN_EDIT_MODEL, VENICE_QWEN_IMAGE_MODEL, VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
    VENICE_SEEDREAM_EDIT_MODEL, VENICE_SEEDREAM_IMAGE_MODEL,
};

/// Image model options for Standard mode (OpenRouter). Each option handles
/// both new pictures and photo edits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandardImageModel {
    #[default]
    Seedream,
    Flux,
    NanoBanana,
    GptImage,
}

impl StandardImageModel {
    pub const ALL: [Self; 4] = [Self::Seedream, Self::Flux, Self::NanoBanana, Self::GptImage];

    /// The key stored in chat settings and callback data.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Seedream => "seedream",
            Self::Flux => "flux",
            Self::NanoBanana => "nano_banana",
            Self::GptImage => "gpt_image",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.key() == key)
    }

    /// Button and summary label in `/config`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Seedream => "Seedream 5.5",
            Self::Flux => "FLUX 3.1",
            Self::NanoBanana => "Nano Banana 3",
            Self::GptImage => "GPT Image 2.6",
        }
    }

    /// The OpenRouter model used for both new pictures and photo edits.
    #[must_use]
    pub const fn model(self) -> ImageModel {
        match self {
            Self::Seedream => SEEDREAM_IMAGE_MODEL,
            Self::Flux => FLUX_IMAGE_MODEL,
            Self::NanoBanana => NANO_BANANA_IMAGE_MODEL,
            Self::GptImage => GPT_IMAGE_MODEL,
        }
    }
}

/// Image model options for Uncensored mode (Venice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncensoredImageModel {
    #[default]
    Seedream,
    Qwen,
    Chroma,
    Lustify,
    Anime,
}

impl UncensoredImageModel {
    pub const ALL: [Self; 5] = [
        Self::Seedream,
        Self::Qwen,
        Self::Chroma,
        Self::Lustify,
        Self::Anime,
    ];

    /// The key stored in chat settings and callback data.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Seedream => "seedream",
            Self::Qwen => "qwen",
            Self::Chroma => "chroma",
            Self::Lustify => "lustify",
            Self::Anime => "anime",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.key() == key)
    }

    /// Button and summary label in `/config`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Seedream => "Seedream 5.5",
            Self::Qwen => "Qwen Image 3.5",
            Self::Chroma => "Chroma",
            Self::Lustify => "Lustify v8",
            Self::Anime => "Anime (WAI)",
        }
    }

    /// The Venice model for new pictures from text.
    #[must_use]
    pub const fn generate_model(self) -> ImageModel {
        match self {
            Self::Seedream => VENICE_SEEDREAM_IMAGE_MODEL,
            Self::Qwen => VENICE_QWEN_IMAGE_MODEL,
            Self::Chroma => VENICE_CHROMA_IMAGE_MODEL,
            Self::Lustify => VENICE_LUSTIFY_IMAGE_MODEL,
            Self::Anime => VENICE_ANIME_IMAGE_MODEL,
        }
    }

    /// The Venice model for photo edits. Models without their own edit
    /// variant pair with `qwen-edit-uncensored`.
    #[must_use]
    pub const fn edit_model(self) -> ImageModel {
        match self {
            Self::Seedream => VENICE_SEEDREAM_EDIT_MODEL,
            Self::Qwen => VENICE_QWEN_EDIT_MODEL,
            Self::Chroma | Self::Lustify | Self::Anime => VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
        }
    }
}

/// The image models stored for a chat, one per mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectedImageModels {
    pub standard: StandardImageModel,
    pub uncensored: UncensoredImageModel,
}

impl SelectedImageModels {
    /// Returns `(generate_model, edit_model)` for `chat_model`.
    #[must_use]
    pub const fn resolve(self, chat_model: ChatModel) -> (ImageModel, ImageModel) {
        match chat_model {
            ChatModel::Standard => {
                let model = self.standard.model();
                (model, model)
            }
            ChatModel::Uncensored => (
                self.uncensored.generate_model(),
                self.uncensored.edit_model(),
            ),
        }
    }
}

/// The chat and image models read once for a scheduled task run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChatModels {
    pub chat: ChatModel,
    pub images: SelectedImageModels,
}

impl ChatModels {
    #[must_use]
    pub const fn from_chat(chat: ChatModel) -> Self {
        Self {
            chat,
            images: SelectedImageModels {
                standard: StandardImageModel::Seedream,
                uncensored: UncensoredImageModel::Seedream,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ChatModels, SelectedImageModels, StandardImageModel, UncensoredImageModel};
    use crate::chat_model::ChatModel;
    use crate::provider_pricing::{
        FLUX_IMAGE_MODEL, GPT_IMAGE_MODEL, NANO_BANANA_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL,
        VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL, VENICE_LUSTIFY_IMAGE_MODEL,
        VENICE_QWEN_EDIT_MODEL, VENICE_QWEN_IMAGE_MODEL, VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
        VENICE_SEEDREAM_EDIT_MODEL, VENICE_SEEDREAM_IMAGE_MODEL,
    };

    #[test]
    fn standard_image_models_round_trip_and_map_to_openrouter() {
        for (choice, key, label, model) in [
            (
                StandardImageModel::Seedream,
                "seedream",
                "Seedream 5.5",
                SEEDREAM_IMAGE_MODEL,
            ),
            (
                StandardImageModel::Flux,
                "flux",
                "FLUX 3.1",
                FLUX_IMAGE_MODEL,
            ),
            (
                StandardImageModel::NanoBanana,
                "nano_banana",
                "Nano Banana 3",
                NANO_BANANA_IMAGE_MODEL,
            ),
            (
                StandardImageModel::GptImage,
                "gpt_image",
                "GPT Image 2.6",
                GPT_IMAGE_MODEL,
            ),
        ] {
            assert_eq!(choice.key(), key);
            assert_eq!(choice.label(), label);
            assert_eq!(StandardImageModel::from_key(key), Some(choice));
            assert_eq!(serde_json::to_value(choice).ok(), Some(key.into()));
            assert_eq!(choice.model(), model);
            assert_eq!(
                SelectedImageModels {
                    standard: choice,
                    uncensored: UncensoredImageModel::Chroma,
                }
                .resolve(ChatModel::Standard),
                (model, model)
            );
        }
        assert_eq!(StandardImageModel::from_key("unknown"), None);
        assert_eq!(StandardImageModel::default(), StandardImageModel::Seedream);
    }

    #[test]
    fn uncensored_image_models_round_trip_and_map_to_venice() {
        for (choice, key, label, gen_model, edit_model) in [
            (
                UncensoredImageModel::Seedream,
                "seedream",
                "Seedream 5.5",
                VENICE_SEEDREAM_IMAGE_MODEL,
                VENICE_SEEDREAM_EDIT_MODEL,
            ),
            (
                UncensoredImageModel::Qwen,
                "qwen",
                "Qwen Image 3.5",
                VENICE_QWEN_IMAGE_MODEL,
                VENICE_QWEN_EDIT_MODEL,
            ),
            (
                UncensoredImageModel::Chroma,
                "chroma",
                "Chroma",
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            (
                UncensoredImageModel::Lustify,
                "lustify",
                "Lustify v8",
                VENICE_LUSTIFY_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            (
                UncensoredImageModel::Anime,
                "anime",
                "Anime (WAI)",
                VENICE_ANIME_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
        ] {
            assert_eq!(choice.key(), key);
            assert_eq!(choice.label(), label);
            assert_eq!(UncensoredImageModel::from_key(key), Some(choice));
            assert_eq!(serde_json::to_value(choice).ok(), Some(key.into()));
            assert_eq!(choice.generate_model(), gen_model);
            assert_eq!(choice.edit_model(), edit_model);
            assert_eq!(
                SelectedImageModels {
                    standard: StandardImageModel::Flux,
                    uncensored: choice,
                }
                .resolve(ChatModel::Uncensored),
                (gen_model, edit_model)
            );
        }
        assert_eq!(UncensoredImageModel::from_key("unknown"), None);
        assert_eq!(
            UncensoredImageModel::default(),
            UncensoredImageModel::Seedream
        );
        assert_eq!(
            ChatModels::from_chat(ChatModel::Uncensored),
            ChatModels {
                chat: ChatModel::Uncensored,
                images: SelectedImageModels::default(),
            }
        );
    }
}
