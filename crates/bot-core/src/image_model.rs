//! The image models a chat can pick in its settings, one choice per mode.

use serde::{Deserialize, Serialize};

use crate::chat_model::ChatModel;
use crate::provider_pricing::{
    FLUX_IMAGE_MODEL, GPT_IMAGE_MODEL, ImageModel, NANO_BANANA_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL,
    VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL, VENICE_LUSTIFY_IMAGE_MODEL,
    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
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

/// The low-cost image models the chat model may pick per request in Auto mode.
/// Pricier OpenRouter models (FLUX, Nano Banana, GPT Image) are never part of
/// Auto selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoImageModel {
    #[default]
    Seedream,
    Chroma,
    Lustify,
    Anime,
}

impl AutoImageModel {
    pub const ALL: [Self; 4] = [Self::Seedream, Self::Chroma, Self::Lustify, Self::Anime];

    /// The key accepted by the `generate_image` tool in Auto mode.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Seedream => "seedream",
            Self::Chroma => "chroma",
            Self::Lustify => "lustify",
            Self::Anime => "anime",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.key() == key)
    }

    /// Returns `(generate_model, edit_model)` for this Auto choice.
    #[must_use]
    pub const fn models(self) -> (ImageModel, ImageModel) {
        match self {
            Self::Seedream => (SEEDREAM_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL),
            Self::Chroma => (
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            Self::Lustify => (
                VENICE_LUSTIFY_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            Self::Anime => (
                VENICE_ANIME_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
        }
    }
}

/// What a chat's active mode uses for `generate_image`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedImageModel {
    /// One fixed `(generate_model, edit_model)` pair for every call.
    Fixed(ImageModel, ImageModel),
    /// The chat model picks per call among [`AutoImageModel::ALL`].
    Auto,
}

impl ResolvedImageModel {
    #[must_use]
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Resolves `(generate_model, edit_model)` for one `generate_image` call.
    /// Fixed mode always uses its configured pair; Auto mode defaults to
    /// Seedream when no model is passed.
    #[must_use]
    pub const fn models_for(self, choice: Option<AutoImageModel>) -> (ImageModel, ImageModel) {
        match self {
            Self::Fixed(generate, edit) => (generate, edit),
            Self::Auto => match choice {
                Some(model) => model.models(),
                None => AutoImageModel::Seedream.models(),
            },
        }
    }
}

/// Image model options for Uncensored mode: `Auto` (default, letting the chat
/// model pick among low-cost models per request), the OpenRouter models from
/// Standard mode, and Venice's private uncensored models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncensoredImageModel {
    #[default]
    Auto,
    Seedream,
    Flux,
    NanoBanana,
    GptImage,
    Chroma,
    Lustify,
    Anime,
}

impl UncensoredImageModel {
    pub const ALL: [Self; 8] = [
        Self::Auto,
        Self::Seedream,
        Self::Flux,
        Self::NanoBanana,
        Self::GptImage,
        Self::Chroma,
        Self::Lustify,
        Self::Anime,
    ];

    /// The key stored in chat settings and callback data.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Seedream => "seedream",
            Self::Flux => "flux",
            Self::NanoBanana => "nano_banana",
            Self::GptImage => "gpt_image",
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
            Self::Auto => "Auto",
            Self::Seedream => "Seedream 5.5",
            Self::Flux => "FLUX 3.1",
            Self::NanoBanana => "Nano Banana 3",
            Self::GptImage => "GPT Image 2.6",
            Self::Chroma => "Chroma",
            Self::Lustify => "Lustify v8",
            Self::Anime => "Anime (WAI)",
        }
    }

    /// Resolves this choice to either Auto selection or a fixed
    /// `(generate_model, edit_model)` pair. OpenRouter choices edit with the
    /// same model; Venice private models pair with `qwen-edit-uncensored`.
    #[must_use]
    pub const fn resolve(self) -> ResolvedImageModel {
        match self {
            Self::Auto => ResolvedImageModel::Auto,
            Self::Seedream => ResolvedImageModel::Fixed(SEEDREAM_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL),
            Self::Flux => ResolvedImageModel::Fixed(FLUX_IMAGE_MODEL, FLUX_IMAGE_MODEL),
            Self::NanoBanana => {
                ResolvedImageModel::Fixed(NANO_BANANA_IMAGE_MODEL, NANO_BANANA_IMAGE_MODEL)
            }
            Self::GptImage => ResolvedImageModel::Fixed(GPT_IMAGE_MODEL, GPT_IMAGE_MODEL),
            Self::Chroma => ResolvedImageModel::Fixed(
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            Self::Lustify => ResolvedImageModel::Fixed(
                VENICE_LUSTIFY_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            Self::Anime => ResolvedImageModel::Fixed(
                VENICE_ANIME_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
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
    /// Returns the resolved image selection for `chat_model`.
    #[must_use]
    pub const fn resolve(self, chat_model: ChatModel) -> ResolvedImageModel {
        match chat_model {
            ChatModel::Standard => {
                let model = self.standard.model();
                ResolvedImageModel::Fixed(model, model)
            }
            ChatModel::Uncensored => self.uncensored.resolve(),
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
                uncensored: UncensoredImageModel::Auto,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AutoImageModel, ChatModels, ResolvedImageModel, SelectedImageModels, StandardImageModel,
        UncensoredImageModel,
    };
    use crate::chat_model::ChatModel;
    use crate::provider_pricing::{
        FLUX_IMAGE_MODEL, GPT_IMAGE_MODEL, NANO_BANANA_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL,
        VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL, VENICE_LUSTIFY_IMAGE_MODEL,
        VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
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
            let resolved = SelectedImageModels {
                standard: choice,
                uncensored: UncensoredImageModel::Auto,
            }
            .resolve(ChatModel::Standard);
            assert_eq!(resolved, ResolvedImageModel::Fixed(model, model));
            assert!(!resolved.is_auto());
            assert_eq!(resolved.models_for(None), (model, model));
            assert_eq!(
                resolved.models_for(Some(AutoImageModel::Chroma)),
                (model, model)
            );
        }
        for unknown in ["auto", "unknown"] {
            assert_eq!(StandardImageModel::from_key(unknown), None);
        }
        assert_eq!(StandardImageModel::default(), StandardImageModel::Seedream);
    }

    #[test]
    fn auto_image_models_only_allow_low_cost_choices() {
        for (choice, key, gen_model, edit_model) in [
            (
                AutoImageModel::Seedream,
                "seedream",
                SEEDREAM_IMAGE_MODEL,
                SEEDREAM_IMAGE_MODEL,
            ),
            (
                AutoImageModel::Chroma,
                "chroma",
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            (
                AutoImageModel::Lustify,
                "lustify",
                VENICE_LUSTIFY_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
            (
                AutoImageModel::Anime,
                "anime",
                VENICE_ANIME_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ),
        ] {
            assert_eq!(choice.key(), key);
            assert_eq!(AutoImageModel::from_key(key), Some(choice));
            assert_eq!(serde_json::to_value(choice).ok(), Some(key.into()));
            assert_eq!(choice.models(), (gen_model, edit_model));
            assert_eq!(
                ResolvedImageModel::Auto.models_for(Some(choice)),
                (gen_model, edit_model)
            );
        }
        assert_eq!(
            ResolvedImageModel::Auto.models_for(None),
            (SEEDREAM_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL)
        );
        assert!(ResolvedImageModel::Auto.is_auto());
        assert_eq!(AutoImageModel::default(), AutoImageModel::Seedream);
        for disallowed in [
            "auto",
            "flux",
            "nano_banana",
            "gpt_image",
            "qwen",
            "unknown",
        ] {
            assert_eq!(AutoImageModel::from_key(disallowed), None, "{disallowed}");
        }
    }

    #[test]
    fn uncensored_image_models_round_trip_and_map_to_auto_openrouter_or_venice() {
        assert_eq!(UncensoredImageModel::Auto.key(), "auto");
        assert_eq!(UncensoredImageModel::Auto.label(), "Auto");
        assert_eq!(
            UncensoredImageModel::from_key("auto"),
            Some(UncensoredImageModel::Auto)
        );
        assert_eq!(
            serde_json::to_value(UncensoredImageModel::Auto).ok(),
            Some("auto".into())
        );
        assert_eq!(
            UncensoredImageModel::Auto.resolve(),
            ResolvedImageModel::Auto
        );
        assert_eq!(
            SelectedImageModels {
                standard: StandardImageModel::Flux,
                uncensored: UncensoredImageModel::Auto,
            }
            .resolve(ChatModel::Uncensored),
            ResolvedImageModel::Auto
        );

        for (choice, key, label, gen_model, edit_model) in [
            (
                UncensoredImageModel::Seedream,
                "seedream",
                "Seedream 5.5",
                SEEDREAM_IMAGE_MODEL,
                SEEDREAM_IMAGE_MODEL,
            ),
            (
                UncensoredImageModel::Flux,
                "flux",
                "FLUX 3.1",
                FLUX_IMAGE_MODEL,
                FLUX_IMAGE_MODEL,
            ),
            (
                UncensoredImageModel::NanoBanana,
                "nano_banana",
                "Nano Banana 3",
                NANO_BANANA_IMAGE_MODEL,
                NANO_BANANA_IMAGE_MODEL,
            ),
            (
                UncensoredImageModel::GptImage,
                "gpt_image",
                "GPT Image 2.6",
                GPT_IMAGE_MODEL,
                GPT_IMAGE_MODEL,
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
            let resolved = ResolvedImageModel::Fixed(gen_model, edit_model);
            assert_eq!(choice.resolve(), resolved);
            assert!(!resolved.is_auto());
            assert_eq!(
                SelectedImageModels {
                    standard: StandardImageModel::Flux,
                    uncensored: choice,
                }
                .resolve(ChatModel::Uncensored),
                resolved
            );
        }
        for retired in ["qwen", "unknown"] {
            assert_eq!(UncensoredImageModel::from_key(retired), None);
        }
        assert_eq!(UncensoredImageModel::default(), UncensoredImageModel::Auto);
        assert_eq!(
            ChatModels::from_chat(ChatModel::Uncensored),
            ChatModels {
                chat: ChatModel::Uncensored,
                images: SelectedImageModels::default(),
            }
        );
    }
}
