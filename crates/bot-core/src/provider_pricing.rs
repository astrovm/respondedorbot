//! Provider model identifiers and non-catalog service pricing constants.

pub const PRICING_VERSION: &str = "2027-01-01";
/// What Telegram pays out per Star, in millionths of a US dollar.
pub const STAR_PAYOUT_USD_MICROS: i128 = 13_000;
/// What one credit unit sells for at the Stars payout: 25 Stars buy 5,000
/// units, so US$0.325 / 5,000.
pub const CREDIT_UNIT_PRICE_USD_MICROS: i128 = 65;
/// AI replies cost the provider's price plus this much, in percent.
pub const AI_MARKUP_PERCENT: i128 = 30;
/// Provider cost one credit unit pays for, so the money from a pack covers
/// the AI it buys plus [`AI_MARKUP_PERCENT`].
pub const CREDIT_UNIT_USD_MICROS: i128 =
    CREDIT_UNIT_PRICE_USD_MICROS * 100 / (100 + AI_MARKUP_PERCENT);

pub const DEEPSEEK_MODEL: &str = "deepseek/deepseek-v4.1-flash-1214";
/// Venice's build of [`DEEPSEEK_MODEL`] without content filters.
pub const VENICE_UNCENSORED_MODEL: &str = "deepseek-v4-1-flash-1214-unrestricted";
pub const DEEPSEEK_FLASH_MODEL: &str = "deepseek/deepseek-v4-flash";
pub const OPENROUTER_TRANSCRIPTION_MODEL: &str = "microsoft/mai-transcribe-2";

/// An image model and the most one picture from it can cost the provider,
/// which is what an image holds from the payer's balance until the reply
/// settles at the cost OpenRouter reports, or at Venice's published price.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageModel {
    pub id: &'static str,
    /// Who runs the model: [`OPENROUTER_PROVIDER`] or [`VENICE_PROVIDER`].
    pub provider: &'static str,
    /// The `modalities` the model accepts on OpenRouter. An image-only model
    /// refuses a request that also asks for text.
    pub modalities: &'static [&'static str],
    /// The resolution tier on Venice models that take one (`"1K"`). `None`
    /// for OpenRouter models, exact-canvas Venice models (which take pixel
    /// width and height), and edit models without resolution tiers.
    pub resolution: Option<&'static str>,
    /// Aspect ratio to substitute when `"4:3"` is requested on a Venice model
    /// that does not accept `"4:3"`.
    pub fallback_4_3: Option<&'static str>,
    pub max_usd_micros: i128,
}

/// Seedream 5.5 on OpenRouter: US$0.035 for the 2560x1440 picture it makes by
/// default (measured on 2026-11-23), plus US$0.008 for a starting picture.
pub const SEEDREAM_IMAGE_MODEL: ImageModel = ImageModel {
    id: "bytedance-seed/seedream-5-5",
    provider: OPENROUTER_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 50_000,
};

/// FLUX 3.1 on OpenRouter. Token-billed; the hold covers up to US$0.10 and
/// settles at the cost OpenRouter reports.
pub const FLUX_IMAGE_MODEL: ImageModel = ImageModel {
    id: "black-forest-labs/flux-3-1-image",
    provider: OPENROUTER_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 100_000,
};

/// Nano Banana 3 on OpenRouter. Outputs both image and text modalities;
/// settles at the cost OpenRouter reports.
pub const NANO_BANANA_IMAGE_MODEL: ImageModel = ImageModel {
    id: "google/gemini-nano-banana-3",
    provider: OPENROUTER_PROVIDER,
    modalities: &["image", "text"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 250_000,
};

/// GPT Image 2.6 Sunburst on OpenRouter. Bills US$30 per million image
/// tokens; settles at the cost OpenRouter reports.
pub const GPT_IMAGE_MODEL: ImageModel = ImageModel {
    id: "openai/gpt-image-2.6-sunburst",
    provider: OPENROUTER_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 400_000,
};

/// Seedream 5.5 through Venice (1K, US$0.03 published on 2027-01-01).
pub const VENICE_SEEDREAM_IMAGE_MODEL: ImageModel = ImageModel {
    id: "seedream-v5-5",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: Some("1K"),
    fallback_4_3: None,
    max_usd_micros: 30_000,
};

/// Seedream 5.5 photo editing through Venice (1K US$0.03 + US$0.012 input
/// image, `inputImages.included: 0` on 2027-01-01).
pub const VENICE_SEEDREAM_EDIT_MODEL: ImageModel = ImageModel {
    id: "seedream-v5-5-edit",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: Some("1K"),
    fallback_4_3: None,
    max_usd_micros: 42_000,
};

/// Qwen Image 3.5 through Venice (1K, US$0.02 published on 2027-01-01).
/// Venice's constraints omit `4:3`, so `4:3` maps to `3:2`.
pub const VENICE_QWEN_IMAGE_MODEL: ImageModel = ImageModel {
    id: "qwen-image-3-5",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: Some("1K"),
    fallback_4_3: Some("3:2"),
    max_usd_micros: 20_000,
};

/// Qwen Image 3.5 photo editing through Venice (1K US$0.02 + US$0.01 input
/// image, `inputImages.included: 0` on 2027-01-01).
pub const VENICE_QWEN_EDIT_MODEL: ImageModel = ImageModel {
    id: "qwen-image-3-5-edit",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: Some("1K"),
    fallback_4_3: Some("3:2"),
    max_usd_micros: 30_000,
};

/// Chroma through Venice (private, exact canvas, US$0.01 on 2027-01-01).
pub const VENICE_CHROMA_IMAGE_MODEL: ImageModel = ImageModel {
    id: "chroma",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 10_000,
};

/// Lustify v8 through Venice (private, exact canvas, US$0.01 on 2027-01-01).
pub const VENICE_LUSTIFY_IMAGE_MODEL: ImageModel = ImageModel {
    id: "lustify-v8",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 10_000,
};

/// Anime (WAI) through Venice (private, exact canvas, US$0.01 on 2027-01-01).
pub const VENICE_ANIME_IMAGE_MODEL: ImageModel = ImageModel {
    id: "wai-Illustrious",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 10_000,
};

/// Qwen Edit Unrestricted through Venice (private, flat US$0.04 on
/// 2027-01-01), used for photo edits when a chat selects a generate-only
/// private Venice model.
pub const VENICE_QWEN_UNRESTRICTED_EDIT_MODEL: ImageModel = ImageModel {
    id: "qwen-edit-uncensored",
    provider: VENICE_PROVIDER,
    modalities: &["image"],
    resolution: None,
    fallback_4_3: None,
    max_usd_micros: 40_000,
};

pub const FIRECRAWL_SEARCH_MAX_CREDITS: i128 = 2;
pub const FIRECRAWL_STANDARD_USD_MICROS_PER_CREDIT: i128 = 830;
pub const YOUTUBE_TRANSCRIPT_USD_MICROS_PER_SUCCESS: i128 = 3_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPricing {
    pub input_per_million: i128,
    pub cached_input_per_million: Option<i128>,
    pub cache_write_per_million: Option<i128>,
    pub audio_input_per_million: Option<i128>,
    pub output_per_million: i128,
}

/// The provider name in the billing segments of OpenRouter calls.
pub const OPENROUTER_PROVIDER: &str = "openrouter";

/// The provider name in the billing segments of Venice calls.
pub const VENICE_PROVIDER: &str = "venice";

/// What Venice charges for [`VENICE_UNCENSORED_MODEL`], as published on
/// 2026-12-26. It sizes the hold before a call. The charge is the cost Venice
/// reports, and these rates only replace one that is missing.
pub const VENICE_UNCENSORED_PRICING: TokenPricing = TokenPricing {
    input_per_million: 75_000,
    cached_input_per_million: Some(3_750),
    cache_write_per_million: None,
    audio_input_per_million: None,
    output_per_million: 300_000,
};
