//! Conservative AI reservation estimates used before provider I/O starts.

use thiserror::Error;

use crate::provider_pricing::{
    CREDIT_UNIT_USD_MICROS, DEEPSEEK_MODEL, FIRECRAWL_SEARCH_MAX_CREDITS,
    FIRECRAWL_STANDARD_USD_MICROS_PER_CREDIT, TokenPricing, VENICE_UNCENSORED_MODEL,
    YOUTUBE_TRANSCRIPT_USD_MICROS_PER_SUCCESS,
};

pub const CHAT_OUTPUT_TOKEN_LIMIT: i64 = 1_024;
pub const REASONING_CHAT_OUTPUT_TOKEN_LIMIT: i64 = 8_192;
pub const VISION_OUTPUT_TOKEN_LIMIT: i64 = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenEstimateValue {
    Empty,
    Text(String),
    Image(usize),
    Mapping(Vec<TokenEstimateValue>),
    Sequence(Vec<TokenEstimateValue>),
    Scalar(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EstimatedMessage {
    pub role: TokenEstimateValue,
    pub content: TokenEstimateValue,
    pub name: TokenEstimateValue,
}

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum ReserveEstimateError {
    #[error("AI reserve estimate exceeds the supported integer range")]
    Overflow,
    #[error("AI reserve estimate requires finite audio duration")]
    NonFiniteAudioDuration,
}

#[must_use]
pub fn chat_output_token_limit(model: &str) -> i64 {
    if matches!(
        model.split(':').next(),
        Some(DEEPSEEK_MODEL | VENICE_UNCENSORED_MODEL)
    ) {
        REASONING_CHAT_OUTPUT_TOKEN_LIMIT
    } else {
        CHAT_OUTPUT_TOKEN_LIMIT
    }
}

#[must_use]
pub fn estimate_text_tokens(text: Option<&str>) -> i64 {
    let Some(text) = text.filter(|value| !value.is_empty()) else {
        return 0;
    };
    let characters = text.chars().count();
    i64::try_from(characters.div_ceil(4)).unwrap_or(i64::MAX)
}

#[must_use]
pub fn estimate_nested_tokens(value: &TokenEstimateValue) -> i64 {
    match value {
        TokenEstimateValue::Empty => 0,
        TokenEstimateValue::Text(value) | TokenEstimateValue::Scalar(value) => {
            estimate_text_tokens(Some(value))
        }
        TokenEstimateValue::Image(byte_length) => estimate_text_tokens(Some("input_image"))
            .saturating_add(estimate_image_url_tokens(*byte_length).unwrap_or(i64::MAX)),
        TokenEstimateValue::Mapping(values) | TokenEstimateValue::Sequence(values) => {
            values.iter().fold(0_i64, |total, value| {
                total.saturating_add(estimate_nested_tokens(value))
            })
        }
    }
}

#[must_use]
pub fn estimate_message_tokens(messages: &[EstimatedMessage]) -> i64 {
    messages.iter().fold(0_i64, |total, message| {
        total
            .saturating_add(estimate_nested_tokens(&message.role))
            .saturating_add(estimate_nested_tokens(&message.content))
            .saturating_add(estimate_nested_tokens(&message.name))
    })
}

pub fn estimate_chat_reserve_credit_units_with_pricing(
    system_message: Option<&EstimatedMessage>,
    messages: &[EstimatedMessage],
    max_output_tokens: Option<i64>,
    extra_input_tokens: i64,
    model: &str,
    pricing: &TokenPricing,
) -> Result<i64, ReserveEstimateError> {
    let mut input_tokens = i128::from(estimate_message_tokens(messages))
        .checked_add(i128::from(extra_input_tokens))
        .ok_or(ReserveEstimateError::Overflow)?;
    if let Some(system_message) = system_message {
        input_tokens = input_tokens
            .checked_add(i128::from(estimate_message_tokens(std::slice::from_ref(
                system_message,
            ))))
            .ok_or(ReserveEstimateError::Overflow)?;
    }
    let output_tokens =
        i128::from(max_output_tokens.unwrap_or_else(|| chat_output_token_limit(model)));
    let usd_micros = input_tokens
        .checked_mul(pricing.input_per_million)
        .and_then(|input| {
            output_tokens
                .checked_mul(pricing.output_per_million)
                .and_then(|output| input.checked_add(output))
        })
        .ok_or(ReserveEstimateError::Overflow)?
        / 1_000_000;
    credit_units_from_usd_micros(usd_micros)
}

pub fn estimate_vision_reserve_credit_units_with_pricing(
    prompt_text: &str,
    image_byte_length: usize,
    extra_input_tokens: i64,
    max_output_tokens: i64,
    pricing: &TokenPricing,
) -> Result<i64, ReserveEstimateError> {
    let image_url_tokens = estimate_image_url_tokens(image_byte_length)?;
    let structural_tokens = estimate_text_tokens(Some("user"))
        + estimate_text_tokens(Some("input_text"))
        + estimate_text_tokens(Some("input_image"));
    let input_tokens = i128::from(structural_tokens)
        .checked_add(i128::from(estimate_text_tokens(Some(prompt_text))))
        .and_then(|value| value.checked_add(i128::from(image_url_tokens)))
        .and_then(|value| value.checked_add(i128::from(extra_input_tokens)))
        .ok_or(ReserveEstimateError::Overflow)?;
    let usd_micros = input_tokens
        .checked_mul(pricing.input_per_million)
        .and_then(|input| {
            i128::from(max_output_tokens)
                .checked_mul(pricing.output_per_million)
                .and_then(|output| input.checked_add(output))
        })
        .ok_or(ReserveEstimateError::Overflow)?
        / 1_000_000;
    Ok(credit_units_from_usd_micros(usd_micros)?.max(1))
}

fn estimate_image_url_tokens(image_byte_length: usize) -> Result<i64, ReserveEstimateError> {
    let encoded_length = image_byte_length
        .checked_add(2)
        .and_then(|value| value.checked_div(3))
        .and_then(|value| value.checked_mul(4))
        .ok_or(ReserveEstimateError::Overflow)?;
    let image_url_characters = if image_byte_length == 0 {
        0
    } else {
        23_usize
            .checked_add(encoded_length)
            .ok_or(ReserveEstimateError::Overflow)?
    };
    i64::try_from(image_url_characters.div_ceil(4)).map_err(|_| ReserveEstimateError::Overflow)
}

pub fn estimate_transcription_reserve_credit_units(
    audio_seconds: f64,
    usd_micros_per_hour: i128,
) -> Result<i64, ReserveEstimateError> {
    if !audio_seconds.is_finite() {
        return Err(ReserveEstimateError::NonFiniteAudioDuration);
    }
    let seconds = audio_seconds.max(0.0);
    if seconds <= 0.0 {
        return Ok(1);
    }
    let usd_micros = (seconds * usd_micros_per_hour as f64 / 3_600.0).ceil();
    // `as` saturates at i128::MAX, and a value that large overflows the i64 credit units, so
    // `credit_units_from_usd_micros` already returns `Overflow` for it.
    Ok(credit_units_from_usd_micros(usd_micros as i128)?.max(1))
}

pub fn estimate_firecrawl_reserve_credit_units() -> Result<i64, ReserveEstimateError> {
    credit_units_from_usd_micros(
        FIRECRAWL_SEARCH_MAX_CREDITS * FIRECRAWL_STANDARD_USD_MICROS_PER_CREDIT,
    )
    .map(|units| units.max(1))
}

pub fn estimate_youtube_transcript_reserve_credit_units() -> Result<i64, ReserveEstimateError> {
    credit_units_from_usd_micros(YOUTUBE_TRANSCRIPT_USD_MICROS_PER_SUCCESS)
}

pub fn credit_units_from_usd_micros(usd_micros: i128) -> Result<i64, ReserveEstimateError> {
    if usd_micros <= 0 {
        return Ok(0);
    }
    let units = usd_micros
        .checked_add(CREDIT_UNIT_USD_MICROS - 1)
        .ok_or(ReserveEstimateError::Overflow)?
        / CREDIT_UNIT_USD_MICROS;
    i64::try_from(units).map_err(|_| ReserveEstimateError::Overflow)
}

#[cfg(test)]
mod tests {
    use super::{
        EstimatedMessage, ReserveEstimateError, TokenEstimateValue, TokenPricing,
        chat_output_token_limit, credit_units_from_usd_micros,
        estimate_chat_reserve_credit_units_with_pricing, estimate_firecrawl_reserve_credit_units,
        estimate_message_tokens, estimate_nested_tokens, estimate_text_tokens,
        estimate_transcription_reserve_credit_units,
        estimate_vision_reserve_credit_units_with_pricing,
        estimate_youtube_transcript_reserve_credit_units,
    };

    fn text(value: &str) -> TokenEstimateValue {
        TokenEstimateValue::Text(value.to_owned())
    }

    fn synthetic_pricing() -> TokenPricing {
        TokenPricing {
            input_per_million: 250_000,
            cached_input_per_million: Some(25_000),
            cache_write_per_million: Some(83_333),
            audio_input_per_million: Some(500_000),
            output_per_million: 1_500_000,
        }
    }

    #[test]
    fn preserves_unicode_text_nested_and_message_estimates() {
        assert_eq!(estimate_text_tokens(None), 0);
        assert_eq!(estimate_text_tokens(Some("")), 0);
        assert_eq!(estimate_text_tokens(Some("abcde")), 2);
        assert_eq!(estimate_text_tokens(Some("😀😀😀😀😀")), 2);
        assert_eq!(
            estimate_nested_tokens(&TokenEstimateValue::Mapping(vec![
                text("hello"),
                TokenEstimateValue::Sequence(vec![
                    text("world"),
                    TokenEstimateValue::Scalar("True".to_owned()),
                ]),
            ])),
            5
        );
        let messages = vec![
            EstimatedMessage {
                role: text("user"),
                content: text("hello"),
                name: text("bob"),
            },
            EstimatedMessage {
                role: text("assistant"),
                content: TokenEstimateValue::Sequence(vec![TokenEstimateValue::Mapping(vec![
                    text("text"),
                    text("world"),
                ])]),
                name: TokenEstimateValue::Empty,
            },
        ];
        assert_eq!(estimate_message_tokens(&messages), 10);
        assert_eq!(
            estimate_chat_reserve_credit_units_with_pricing(
                Some(&EstimatedMessage {
                    role: text("system"),
                    content: text("rules"),
                    name: TokenEstimateValue::Empty,
                }),
                &messages,
                None,
                0,
                "deepseek/deepseek-v4.1-flash-1214",
                &TokenPricing {
                    input_per_million: 300_000,
                    cached_input_per_million: Some(6_000),
                    cache_write_per_million: None,
                    audio_input_per_million: None,
                    output_per_million: 1_200_000,
                },
            ),
            Ok(197)
        );
    }

    #[test]
    fn rejects_invalid_or_overflowing_reserve_inputs() {
        assert_eq!(
            estimate_transcription_reserve_credit_units(f64::NAN, 100_000),
            Err(ReserveEstimateError::NonFiniteAudioDuration)
        );
        assert_eq!(
            estimate_vision_reserve_credit_units_with_pricing(
                "",
                usize::MAX,
                0,
                1,
                &synthetic_pricing()
            ),
            Err(ReserveEstimateError::Overflow)
        );
        assert_eq!(
            credit_units_from_usd_micros(i128::MAX),
            Err(ReserveEstimateError::Overflow)
        );
    }

    #[test]
    fn preserves_model_limits_credit_rounding_and_provider_reserves() {
        assert_eq!(
            chat_output_token_limit("deepseek/deepseek-v4.1-flash-1214:free"),
            8_192
        );
        assert_eq!(
            chat_output_token_limit("deepseek-v4-1-flash-1214-unrestricted"),
            8_192
        );
        assert_eq!(chat_output_token_limit("other"), 1_024);
        for (micros, expected) in [(-1, 0), (0, 0), (1, 1), (50, 1), (51, 2), (5_000, 100)] {
            assert_eq!(credit_units_from_usd_micros(micros), Ok(expected));
        }
        assert_eq!(estimate_firecrawl_reserve_credit_units(), Ok(34));
        assert_eq!(estimate_youtube_transcript_reserve_credit_units(), Ok(60));
        assert_eq!(
            estimate_transcription_reserve_credit_units(0.0, 100_000),
            Ok(1)
        );
        assert_eq!(
            estimate_transcription_reserve_credit_units(1.0, 100_000),
            Ok(1)
        );
        assert_eq!(
            estimate_transcription_reserve_credit_units(3_600.0, 100_000),
            Ok(2_000)
        );
        assert_eq!(
            estimate_vision_reserve_credit_units_with_pricing(
                "describe",
                100,
                0,
                512,
                &synthetic_pricing(),
            ),
            Ok(16)
        );
        assert_eq!(
            estimate_vision_reserve_credit_units_with_pricing("", 0, 0, 1, &synthetic_pricing()),
            Ok(1)
        );
    }

    #[test]
    fn images_system_messages_and_extreme_durations_are_estimated_safely() {
        assert_eq!(
            estimate_nested_tokens(&TokenEstimateValue::Image(9)),
            estimate_text_tokens(Some("input_image")) + 9
        );
        assert_eq!(
            estimate_nested_tokens(&TokenEstimateValue::Image(usize::MAX)),
            i64::MAX
        );
        let message = EstimatedMessage {
            role: text("user"),
            content: text("abcdefgh"),
            name: TokenEstimateValue::Empty,
        };
        let system = EstimatedMessage {
            role: text("system"),
            content: text(&"x".repeat(4_000)),
            name: TokenEstimateValue::Empty,
        };
        let pricing = synthetic_pricing();
        let without = estimate_chat_reserve_credit_units_with_pricing(
            None,
            std::slice::from_ref(&message),
            Some(0),
            0,
            "synthetic/model",
            &pricing,
        );
        let with = estimate_chat_reserve_credit_units_with_pricing(
            Some(&system),
            std::slice::from_ref(&message),
            Some(0),
            0,
            "synthetic/model",
            &pricing,
        );
        // The 1,002 system-prompt tokens are reserved on top of the message.
        assert_eq!((without, with), (Ok(0), Ok(6)));
        assert_eq!(
            estimate_transcription_reserve_credit_units(1e308, 111_000),
            Err(ReserveEstimateError::Overflow)
        );
    }

    #[test]
    fn vision_reserve_counts_each_structural_field() -> Result<(), ReserveEstimateError> {
        // One credit unit per input token isolates the token count.
        let pricing = TokenPricing {
            input_per_million: super::CREDIT_UNIT_USD_MICROS * 1_000_000,
            cached_input_per_million: None,
            cache_write_per_million: None,
            audio_input_per_million: None,
            output_per_million: 0,
        };
        // "user" (1) + "input_text" (3) + "input_image" (3) tokens.
        assert_eq!(
            estimate_vision_reserve_credit_units_with_pricing("", 0, 0, 0, &pricing)?,
            7
        );
        assert_eq!(
            estimate_vision_reserve_credit_units_with_pricing("abcde", 0, 2, 0, &pricing)?,
            11
        );
        Ok(())
    }
}
