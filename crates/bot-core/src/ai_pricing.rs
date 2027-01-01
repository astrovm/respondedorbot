//! Exact AI usage pricing over adapter-normalized JSON segments.

use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::provider_pricing::{
    CREDIT_UNIT_USD_MICROS, FIRECRAWL_STANDARD_USD_MICROS_PER_CREDIT, PRICING_VERSION,
    TokenPricing, VENICE_PROVIDER, VENICE_UNCENSORED_PRICING,
    YOUTUBE_TRANSCRIPT_USD_MICROS_PER_SUCCESS,
};

// Keep immutable historical Groq segments billable after the active provider is removed.
const LEGACY_GROQ_TRANSCRIPTION_MIN_SECONDS: f64 = 10.0;
const LEGACY_GROQ_TRANSCRIPTION_USD_MICROS_PER_HOUR: f64 = 111_000.0;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AiPricingError {
    #[error("AI pricing input must be an array of objects or null values")]
    InvalidSegments,
    #[error("AI pricing input contains a value with incompatible type")]
    InvalidValue,
    #[error("AI pricing calculation exceeds the supported numeric range")]
    Overflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactDecimal {
    coefficient: i128,
    scale: u32,
}

impl ExactDecimal {
    const ZERO: Self = Self {
        coefficient: 0,
        scale: 0,
    };

    fn parse(value: &Value) -> Option<Self> {
        match value {
            Value::String(value) => Self::parse_str(value),
            Value::Number(value) => Self::parse_str(&value.to_string()),
            _ => None,
        }
    }

    fn parse_str(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.is_empty() {
            return None;
        }
        let (negative, unsigned) = raw
            .strip_prefix('-')
            .map_or((false, raw), |value| (true, value));
        let unsigned = unsigned.strip_prefix('+').unwrap_or(unsigned);
        let (mantissa, exponent) =
            if let Some((mantissa, exponent)) = unsigned.split_once(['e', 'E']) {
                (mantissa, exponent.parse::<i32>().ok()?)
            } else {
                (unsigned, 0_i32)
            };
        let (whole, fractional) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if whole.is_empty() && fractional.is_empty() {
            return None;
        }
        if !whole.bytes().all(|value| value.is_ascii_digit())
            || !fractional.bytes().all(|value| value.is_ascii_digit())
        {
            return None;
        }
        // At least one side is non-empty, so `digits` always has a digit.
        let mut coefficient = format!("{whole}{fractional}").parse::<i128>().ok()?;
        if negative {
            coefficient = coefficient.checked_neg()?;
        }
        let fractional_digits = i32::try_from(fractional.len()).ok()?;
        let resulting_scale = fractional_digits.checked_sub(exponent)?;
        if resulting_scale >= 0 {
            Some(Self {
                coefficient,
                scale: u32::try_from(resulting_scale).ok()?,
            })
        } else {
            Some(Self {
                coefficient: coefficient
                    .checked_mul(pow10(u32::try_from(resulting_scale.checked_neg()?).ok()?)?)?,
                scale: 0,
            })
        }
    }

    const fn from_integer(value: i64) -> Self {
        Self {
            coefficient: value as i128,
            scale: 0,
        }
    }

    fn multiply_integer(self, multiplier: i128) -> Result<Self, AiPricingError> {
        Ok(Self {
            coefficient: self
                .coefficient
                .checked_mul(multiplier)
                .ok_or(AiPricingError::Overflow)?,
            scale: self.scale,
        })
    }

    fn add(self, other: Self) -> Result<Self, AiPricingError> {
        let scale = self.scale.max(other.scale);
        let left = self
            .coefficient
            .checked_mul(pow10(scale - self.scale).ok_or(AiPricingError::Overflow)?)
            .ok_or(AiPricingError::Overflow)?;
        let right = other
            .coefficient
            .checked_mul(pow10(scale - other.scale).ok_or(AiPricingError::Overflow)?)
            .ok_or(AiPricingError::Overflow)?;
        Ok(Self {
            coefficient: left.checked_add(right).ok_or(AiPricingError::Overflow)?,
            scale,
        })
    }

    fn is_positive(self) -> bool {
        self.coefficient > 0
    }

    fn is_nonnegative(self) -> bool {
        self.coefficient >= 0
    }

    fn floor_i64(self) -> Result<i64, AiPricingError> {
        let divisor = pow10(self.scale).ok_or(AiPricingError::Overflow)?;
        let quotient = self.coefficient.div_euclid(divisor);
        i64::try_from(quotient).map_err(|_| AiPricingError::Overflow)
    }

    fn ceil_credit_units(self) -> Result<i64, AiPricingError> {
        if !self.is_positive() {
            return Ok(0);
        }
        let divisor = pow10(self.scale)
            .and_then(|value| value.checked_mul(CREDIT_UNIT_USD_MICROS))
            .ok_or(AiPricingError::Overflow)?;
        let units = self
            .coefficient
            .checked_add(divisor - 1)
            .ok_or(AiPricingError::Overflow)?
            / divisor;
        i64::try_from(units).map_err(|_| AiPricingError::Overflow)
    }

    fn fixed_string(self) -> Result<String, AiPricingError> {
        if self.scale == 0 {
            return Ok(self.coefficient.to_string());
        }
        let divisor = pow10(self.scale).ok_or(AiPricingError::Overflow)?;
        let negative = self.coefficient < 0;
        let magnitude = self.coefficient.unsigned_abs();
        let divisor = u128::try_from(divisor).map_err(|_| AiPricingError::Overflow)?;
        let whole = magnitude / divisor;
        let fraction = magnitude % divisor;
        let width = usize::try_from(self.scale).map_err(|_| AiPricingError::Overflow)?;
        Ok(format!(
            "{}{whole}.{fraction:0width$}",
            if negative { "-" } else { "" }
        ))
    }
}

/// Adds two costs in dollars and keeps 12 decimals. A credit unit is
/// US$0.00005, so the rest is noise that could charge one more unit or have
/// too many decimals to price. It is cut off, as rounding up in each round of a
/// reply could also reach the next unit.
///
/// A Venice call costs from US$0.000000004, one cached token, to US$0.12, a
/// full context. All 12 decimals are right up to a few dollars. From there to
/// US$1,000 a part, the last one can be one lower but never higher.
#[must_use]
pub fn add_costs(left: f64, right: f64) -> String {
    // Three more decimals first absorb the floating-point error.
    let mut total = format!("{:.15}", left + right);
    total.truncate(total.len() - 3);
    total
}

fn pow10(exponent: u32) -> Option<i128> {
    10_i128.checked_pow(exponent)
}

#[derive(Debug, Clone, Copy)]
struct TokenUsage {
    input_tokens: i64,
    input_cached_tokens: i64,
    input_non_cached_tokens: i64,
    output_tokens: i64,
}

impl TokenUsage {
    fn json_fields(self) -> Map<String, Value> {
        Map::from_iter([
            ("input_tokens".to_owned(), json!(self.input_tokens)),
            (
                "input_cached_tokens".to_owned(),
                json!(self.input_cached_tokens),
            ),
            (
                "input_non_cached_tokens".to_owned(),
                json!(self.input_non_cached_tokens),
            ),
            ("output_tokens".to_owned(), json!(self.output_tokens)),
        ])
    }
}

struct ModelCost {
    usd_micros: i64,
    exact: ExactDecimal,
    pricing_basis: &'static str,
    tokens: TokenUsage,
}

fn python_string(value: Option<&Value>) -> Result<String, AiPricingError> {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(String::new()),
        Some(Value::String(value)) => Ok(value.clone()),
        Some(Value::Bool(true)) => Ok("True".to_owned()),
        Some(Value::Number(value)) => Ok(value.to_string()),
        _ => Err(AiPricingError::InvalidValue),
    }
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::String(value)) => !value.is_empty(),
        Some(Value::Array(value)) => !value.is_empty(),
        Some(Value::Object(value)) => !value.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

fn python_int(value: Option<&Value>) -> Result<i64, AiPricingError> {
    if !truthy(value) {
        return Ok(0);
    }
    match value {
        Some(Value::Bool(true)) => Ok(1),
        Some(Value::Number(value)) => value
            .as_i64()
            .or_else(|| value.as_u64().and_then(|value| i64::try_from(value).ok()))
            .or_else(|| value.as_f64().map(|value| value.trunc() as i64))
            .ok_or(AiPricingError::InvalidValue),
        Some(Value::String(value)) => value
            .trim()
            .parse::<i64>()
            .map_err(|_| AiPricingError::InvalidValue),
        _ => Err(AiPricingError::InvalidValue),
    }
}

fn python_float(value: Option<&Value>) -> Result<f64, AiPricingError> {
    if !truthy(value) {
        return Ok(0.0);
    }
    let result = match value {
        Some(Value::Bool(true)) => 1.0,
        Some(Value::Number(value)) => value.as_f64().ok_or(AiPricingError::InvalidValue)?,
        Some(Value::String(value)) => value
            .trim()
            .parse::<f64>()
            .map_err(|_| AiPricingError::InvalidValue)?,
        _ => return Err(AiPricingError::InvalidValue),
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err(AiPricingError::InvalidValue)
    }
}

fn object(value: Option<&Value>) -> Option<&Map<String, Value>> {
    value.and_then(Value::as_object)
}

fn token_usage(usage: &Map<String, Value>) -> Result<TokenUsage, AiPricingError> {
    let details = object(usage.get("prompt_tokens_details"));
    let input_tokens = python_int(
        usage
            .get("input_tokens")
            .filter(|value| truthy(Some(value)))
            .or_else(|| usage.get("prompt_tokens")),
    )?;
    let cached = python_int(
        usage
            .get("input_cached_tokens")
            .filter(|value| truthy(Some(value)))
            .or_else(|| details.and_then(|value| value.get("cached_tokens"))),
    )?;
    let output_tokens = python_int(
        usage
            .get("output_tokens")
            .filter(|value| truthy(Some(value)))
            .or_else(|| usage.get("completion_tokens")),
    )?;
    let cached = cached.clamp(0, input_tokens.max(0));
    Ok(TokenUsage {
        input_tokens: input_tokens.max(0),
        input_cached_tokens: cached,
        input_non_cached_tokens: input_tokens.saturating_sub(cached).max(0),
        output_tokens: output_tokens.max(0),
    })
}

fn reported_cost(
    usage: &Map<String, Value>,
    accept_zero: bool,
) -> Result<Option<ExactDecimal>, AiPricingError> {
    let gateway_cost = usage
        .get("cost")
        .and_then(ExactDecimal::parse)
        .map(|cost| cost.multiply_integer(1_000_000))
        .transpose()?
        .filter(|cost| cost.is_positive() || accept_zero && cost.is_nonnegative());
    if gateway_cost.is_some() {
        return Ok(gateway_cost);
    }
    let upstream_cost = if let Some(cost_details) = object(usage.get("cost_details"))
        && let Some(raw_cost) = cost_details.get("upstream_inference_cost")
        && let Some(cost) = ExactDecimal::parse(raw_cost)
    {
        let cost = cost.multiply_integer(1_000_000)?;
        (cost.is_positive() || accept_zero && cost.is_nonnegative()).then_some(cost)
    } else {
        None
    };
    Ok(upstream_cost)
}

/// What a call's tokens cost at `pricing`, in millionths of a dollar.
fn token_cost(tokens: &TokenUsage, pricing: &TokenPricing) -> ExactDecimal {
    let input = i128::from(tokens.input_non_cached_tokens) * pricing.input_per_million;
    let cached = i128::from(tokens.input_cached_tokens)
        * pricing
            .cached_input_per_million
            .unwrap_or(pricing.input_per_million);
    let output = i128::from(tokens.output_tokens) * pricing.output_per_million;
    ExactDecimal {
        coefficient: input + cached + output,
        // The rates are per million tokens.
        scale: 6,
    }
}

/// The cost the provider reported, or the tokens at `published` rates for a
/// provider whose missing costs can't be looked up later.
fn model_cost(
    usage: &Map<String, Value>,
    accept_reported_zero: bool,
    published: Option<&TokenPricing>,
) -> Result<ModelCost, AiPricingError> {
    let tokens = token_usage(usage)?;
    let (exact, pricing_basis) = if let Some(exact) = reported_cost(usage, accept_reported_zero)? {
        (exact, "provider_reported")
    } else if let Some(pricing) = published {
        (token_cost(&tokens, pricing), "published_rate")
    } else {
        (ExactDecimal::ZERO, "missing")
    };
    Ok(ModelCost {
        usd_micros: exact.floor_i64()?,
        exact,
        pricing_basis,
        tokens,
    })
}

fn firecrawl_cost(
    metadata: &Map<String, Value>,
    kind: &str,
) -> Result<(i64, Option<Value>), AiPricingError> {
    // `youtube_audio` is no longer produced, but old immutable ledger segments
    // still need exact pricing during reconciliation and history reads.
    let (request_key, tool) = if kind == "youtube_audio" {
        ("firecrawl_audio_requests", "youtube_audio")
    } else {
        ("web_search_requests", "web_search")
    };
    let requests = python_int(metadata.get(request_key)).unwrap_or(0);
    let credits = python_int(metadata.get("firecrawl_credits_used"))
        .unwrap_or(0)
        .max(0);
    if credits <= 0 {
        return Ok((0, None));
    }
    let usd_micros = i128::from(credits)
        .checked_mul(FIRECRAWL_STANDARD_USD_MICROS_PER_CREDIT)
        .and_then(|value| i64::try_from(value).ok())
        .ok_or(AiPricingError::Overflow)?;
    Ok((
        usd_micros,
        Some(json!({
            "tool": tool,
            "count": requests,
            "usd_micros": usd_micros,
        })),
    ))
}

fn transcription_cost(
    audio_seconds: f64,
    minimum_seconds: f64,
    usd_micros_per_hour: f64,
) -> Result<i64, AiPricingError> {
    let seconds = audio_seconds.max(0.0);
    if seconds <= 0.0 {
        return Ok(0);
    }
    let value = (seconds.max(minimum_seconds) * usd_micros_per_hour / 3_600.0).ceil();
    // `i64::MAX as f64` rounds up to 2^63, which no longer fits.
    if value >= i64::MAX as f64 {
        return Err(AiPricingError::Overflow);
    }
    Ok(value as i64)
}

fn format_credit_units(units: i64) -> String {
    format!("{}.{:02}", units / 100, units % 100)
}

pub fn calculate_billing_for_segments(segments: &Value) -> Result<Value, AiPricingError> {
    let segments = segments.as_array().ok_or(AiPricingError::InvalidSegments)?;
    let mut total = ExactDecimal::ZERO;
    let mut model_breakdown = Vec::new();
    let mut tool_breakdown = Vec::new();
    let mut segment_breakdown = Vec::new();
    let mut unsupported_notes = Vec::new();

    for (segment_index, raw_segment) in segments
        .iter()
        .filter(|segment| !segment.is_null())
        .enumerate()
    {
        let segment = raw_segment
            .as_object()
            .ok_or(AiPricingError::InvalidSegments)?;
        let source = python_string(segment.get("source"))?;
        let normalized_source = source.trim().to_lowercase();
        let kind = python_string(segment.get("kind"))?;
        let model = python_string(segment.get("model"))?;
        if normalized_source == "cache" {
            segment_breakdown.push(json!({
                "segment_index": segment_index,
                "kind": kind,
                "model": model,
                "provider": "internal",
                "pricing_basis": "internal_cache",
                "cost_complete": true,
                "usd_micros_exact": "0",
            }));
            continue;
        }
        let empty_usage = Map::new();
        let usage = object(segment.get("usage")).unwrap_or(&empty_usage);
        let audio_seconds = python_float(segment.get("audio_seconds"))?;
        let empty_metadata = Map::new();
        let metadata = object(segment.get("metadata")).unwrap_or(&empty_metadata);
        let provider_source = metadata.get("provider").filter(|value| truthy(Some(value)));
        let provider = python_string(provider_source.or(segment.get("source")))?
            .trim()
            .to_lowercase();
        let upstream_provider = python_string(metadata.get("upstream_provider"))?
            .trim()
            .to_lowercase();
        let usage_reconciled =
            metadata.get("usage_reconciled").and_then(Value::as_bool) == Some(true);
        let reported = reported_cost(usage, usage_reconciled)?;
        let (search_cost, tool_cost) = firecrawl_cost(metadata, &kind)?;

        if kind == "youtube_transcript" {
            let usd_micros = const {
                let amount = YOUTUBE_TRANSCRIPT_USD_MICROS_PER_SUCCESS;
                assert!(amount >= i64::MIN as i128 && amount <= i64::MAX as i128);
                amount as i64
            };
            total = total.add(ExactDecimal::from_integer(usd_micros))?;
            tool_breakdown.push(json!({
                "tool": "youtube_transcript",
                "provider": provider,
                "count": 1,
                "usd_micros": usd_micros,
            }));
            segment_breakdown.push(json!({
                "segment_index": segment_index,
                "kind": kind,
                "model": model,
                "provider": if provider.is_empty() { "unknown" } else { &provider },
                "pricing_basis": "youtube_transcript_standard",
                "cost_complete": true,
                "usd_micros_exact": usd_micros.to_string(),
            }));
            continue;
        }

        if matches!(kind.as_str(), "web_search" | "youtube_audio")
            && let Some(tool_cost) = tool_cost
        {
            tool_breakdown.push(tool_cost);
            total = total.add(ExactDecimal::from_integer(search_cost))?;
            segment_breakdown.push(json!({
                "segment_index": segment_index,
                "kind": kind,
                "model": model,
                "provider": if provider.is_empty() { "firecrawl" } else { &provider },
                "pricing_basis": "firecrawl_standard",
                "cost_complete": true,
                "usd_micros_exact": search_cost.to_string(),
            }));
            continue;
        }

        let legacy_transcription_pricing = match model.as_str() {
            "whisper-large-v3" | "groq/whisper-large-v3" => Some((
                LEGACY_GROQ_TRANSCRIPTION_MIN_SECONDS,
                LEGACY_GROQ_TRANSCRIPTION_USD_MICROS_PER_HOUR,
                "groq",
            )),
            _ => None,
        };
        if kind == "transcribe"
            && let Some((minimum_seconds, usd_micros_per_hour, default_provider)) =
                legacy_transcription_pricing
            && !(provider == "openrouter" && reported.is_some())
        {
            let usd_micros =
                transcription_cost(audio_seconds, minimum_seconds, usd_micros_per_hour)?;
            total = total.add(ExactDecimal::from_integer(usd_micros))?;
            model_breakdown.push(json!({
                "kind": kind,
                "model": model,
                "usd_micros": usd_micros,
                "audio_seconds": audio_seconds,
            }));
            segment_breakdown.push(json!({
                "segment_index": segment_index,
                "kind": kind,
                "model": model,
                "provider": if provider.is_empty() { default_provider } else { &provider },
                "pricing_basis": "published_rate",
                "cost_complete": audio_seconds > 0.0,
                "usd_micros_exact": usd_micros.to_string(),
            }));
            if audio_seconds <= 0.0 {
                unsupported_notes.push(format!(
                    "missing_usage_or_cost:segment={segment_index}:provider={}:model={model}",
                    if provider.is_empty() {
                        default_provider
                    } else {
                        &provider
                    }
                ));
            }
            continue;
        }

        let published = (provider == VENICE_PROVIDER).then_some(&VENICE_UNCENSORED_PRICING);
        let model_cost = model_cost(usage, usage_reconciled, published)?;
        total = total.add(model_cost.exact)?;
        let mut model_item = model_cost.tokens.json_fields();
        model_item.insert("model".to_owned(), json!(model));
        model_item.insert("usd_micros".to_owned(), json!(model_cost.usd_micros));
        model_item.insert("kind".to_owned(), json!(kind));
        model_breakdown.push(Value::Object(model_item));

        total = total.add(ExactDecimal::from_integer(search_cost))?;
        if let Some(tool_cost) = tool_cost {
            tool_breakdown.push(tool_cost);
        }
        let complete = reported.is_some() || published.is_some();
        if !complete {
            unsupported_notes.push(format!(
                "missing_usage_or_cost:segment={segment_index}:provider={}:model={}",
                if provider.is_empty() {
                    "unknown"
                } else {
                    &provider
                },
                if model.is_empty() { "unknown" } else { &model }
            ));
        }
        segment_breakdown.push(json!({
            "segment_index": segment_index,
            "kind": kind,
            "model": model,
            "provider": if provider.is_empty() { "unknown" } else { &provider },
            "upstream_provider": if upstream_provider.is_empty() { Value::Null } else { json!(upstream_provider) },
            "provider_request_id": metadata.get("provider_request_id").cloned().unwrap_or(Value::Null),
            "provider_generation_id": metadata.get("provider_generation_id").cloned().unwrap_or(Value::Null),
            "pricing_basis": model_cost.pricing_basis,
            "tool_pricing_basis": if search_cost > 0 { json!("firecrawl_standard") } else { Value::Null },
            "cost_complete": complete,
            "usd_micros_exact": model_cost.exact.fixed_string()?,
        }));
    }

    let charged_credit_units = total.ceil_credit_units()?;
    Ok(json!({
        "pricing_version": PRICING_VERSION,
        "raw_usd_micros": total.floor_i64()?,
        "raw_usd_micros_exact": total.fixed_string()?,
        "charged_credit_units": charged_credit_units,
        "charged_credits_display": format_credit_units(charged_credit_units),
        "model_breakdown": model_breakdown,
        "tool_breakdown": tool_breakdown,
        "segment_breakdown": segment_breakdown,
        "pricing_complete": !segment_breakdown.is_empty() && unsupported_notes.is_empty(),
        "unsupported_notes": unsupported_notes,
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        AiPricingError, ExactDecimal, add_costs, calculate_billing_for_segments,
        format_credit_units, transcription_cost,
    };

    #[test]
    fn prices_external_provider_payload_fixtures() -> Result<(), Box<dyn std::error::Error>> {
        let contract: Value =
            serde_json::from_str(include_str!("../tests/fixtures/ai_pricing.json"))?;
        let cases = contract["cases"].as_array().ok_or("pricing cases array")?;
        for case in cases {
            let name = &case["name"];
            let output = calculate_billing_for_segments(&case["segments"])?;
            let expected = &case["expected"];
            for key in [
                "raw_usd_micros",
                "raw_usd_micros_exact",
                "charged_credit_units",
                "pricing_complete",
            ] {
                assert_eq!(output[key], expected[key], "{name}: {key}");
            }
            if let Some(expected_basis) = expected.get("pricing_basis") {
                assert_eq!(
                    output["segment_breakdown"][0]["pricing_basis"], *expected_basis,
                    "{name}: pricing_basis"
                );
            }
            if let Some(expected_model_cost) = expected.get("model_usd_micros") {
                assert_eq!(
                    output["model_breakdown"][0]["usd_micros"], *expected_model_cost,
                    "{name}: model_usd_micros"
                );
            }
            if let Some(expected_tool_cost) = expected.get("tool_usd_micros") {
                assert_eq!(
                    output["tool_breakdown"][0]["usd_micros"], *expected_tool_cost,
                    "{name}: tool_usd_micros"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn decimal_arithmetic_preserves_provider_scale_and_rounds_only_at_the_end()
    -> Result<(), AiPricingError> {
        let first = ExactDecimal::parse(&json!("0.00000003"))
            .ok_or(AiPricingError::InvalidValue)?
            .multiply_integer(1_000_000)?;
        let total = first.add(first)?;
        assert_eq!(first.fixed_string()?, "0.03000000");
        assert_eq!(total.fixed_string()?, "0.06000000");
        assert_eq!(total.floor_i64()?, 0);
        assert_eq!(total.ceil_credit_units()?, 1);
        assert_eq!(
            ExactDecimal::parse(&json!("1e-7"))
                .ok_or(AiPricingError::InvalidValue)?
                .multiply_integer(1_000_000)?
                .fixed_string(),
            Ok("0.1000000".to_owned())
        );
        assert_eq!(
            ExactDecimal::parse(&json!("1e2"))
                .ok_or(AiPricingError::InvalidValue)?
                .fixed_string(),
            Ok("100".to_owned())
        );
        assert_eq!(
            ExactDecimal::parse(&json!("-1.2"))
                .ok_or(AiPricingError::InvalidValue)?
                .floor_i64(),
            Ok(-2)
        );
        assert_eq!(ExactDecimal::parse(&json!("invalid")), None);
        Ok(())
    }

    #[test]
    fn rejects_provider_costs_that_overflow_when_converted_to_micros() {
        let segments = json!([{
            "kind": "chat",
            "model": "unknown/model",
            "usage": {"cost": i128::MAX.to_string()},
            "metadata": {"provider": "openrouter"}
        }]);
        assert_eq!(
            calculate_billing_for_segments(&segments),
            Err(AiPricingError::Overflow)
        );
    }

    #[test]
    fn rejects_structurally_invalid_pricing_inputs() {
        assert_eq!(
            calculate_billing_for_segments(&json!({})),
            Err(AiPricingError::InvalidSegments)
        );
        assert_eq!(
            calculate_billing_for_segments(&json!(["not an object"])),
            Err(AiPricingError::InvalidSegments)
        );
        assert_eq!(
            calculate_billing_for_segments(&json!([{"kind": []}])),
            Err(AiPricingError::InvalidValue)
        );
    }

    #[test]
    fn prices_provider_reported_cache_tool_and_transcription_segments() -> Result<(), AiPricingError>
    {
        let output = calculate_billing_for_segments(&json!([
            {
                "kind": "chat",
                "model": "unknown/model",
                "usage": {"cost": "0.00000003"},
                "metadata": {"provider": "openrouter"}
            },
            {
                "kind": "vision",
                "model": "google/gemini-3.1-flash-lite",
                "usage": {
                    "cost": "0.0004133333",
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {
                        "cached_tokens": 200,
                        "audio_tokens": 300,
                        "cache_write_tokens": 100
                    }
                },
                "metadata": {"provider": "openrouter"}
            },
            {
                "kind": "web_search",
                "source": "firecrawl",
                "metadata": {"web_search_requests": 1, "firecrawl_credits_used": 2}
            },
            {
                "kind": "transcribe",
                "model": "microsoft/mai-transcribe-2",
                "audio_seconds": 1,
                "usage": {"seconds": 1, "cost": "0.000028"},
                "source": "openrouter",
                "metadata": {"provider": "openrouter"}
            },
            {"kind": "summary", "source": "cache"}
        ]))?;
        assert_eq!(output["raw_usd_micros_exact"], "2101.3633000000");
        assert_eq!(output["charged_credit_units"], 43);
        assert_eq!(output["pricing_complete"], true);
        assert_eq!(output["model_breakdown"][0]["usd_micros"], 0);
        assert_eq!(output["model_breakdown"][1]["usd_micros"], 413);
        assert_eq!(output["tool_breakdown"][0]["usd_micros"], 1660);
        Ok(())
    }

    #[test]
    fn prices_firecrawl_youtube_audio_extraction() -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([{
            "kind": "youtube_audio",
            "source": "firecrawl",
            "metadata": {
                "firecrawl_audio_requests": 1,
                "firecrawl_credits_used": 5
            }
        }]))?;
        assert_eq!(output["raw_usd_micros_exact"], "4150");
        assert_eq!(output["charged_credit_units"], 83);
        assert_eq!(output["tool_breakdown"][0]["tool"], "youtube_audio");
        Ok(())
    }

    #[test]
    fn prices_supadata_and_apify_transcripts_at_the_same_rate() -> Result<(), AiPricingError> {
        for provider in ["supadata", "apify"] {
            let output = calculate_billing_for_segments(&json!([{
                "kind": "youtube_transcript",
                "source": provider,
                "metadata": {"provider": provider}
            }]))?;
            assert_eq!(output["raw_usd_micros_exact"], "3000");
            assert_eq!(output["charged_credit_units"], 60);
            assert_eq!(output["tool_breakdown"][0]["tool"], "youtube_transcript");
            assert_eq!(output["tool_breakdown"][0]["provider"], provider);
            assert_eq!(
                output["segment_breakdown"][0]["pricing_basis"],
                "youtube_transcript_standard"
            );
        }
        Ok(())
    }

    #[test]
    fn openrouter_model_costs_require_provider_reported_settlement() -> Result<(), AiPricingError> {
        let missing = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {
                "input_tokens": 1_000,
                "input_cached_tokens": 100,
                "output_tokens": 50
            },
            "metadata": {"provider": "openrouter"}
        }]))?;
        assert_eq!(missing["raw_usd_micros"], 0);
        assert_eq!(missing["charged_credit_units"], 0);
        assert_eq!(missing["pricing_complete"], false);
        assert_eq!(missing["segment_breakdown"][0]["pricing_basis"], "missing");
        assert_eq!(missing["model_breakdown"][0]["input_tokens"], 1_000);
        assert_eq!(missing["model_breakdown"][0]["input_cached_tokens"], 100);
        assert_eq!(missing["model_breakdown"][0]["output_tokens"], 50);
        let settled = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "usage": {
                "input_tokens": 1_000,
                "input_cached_tokens": 100,
                "output_tokens": 50,
                "cost": "0.000123"
            },
            "metadata": {"provider": "openrouter"}
        }]))?;
        assert_eq!(settled["raw_usd_micros"], 123);
        assert_eq!(settled["charged_credit_units"], 3);
        assert_eq!(settled["pricing_complete"], true);
        assert_eq!(
            settled["segment_breakdown"][0]["pricing_basis"],
            "provider_reported"
        );
        assert_eq!(settled["model_breakdown"][0]["usd_micros"], 123);
        Ok(())
    }

    #[test]
    fn venice_calls_settle_at_the_reported_cost_or_the_published_rate() -> Result<(), AiPricingError>
    {
        for (usage, exact, units, basis) in [
            // The reported cost wins over the tokens.
            (
                json!({"prompt_tokens": 1_000, "completion_tokens": 50, "cost": 0.00042}),
                "420.00000",
                9,
                "provider_reported",
            ),
            // 900 x 0.075 + 100 x 0.00375 + 50 x 0.3 micro-dollars.
            (
                json!({
                    "prompt_tokens": 1_000,
                    "prompt_tokens_details": {"cached_tokens": 100},
                    "completion_tokens": 50
                }),
                "82.875000",
                2,
                "published_rate",
            ),
            // A cost of zero for a call with tokens is not trusted.
            (
                json!({"prompt_tokens": 1_000, "completion_tokens": 0, "cost": 0}),
                "75.000000",
                2,
                "published_rate",
            ),
            // Venice has no later lookup, so a call it never priced is free
            // instead of waiting for a cost or keeping the whole hold.
            (json!({}), "0.000000", 0, "published_rate"),
        ] {
            let output = calculate_billing_for_segments(&json!([{
                "kind": "chat",
                "model": "deepseek-v4-1-flash-1214-unrestricted",
                "usage": usage,
                "source": "venice",
                "metadata": {"provider": "venice"}
            }]))?;
            assert_eq!(output["raw_usd_micros_exact"], exact);
            assert_eq!(output["charged_credit_units"], units);
            assert_eq!(output["pricing_complete"], true);
            assert_eq!(output["segment_breakdown"][0]["pricing_basis"], basis);
            assert_eq!(output["segment_breakdown"][0]["provider"], "venice");
        }
        Ok(())
    }

    #[test]
    fn a_venice_picture_costs_its_published_price_and_a_missing_one_nothing()
    -> Result<(), AiPricingError> {
        for (usage, exact, units) in [
            (json!({"cost": "0.030000"}), "30000.000000", 600),
            (json!({}), "0.000000", 0),
        ] {
            let output = calculate_billing_for_segments(&json!([{
                "kind": "image_generation",
                "model": "seedream-v5-5",
                "usage": usage,
                "source": "venice",
                "metadata": {"provider": "venice"}
            }]))?;
            assert_eq!(output["raw_usd_micros_exact"], exact);
            assert_eq!(output["charged_credit_units"], units);
            assert_eq!(output["pricing_complete"], true);
        }
        Ok(())
    }

    #[test]
    fn preserves_legacy_groq_transcription_pricing_for_historical_segments()
    -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([
            {
                "kind": "transcribe",
                "model": "groq/whisper-large-v3",
                "source": "groq",
                "audio_seconds": 3
            },
            {
                "kind": "transcribe",
                "model": "whisper-large-v3",
                "audio_seconds": 0
            },
            {"kind": "chat", "model": "unknown/model"}
        ]))?;
        assert_eq!(output["raw_usd_micros_exact"], "309");
        assert_eq!(output["charged_credit_units"], 7);
        assert_eq!(output["pricing_complete"], false);
        assert_eq!(output["model_breakdown"][0]["usd_micros"], 309);
        assert_eq!(output["model_breakdown"][1]["usd_micros"], 0);
        assert_eq!(
            output["segment_breakdown"][0]["pricing_basis"],
            "published_rate"
        );
        assert_eq!(output["segment_breakdown"][0]["provider"], "groq");
        assert_eq!(output["segment_breakdown"][1]["cost_complete"], false);
        assert_eq!(output["segment_breakdown"][2]["pricing_basis"], "missing");
        assert_eq!(
            output["unsupported_notes"].as_array().map(Vec::len),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn accepts_zero_provider_cost_only_after_authoritative_reconciliation()
    -> Result<(), AiPricingError> {
        let pending = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "model": "synthetic/model",
            "usage": {"cost": 0, "cost_details": {"upstream_inference_cost": 0}},
            "source": "openrouter",
            "metadata": {"provider": "openrouter", "provider_usage_pending": true}
        }]))?;
        assert_eq!(pending["pricing_complete"], false);

        let reconciled = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "model": "synthetic/model",
            "usage": {"cost": 0, "cost_details": {"upstream_inference_cost": 0}},
            "source": "openrouter",
            "metadata": {"provider": "openrouter", "usage_reconciled": true}
        }]))?;
        assert_eq!(reconciled["pricing_complete"], true);
        assert_eq!(reconciled["charged_credit_units"], 0);
        assert_eq!(
            reconciled["segment_breakdown"][0]["pricing_basis"],
            "provider_reported"
        );
        Ok(())
    }

    #[test]
    fn decimal_parser_rejects_empty_and_non_numeric_values() {
        for value in [
            json!(""),
            json!("  "),
            json!("."),
            json!("e5"),
            json!(true),
            json!([1]),
        ] {
            assert_eq!(ExactDecimal::parse(&value), None, "{value}");
        }
        assert_eq!(
            ExactDecimal::parse(&json!(".5")),
            Some(ExactDecimal {
                coefficient: 5,
                scale: 1
            })
        );
        assert_eq!(
            ExactDecimal::parse(&json!(12)),
            Some(ExactDecimal {
                coefficient: 12,
                scale: 0
            })
        );
    }

    #[test]
    fn python_style_coercion_accepts_strings_booleans_and_numbers() -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([{
            "kind": true,
            "model": 42,
            "audio_seconds": "2.5",
            "usage": {
                "input_tokens": " 12 ",
                "input_cached_tokens": true,
                "output_tokens": 3.9,
                "cost": "0.000001"
            },
            "metadata": {"provider": "openrouter", "firecrawl_credits_used": 1, "web_search_requests": "2"}
        }]))?;
        assert_eq!(output["model_breakdown"][0]["kind"], "True");
        assert_eq!(output["model_breakdown"][0]["model"], "42");
        assert_eq!(output["model_breakdown"][0]["input_tokens"], 12);
        assert_eq!(output["model_breakdown"][0]["input_cached_tokens"], 1);
        assert_eq!(output["model_breakdown"][0]["input_non_cached_tokens"], 11);
        assert_eq!(output["model_breakdown"][0]["output_tokens"], 3);
        // A non-search segment that still used Firecrawl keeps the tool cost.
        assert_eq!(
            output["tool_breakdown"],
            json!([{"tool": "web_search", "count": 2, "usd_micros": 830}])
        );
        assert_eq!(output["raw_usd_micros_exact"], "831.000000");
        assert_eq!(
            output["segment_breakdown"][0]["tool_pricing_basis"],
            "firecrawl_standard"
        );

        let boolean_audio = calculate_billing_for_segments(&json!([{
            "kind": "transcribe",
            "model": "whisper-large-v3",
            "audio_seconds": true,
            "metadata": {"provider": {"name": "x"}}
        }]));
        // Object or list providers cannot be coerced into a provider name.
        assert_eq!(boolean_audio, Err(AiPricingError::InvalidValue));
        assert_eq!(
            calculate_billing_for_segments(
                &json!([{"kind": "chat", "metadata": {"provider": ["listed"]}}])
            ),
            Err(AiPricingError::InvalidValue)
        );
        Ok(())
    }

    #[test]
    fn invalid_numeric_fields_reject_the_whole_calculation() {
        for segment in [
            json!({"kind": "chat", "usage": {"input_tokens": "many"}}),
            json!({"kind": "chat", "usage": {"input_tokens": 5, "input_cached_tokens": "x"}}),
            json!({"kind": "chat", "usage": {"output_tokens": [1]}}),
            json!({"kind": "chat", "audio_seconds": "loud"}),
            json!({"kind": "chat", "audio_seconds": {"seconds": 1}}),
            json!({"kind": "chat", "audio_seconds": "inf"}),
        ] {
            assert_eq!(
                calculate_billing_for_segments(&json!([segment])),
                Err(AiPricingError::InvalidValue),
                "{segment}"
            );
        }
        assert_eq!(
            calculate_billing_for_segments(&json!([{
                "kind": "transcribe",
                "model": "whisper-large-v3",
                "audio_seconds": 1e300
            }])),
            Err(AiPricingError::Overflow)
        );
    }

    #[test]
    fn legacy_transcriptions_name_the_explicit_provider_when_usage_is_missing()
    -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([{
            "kind": "transcribe",
            "model": "groq/whisper-large-v3",
            "source": "archive",
            "audio_seconds": true
        }, {
            "kind": "transcribe",
            "model": "groq/whisper-large-v3",
            "source": "archive"
        }]))?;
        // A boolean `true` duration counts as one second, billed at the minimum.
        assert_eq!(output["model_breakdown"][0]["usd_micros"], 309);
        assert_eq!(output["segment_breakdown"][0]["provider"], "archive");
        assert_eq!(
            output["unsupported_notes"],
            json!(["missing_usage_or_cost:segment=1:provider=archive:model=groq/whisper-large-v3"])
        );
        Ok(())
    }

    #[test]
    fn token_counts_beyond_i64_saturate() -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "usage": {"input_tokens": u64::MAX, "cost": "0.000001"}
        }]))?;
        assert_eq!(output["model_breakdown"][0]["input_tokens"], i64::MAX);
        Ok(())
    }

    #[test]
    fn signs_are_only_accepted_before_the_number() {
        for raw in [".+5", ".-5", "1.+5", "+-1", "--1", "1e"] {
            assert!(ExactDecimal::parse_str(raw).is_none(), "{raw}");
        }
        assert!(ExactDecimal::parse_str("+.5").is_some());
    }

    #[test]
    fn fixed_strings_sign_only_negative_values() -> Result<(), AiPricingError> {
        let parse = |raw: &str| ExactDecimal::parse_str(raw).ok_or(AiPricingError::InvalidValue);
        assert_eq!(parse("0.00")?.fixed_string()?, "0.00");
        assert_eq!(parse("-1.50")?.fixed_string()?, "-1.50");
        assert_eq!(parse("1.50")?.fixed_string()?, "1.50");
        Ok(())
    }

    #[test]
    fn a_cost_split_in_two_is_charged_to_the_exact_unit() -> Result<(), AiPricingError> {
        // US$0.0003 is 6 units. As floating-point numbers, the first parts add
        // up to a little more, and the sum of the last ones has too many
        // decimals to price.
        for (left, right) in [
            (0.0001, 0.0002),
            (0.000_100_000_000_000_000_03, 0.000_199_999_999_999_999_97),
            (1.355_252_715_606_880_5e-20, 0.0003),
        ] {
            let cost = add_costs(left, right);
            assert_eq!(cost, "0.000300000000");
            let output = calculate_billing_for_segments(&json!([
                {
                    "kind": "chat",
                    "model": "deepseek-v4-1-flash-1214-unrestricted",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost},
                    "metadata": {"provider": "venice"}
                },
                {
                    "kind": "chat",
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "usage": {"cost": 0.0017},
                    "metadata": {"provider": "openrouter"}
                }
            ]))?;
            assert_eq!(output["charged_credit_units"], 6 + 34);
        }
        Ok(())
    }

    #[test]
    fn reconciled_usage_accepts_zero_but_never_a_negative_cost() -> Result<(), AiPricingError> {
        let reconciled = |usage: Value| {
            calculate_billing_for_segments(&json!([{
                "kind": "chat",
                "model": "unknown/model",
                "usage": usage,
                "metadata": {"provider": "openrouter", "usage_reconciled": true}
            }]))
        };
        let zero = reconciled(json!({"cost": "0"}))?;
        assert_eq!(
            zero["segment_breakdown"][0]["pricing_basis"],
            "provider_reported"
        );
        assert_eq!(zero["pricing_complete"], true);
        for usage in [
            json!({"cost": "-0.5"}),
            json!({"cost_details": {"upstream_inference_cost": "-0.5"}}),
        ] {
            let negative = reconciled(usage)?;
            assert_eq!(negative["segment_breakdown"][0]["pricing_basis"], "missing");
            assert_eq!(negative["raw_usd_micros"], 0);
            assert_eq!(negative["pricing_complete"], false);
        }
        Ok(())
    }

    #[test]
    fn legacy_transcription_pricing_applies_unless_openrouter_reported_a_cost()
    -> Result<(), AiPricingError> {
        let price = |provider: &str, usage: Option<Value>| {
            let mut segment = json!({
                "kind": "transcribe",
                "model": "whisper-large-v3",
                "audio_seconds": 60,
                "metadata": {"provider": provider}
            });
            if let Some(usage) = usage {
                segment["usage"] = usage;
            }
            calculate_billing_for_segments(&json!([segment]))
        };
        let reported = Some(json!({"cost": "0.001"}));
        let openrouter = price("openrouter", reported.clone())?;
        assert_eq!(openrouter["model_breakdown"][0]["usd_micros"], 1_000);
        assert!(
            openrouter["model_breakdown"][0]
                .get("audio_seconds")
                .is_none()
        );
        for legacy in [price("groq", reported)?, price("openrouter", None)?] {
            assert_eq!(legacy["model_breakdown"][0]["audio_seconds"], 60.0);
        }
        let not_transcription = calculate_billing_for_segments(&json!([{
            "kind": "chat",
            "model": "whisper-large-v3",
            "audio_seconds": 60
        }]))?;
        assert!(
            not_transcription["model_breakdown"][0]
                .get("audio_seconds")
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn transcription_cost_rejects_values_past_the_integer_range() {
        let two_pow_63 = 9_223_372_036_854_775_808.0;
        assert_eq!(
            transcription_cost(two_pow_63, 0.0, 3_600.0),
            Err(AiPricingError::Overflow)
        );
        assert_eq!(
            transcription_cost(two_pow_63 / 2.0, 0.0, 3_600.0),
            Ok(4_611_686_018_427_387_904)
        );
    }

    #[test]
    fn credit_displays_have_two_decimals() -> Result<(), AiPricingError> {
        assert_eq!(format_credit_units(0), "0.00");
        assert_eq!(format_credit_units(5), "0.05");
        assert_eq!(format_credit_units(1_234), "12.34");
        let search = calculate_billing_for_segments(&json!([{
            "kind": "web_search",
            "source": "firecrawl",
            "metadata": {"web_search_requests": 1, "firecrawl_credits_used": 2}
        }]))?;
        assert_eq!(search["charged_credits_display"], "0.34");
        Ok(())
    }

    proptest::proptest! {
        #[test]
        fn decimal_text_round_trips_at_its_own_scale(
            whole in 0_u64..1_000_000_000_000,
            fraction in 0_u64..1_000_000_000_000,
            scale in 1_usize..=12,
            negative in proptest::prelude::any::<bool>(),
        ) {
            let fraction = fraction % 10_u64.pow(scale as u32);
            let text = format!("{}{whole}.{fraction:0scale$}", if negative { "-" } else { "" });
            let parsed = ExactDecimal::parse_str(&text);
            proptest::prop_assert!(parsed.is_some());
            let rendered = parsed.map(ExactDecimal::fixed_string);
            let expected = if negative && whole == 0 && fraction == 0 {
                format!("{whole}.{fraction:0scale$}")
            } else {
                text.clone()
            };
            proptest::prop_assert_eq!(rendered, Some(Ok(expected)));
        }

        /// Costs with 12 decimals, up to US$1 each, add up like integers.
        #[test]
        fn added_costs_match_integer_sums(
            left in 0_u64..1_000_000_000_000,
            right in 0_u64..1_000_000_000_000,
        ) {
            let cost = |trillionths: u64| {
                format!("{}.{:012}", trillionths / 10_u64.pow(12), trillionths % 10_u64.pow(12))
            };
            let sum = cost(left).parse().ok().zip(cost(right).parse().ok());
            let sum = sum.map(|(left, right)| add_costs(left, right));
            proptest::prop_assert_eq!(sum, Some(cost(left + right)));
        }

        /// Up to US$1,000 each, the last decimal can be one lower, never higher.
        #[test]
        fn added_costs_never_exceed_integer_sums(
            left in 0_u64..1_000_000_000_000_000,
            right in 0_u64..1_000_000_000_000_000,
        ) {
            let cost = |trillionths: u64| {
                format!("{}.{:012}", trillionths / 10_u64.pow(12), trillionths % 10_u64.pow(12))
            };
            let sum = cost(left).parse().ok().zip(cost(right).parse().ok());
            let sum = sum.map(|(left, right)| add_costs(left, right));
            let total = left + right;
            let allowed = [Some(cost(total)), Some(cost(total.saturating_sub(1)))];
            proptest::prop_assert!(allowed.contains(&sum), "{sum:?} for {allowed:?}");
        }

        /// Rounds of one reply that add up to a whole number of credit units
        /// cost exactly that, however many decimals each one has.
        #[test]
        fn rounds_never_cost_more_than_their_sum(
            mut rounds in proptest::collection::vec(1_u64..1_000_000_000_000, 1..8),
        ) {
            // Costs in quadrillionths of a dollar; a unit is US$0.00005.
            const UNIT: u64 = 50_000_000_000;
            let total = rounds.iter().sum::<u64>().next_multiple_of(UNIT);
            rounds.push(total - rounds.iter().sum::<u64>());
            let segments = rounds
                .iter()
                .map(|round| {
                    let cost = add_costs(format!("0.{round:015}").parse().unwrap_or(1.0), 0.0);
                    json!({
                        "kind": "chat",
                        "model": "deepseek-v4-1-flash-1214-unrestricted",
                        "usage": {"cost": cost},
                        "metadata": {"provider": "venice"}
                    })
                })
                .collect::<Vec<_>>();
            let output = calculate_billing_for_segments(&Value::Array(segments))
                .map(|output| output["charged_credit_units"].as_u64());
            proptest::prop_assert_eq!(output, Ok(Some(total / UNIT)));
        }
    }

    #[test]
    fn unparseable_upstream_costs_count_as_missing() -> Result<(), AiPricingError> {
        for usage in [
            json!({"cost_details": {}}),
            json!({"cost_details": {"upstream_inference_cost": "abc"}}),
        ] {
            let output = calculate_billing_for_segments(&json!([{
                "kind": "chat",
                "model": "synthetic/model",
                "source": "openrouter",
                "usage": usage,
            }]))?;
            assert_eq!(output["pricing_complete"], false);
        }
        Ok(())
    }

    #[test]
    fn segments_without_provider_or_model_get_default_labels() -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([
            {"kind": "youtube_transcript", "source": ""},
            {"kind": "web_search", "source": "", "metadata": {"firecrawl_credits_used": 1}},
            {"kind": "chat", "source": "openrouter"}
        ]))?;
        assert_eq!(output["segment_breakdown"][0]["provider"], "unknown");
        assert_eq!(output["segment_breakdown"][1]["provider"], "firecrawl");
        assert_eq!(
            output["unsupported_notes"],
            json!(["missing_usage_or_cost:segment=2:provider=openrouter:model=unknown"])
        );
        Ok(())
    }

    #[test]
    fn web_searches_without_firecrawl_credits_are_priced_like_other_segments()
    -> Result<(), AiPricingError> {
        let output = calculate_billing_for_segments(&json!([{
            "kind": "web_search",
            "source": "firecrawl",
            "metadata": {"web_search_requests": 1}
        }]))?;
        assert_eq!(output["tool_breakdown"], json!([]));
        assert_eq!(output["segment_breakdown"][0]["pricing_basis"], "missing");
        Ok(())
    }
}
