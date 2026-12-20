//! Pure token-signal detection, selection, formatting, and callback state.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;
use url::form_urlencoded;

use crate::locale::Locale;
use crate::price_queries::ChartPeriod;
use crate::telegram_actions::{CopyTextButton, InlineKeyboardButton, InlineKeyboardMarkup};

/// Zero means persistent button state; quote/history caches still expire.
pub const SIGNAL_STATE_TTL_SECONDS: i64 = 0;
pub const SIGNAL_REFRESH_COOLDOWN_SECONDS: i64 = 15;
/// Reject chart candles whose prices are many orders of magnitude away from
/// the current token price. Providers occasionally return malformed launch
/// candles that would otherwise flatten the whole chart and inflate ATH.
pub const MAX_CANDLE_PRICE_RATIO: f64 = 1_000_000.0;
const PUMP_INITIAL_REAL_TOKENS: f64 = 793_100_000_000_000.0;

static SOLANA_ADDRESS: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[1-9A-HJ-NP-Za-km-z]{32,44}(?:pump)?$").ok());
static EVM_ADDRESS: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^0x[a-fA-F0-9]{40}$").ok());
static TOKEN_SYMBOL: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^\$([A-Za-z0-9][A-Za-z0-9.\-]{0,31})$").ok());

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenAddress {
    pub chain_id: String,
    pub network: String,
    pub tag: String,
    pub address: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PairToken {
    pub address: String,
    pub name: String,
    pub symbol: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairTransactions {
    pub buys: Value,
    pub sells: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairTransactionWindows {
    pub h1: PairTransactions,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairPriceChange {
    pub h1: Value,
    pub h24: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairVolume {
    pub h24: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairLiquidity {
    pub usd: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairWebsite {
    pub label: String,
    pub url: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairSocial {
    #[serde(rename = "type")]
    pub kind: String,
    pub url: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PairInfo {
    pub header: String,
    pub image_url: String,
    pub open_graph: String,
    pub websites: Vec<PairWebsite>,
    pub socials: Vec<PairSocial>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TokenPair {
    pub chain_id: String,
    pub url: String,
    pub pair_address: String,
    pub base_token: PairToken,
    pub price_usd: Value,
    pub price_change: PairPriceChange,
    pub market_cap: Value,
    pub fdv: Value,
    pub volume: PairVolume,
    pub liquidity: PairLiquidity,
    pub txns: PairTransactionWindows,
    pub pair_created_at: Value,
    pub info: PairInfo,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PumpMetadata {
    pub image_uri: String,
    pub twitter: String,
    pub telegram: String,
    pub website: String,
    pub created_timestamp: Value,
    pub real_token_reserves: Value,
    pub total_supply: Value,
    pub ath_market_cap: Value,
    pub ath_market_cap_timestamp: Value,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenSignal {
    pub token: TokenAddress,
    pub pair: TokenPair,
    pub candles: Vec<Vec<f64>>,
    pub supply: Option<f64>,
    pub token_image_url: Option<String>,
    pub socials: BTreeMap<String, String>,
    pub pump: Option<PumpMetadata>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenSignalCandidates {
    pub signals: Vec<TokenSignal>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_period: Option<String>,
    pub chat_id: String,
    pub message_id: i64,
    pub source_message_id: i64,
    pub requester_id: String,
    pub chain_id: String,
    pub network: String,
    pub tag: String,
    pub address: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_refresh_at: Option<i64>,
    /// The market selection this chart was picked from and how many other
    /// matches it has, so a refresh keeps the button that switches to them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternatives: Option<(String, usize)>,
}

impl SignalState {
    #[must_use]
    pub fn token(&self) -> TokenAddress {
        TokenAddress {
            chain_id: self.chain_id.clone(),
            network: self.network.clone(),
            tag: self.tag.clone(),
            address: self.address.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignalQuery {
    Address(TokenAddress),
    Symbol(String),
    /// A provider slug extracted from a CoinMarketCap or CoinGecko URL.
    Slug(String),
}

#[must_use]
pub fn detect_signal_query(text: &str) -> Option<SignalQuery> {
    let candidate = text.trim();
    if candidate.is_empty() || candidate.chars().any(char::is_whitespace) {
        return None;
    }
    if EVM_ADDRESS
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(candidate))
    {
        return Some(SignalQuery::Address(TokenAddress {
            chain_id: "ethereum".to_owned(),
            network: "eth".to_owned(),
            tag: "ETH".to_owned(),
            address: candidate.to_ascii_lowercase(),
        }));
    }
    if is_solana_address(candidate) {
        return Some(SignalQuery::Address(TokenAddress {
            chain_id: "solana".to_owned(),
            network: "solana".to_owned(),
            tag: "SOL".to_owned(),
            address: candidate.to_owned(),
        }));
    }
    if let Some(slug) = provider_slug_from_url(candidate) {
        return Some(SignalQuery::Slug(slug));
    }
    TOKEN_SYMBOL
        .as_ref()
        .and_then(|pattern| pattern.captures(candidate))
        .and_then(|captures| captures.get(1))
        .map(|symbol| SignalQuery::Symbol(symbol.as_str().to_ascii_lowercase()))
}

/// A Solana address is base58 for exactly 32 bytes. The regex alone also
/// matches long laughs like "JAJAJAJA...", so those are rejected too.
fn is_solana_address(candidate: &str) -> bool {
    SOLANA_ADDRESS
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(candidate))
        && base58_decoded_len(candidate) == Some(32)
        && !looks_like_keyboard_laugh(candidate)
}

/// Random 32-byte keys almost always mix digits and many letters; laughs and
/// keyboard mashes repeat a handful of letters.
fn looks_like_keyboard_laugh(candidate: &str) -> bool {
    !candidate.bytes().any(|byte| byte.is_ascii_digit())
        && candidate
            .bytes()
            .map(|byte| byte.to_ascii_lowercase())
            .collect::<HashSet<_>>()
            .len()
            < 8
}

fn base58_decoded_len(value: &str) -> Option<usize> {
    const ALPHABET: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let leading_zeros = value.bytes().take_while(|byte| *byte == b'1').count();
    // Little-endian base-256 digits of the decoded number.
    let mut bytes: Vec<u8> = Vec::new();
    for character in value.bytes() {
        let mut carry = ALPHABET.iter().position(|digit| *digit == character)?;
        for byte in &mut bytes {
            carry += usize::from(*byte) * 58;
            *byte = (carry & 0xff) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xff) as u8);
            carry >>= 8;
        }
    }
    Some(leading_zeros + bytes.len())
}

fn provider_slug_from_url(candidate: &str) -> Option<String> {
    let parsed = Url::parse(candidate).ok()?;
    let host = parsed.host_str()?.to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host);
    let marker = match host {
        "coinmarketcap.com" => "currencies",
        "coingecko.com" => "coins",
        _ => return None,
    };
    let mut segments = parsed.path_segments()?;
    let found_marker = segments.any(|segment| segment.eq_ignore_ascii_case(marker));
    if !found_marker {
        return None;
    }
    let slug = segments.next()?.trim().to_ascii_lowercase();
    if slug.is_empty()
        || slug.len() > 128
        || !slug
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
    {
        return None;
    }
    Some(slug)
}

/// Normalize a provider name or slug for exact token-name matching.
#[must_use]
pub fn normalize_token_name(value: &str) -> String {
    let value = value.replace(['\'', '’'], "");
    let words = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut normalized: Vec<String> = Vec::with_capacity(words.len());
    for word in words {
        if word == "s"
            && let Some(previous) = normalized.last_mut()
        {
            previous.push('s');
            continue;
        }
        normalized.push(word);
    }
    normalized.join(" ")
}

#[must_use]
pub fn signal_state_key(signal_id: &str) -> String {
    format!("token_signal:{signal_id}")
}

#[must_use]
pub fn stable_signal_id(chat_id: i64, message_id: i64, requester_id: i64, now_unix: i64) -> String {
    let digest =
        Sha256::digest(format!("{chat_id}:{message_id}:{requester_id}:{now_unix}").as_bytes());
    digest
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn optional_money(value: &Value, price: bool) -> String {
    if value.is_null() {
        "N/A".to_owned()
    } else {
        format_money(number(value), price)
    }
}
fn optional_count(value: &Value) -> String {
    if value.is_null() {
        "N/A".to_owned()
    } else {
        (number(value) as i64).to_string()
    }
}

/// Compact token quote for mixed asset lists; unavailable values stay explicit.
#[must_use]
pub fn format_signal_quote(signal: &TokenSignal, timeframe: Option<&str>) -> String {
    format_signal_quote_with_candles(signal, timeframe, None)
}

/// Like [`format_signal_quote`], using extra history only for the % change.
#[must_use]
pub fn format_signal_quote_with_candles(
    signal: &TokenSignal,
    timeframe: Option<&str>,
    candles: Option<&[Vec<f64>]>,
) -> String {
    let (change, period) = signal_change_for_timeframe(signal, timeframe, candles);
    crate::output_format::quote(
        &signal.pair.base_token.symbol,
        numeric_value(&signal.pair.price_usd).unwrap_or(f64::NAN),
        "USD",
        change,
        &period,
    )
}

/// Values used when a token signal is shown alongside market-provider
/// candidates in the unified asset-selection menu.
#[must_use]
pub fn signal_market_values(signal: &TokenSignal, timeframe: Option<&str>) -> (String, String) {
    signal_market_values_with_candles(signal, timeframe, None)
}

/// Like [`signal_market_values`], using extra history only for the % change.
#[must_use]
pub fn signal_market_values_with_candles(
    signal: &TokenSignal,
    timeframe: Option<&str>,
    candles: Option<&[Vec<f64>]>,
) -> (String, String) {
    // `number` only returns finite values.
    let price = number(&signal.pair.price_usd);
    let price = if price > 0.0 {
        format_money(price, true).trim_start_matches('$').to_owned()
    } else {
        "N/A".to_owned()
    };
    let (change, period) = signal_change_for_timeframe(signal, timeframe, candles);
    let change = change.map_or_else(|| "N/A".to_owned(), format_percentage);
    (price, format!("{change} {period}"))
}

/// The % change a token caption shows for a period, so a chart drawn for the
/// same period shows the same number.
#[must_use]
pub fn signal_period_change(
    signal: &TokenSignal,
    timeframe: Option<&str>,
    candles: Option<&[Vec<f64>]>,
) -> Option<f64> {
    signal_change_for_timeframe(signal, timeframe, candles).0
}

fn signal_change_for_timeframe(
    signal: &TokenSignal,
    timeframe: Option<&str>,
    candles: Option<&[Vec<f64>]>,
) -> (Option<f64>, String) {
    let requested = timeframe.unwrap_or("24h");
    let dex = match timeframe {
        Some("1h") => numeric_value(&signal.pair.price_change.h1),
        Some("24h") | Some("1d") | None => numeric_value(&signal.pair.price_change.h24),
        _ => None,
    };
    if let Some(change) = dex {
        return (Some(change), requested.to_owned());
    }
    let requested_seconds = match timeframe {
        None => 86_400,
        Some(period) => match ChartPeriod::parse(period) {
            Some(parsed) => parsed.seconds,
            None => return (None, requested.to_owned()),
        },
    };
    let history = candles
        .filter(|candles| !candles.is_empty())
        .unwrap_or(&signal.candles);
    if let Some(labeled) = label_span_change(history, requested_seconds, requested) {
        return labeled;
    }
    if candles.is_some_and(|candles| !candles.is_empty())
        && !signal.candles.is_empty()
        && let Some(labeled) = label_span_change(&signal.candles, requested_seconds, requested)
    {
        return labeled;
    }
    (None, requested.to_owned())
}

fn label_span_change(
    history: &[Vec<f64>],
    requested_seconds: i64,
    requested: &str,
) -> Option<(Option<f64>, String)> {
    match candle_change_for_span(history, requested_seconds) {
        Some((change, actual_seconds)) => {
            span_period_label(actual_seconds, requested_seconds, requested)
                .map(|period| (Some(change), period))
        }
        None => None,
    }
}

/// Label for a covered span: history reaching at least 90% of the window
/// keeps the requested period, so 29.3 days of a 30d ask reads 30d.
/// Shorter history is labeled with its actual span instead.
#[must_use]
pub fn span_period_label(
    actual_seconds: i64,
    requested_seconds: i64,
    requested: &str,
) -> Option<String> {
    if actual_seconds >= requested_seconds.saturating_mul(9) / 10 {
        Some(requested.to_owned())
    } else {
        format_available_period(actual_seconds)
    }
}

/// Whether a candle set carries a computable move for a span in seconds.
#[must_use]
pub fn has_candle_change(candles: &[Vec<f64>], seconds: i64) -> bool {
    candle_change_for_span(candles, seconds).is_some()
}

fn numeric_value(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|value| value.parse::<f64>().ok()))
        .filter(|value| value.is_finite())
}

fn candle_change_for_span(candles: &[Vec<f64>], seconds: i64) -> Option<(f64, i64)> {
    let mut closes = candles
        .iter()
        .filter_map(|candle| {
            let timestamp = candle
                .first()
                .copied()?
                .is_finite()
                .then(|| candle[0] as i64)?;
            let close = candle.get(4).copied()?.is_finite().then_some(candle[4])?;
            (close > 0.0).then_some((timestamp, close))
        })
        .collect::<Vec<_>>();
    closes.sort_by_key(|(timestamp, _)| *timestamp);
    let (latest_timestamp, latest_close) = closes.last().copied()?;
    if let Some((_, reference)) = closes
        .iter()
        .rev()
        .find(|(timestamp, _)| latest_timestamp.saturating_sub(*timestamp) >= seconds)
    {
        return Some(((latest_close / reference - 1.0) * 100.0, seconds));
    }
    let (oldest_timestamp, oldest_close) = closes.first().copied()?;
    let actual = latest_timestamp.saturating_sub(oldest_timestamp);
    // Every kept close is positive.
    (actual > 0).then_some(((latest_close / oldest_close - 1.0) * 100.0, actual))
}

fn format_available_period(seconds: i64) -> Option<String> {
    let seconds = seconds.max(0);
    if seconds >= 365 * 86_400 {
        Some(format!("{}y", seconds / (365 * 86_400)))
    } else if seconds >= 86_400 {
        Some(format!("{}d", seconds / 86_400))
    } else if seconds >= 3_600 {
        Some(format!("{}h", seconds / 3_600))
    } else if seconds >= 60 {
        Some(format!("{}min", seconds / 60))
    } else {
        None
    }
}

fn number(value: &Value) -> f64 {
    numeric_value(value).unwrap_or(0.0)
}

#[must_use]
pub fn pair_rank(pair: &TokenPair) -> (f64, f64) {
    (number(&pair.liquidity.usd), number(&pair.volume.h24))
}

fn compare_rank(left: &TokenPair, right: &TokenPair) -> Ordering {
    let (left_liquidity, left_volume) = pair_rank(left);
    let (right_liquidity, right_volume) = pair_rank(right);
    left_liquidity
        .total_cmp(&right_liquidity)
        .then_with(|| left_volume.total_cmp(&right_volume))
}

#[must_use]
pub fn choose_best_pair(pairs: &[TokenPair]) -> Option<TokenPair> {
    pairs
        .iter()
        .max_by(|left, right| compare_rank(left, right))
        .cloned()
}

#[must_use]
pub fn token_from_pair(pair: &TokenPair) -> Option<TokenAddress> {
    let (network, tag) = match pair.chain_id.as_str() {
        "solana" => ("solana", "SOL"),
        "ethereum" => ("eth", "ETH"),
        chain
            if !chain.is_empty()
                && EVM_ADDRESS.as_ref().is_some_and(|pattern| {
                    pattern.is_match(&pair.base_token.address.to_ascii_lowercase())
                }) =>
        {
            (chain, "")
        }
        _ => return None,
    };
    if pair.base_token.address.is_empty() {
        return None;
    }
    Some(TokenAddress {
        chain_id: pair.chain_id.clone(),
        network: network.to_owned(),
        tag: if tag.is_empty() {
            pair.chain_id.to_ascii_uppercase()
        } else {
            tag.to_owned()
        },
        address: if pair.chain_id != "solana" {
            pair.base_token.address.to_ascii_lowercase()
        } else {
            pair.base_token.address.clone()
        },
    })
}

#[must_use]
pub fn choose_symbol_pair(pairs: &[TokenPair], symbol: &str) -> Option<TokenPair> {
    let normalized = symbol.trim_start_matches('$').to_ascii_lowercase();
    let supported = pairs
        .iter()
        .filter(|pair| token_from_pair(pair).is_some())
        .cloned()
        .collect::<Vec<_>>();
    let exact = supported
        .iter()
        .filter(|pair| pair.base_token.symbol.to_ascii_lowercase() == normalized)
        .cloned()
        .collect::<Vec<_>>();
    choose_best_pair(&exact)
}

#[must_use]
pub fn token_image_url(pair: &TokenPair, pump: Option<&PumpMetadata>) -> Option<String> {
    if let Some(pump) = pump
        && !pump.image_uri.is_empty()
    {
        return Some(pump.image_uri.clone());
    }
    [
        &pair.info.header,
        &pair.info.image_url,
        &pair.info.open_graph,
    ]
    .into_iter()
    .find(|value| !value.is_empty())
    .cloned()
}

#[must_use]
pub fn token_socials(pair: &TokenPair, pump: Option<&PumpMetadata>) -> BTreeMap<String, String> {
    let mut socials = BTreeMap::new();
    if let Some(pump) = pump {
        for (label, value) in [
            ("X", &pump.twitter),
            ("TG", &pump.telegram),
            ("Web", &pump.website),
        ] {
            if !value.trim().is_empty() {
                socials.insert(label.to_owned(), value.trim().to_owned());
            }
        }
    }
    for website in &pair.info.websites {
        if website.url.is_empty() {
            continue;
        }
        if !socials.contains_key("Web") {
            socials.insert("Web".to_owned(), website.url.clone());
        } else if !website.label.is_empty() {
            socials
                .entry(website.label.chars().take(12).collect())
                .or_insert_with(|| website.url.clone());
        }
    }
    for social in &pair.info.socials {
        if social.url.is_empty() {
            continue;
        }
        let kind = social.kind.to_ascii_lowercase();
        let label = match kind.as_str() {
            "twitter" | "x" => "X".to_owned(),
            "telegram" => "TG".to_owned(),
            "tiktok" => "TikTok".to_owned(),
            "discord" => "Discord".to_owned(),
            "" => "Link".to_owned(),
            _ => kind.chars().take(12).collect(),
        };
        socials.entry(label).or_insert_with(|| social.url.clone());
    }
    socials
}

fn trim_decimal(mut value: String) -> String {
    if value.contains('.') {
        while value.ends_with('0') {
            value.pop();
        }
        if value.ends_with('.') {
            value.pop();
        }
    }
    value
}

fn trim_exact_suffix(mut value: String, suffix: &str) -> String {
    if value.ends_with(suffix) {
        value.truncate(value.len().saturating_sub(suffix.len()));
    }
    value
}

fn grouped_integer(value: f64) -> String {
    let rounded = format!("{value:.0}");
    let (sign, digits) = rounded
        .strip_prefix('-')
        .map_or(("", rounded.as_str()), |digits| ("-", digits));
    let mut output = String::new();
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            output.push(',');
        }
        output.push(character);
    }
    format!("{sign}{output}")
}

#[must_use]
pub fn format_money(value: f64, price: bool) -> String {
    if price {
        if value != 0.0 && value.abs() < 0.00000001 {
            return format!("${value:.3e}");
        }
        let decimals = if value >= 1.0 {
            3
        } else if value >= 0.01 {
            4
        } else {
            8
        };
        return format!("${}", trim_decimal(format!("{value:.decimals$}")));
    }
    let absolute = value.abs();
    if absolute >= 1_000_000_000.0 {
        return format!(
            "${}B",
            trim_exact_suffix(format!("{:.2}", value / 1e9), ".00")
        );
    }
    if absolute >= 1_000_000.0 {
        return format!(
            "${}M",
            trim_exact_suffix(format!("{:.2}", value / 1e6), ".00")
        );
    }
    if absolute >= 1_000.0 {
        return format!(
            "${}K",
            trim_exact_suffix(format!("{:.1}", value / 1e3), ".0")
        );
    }
    let decimals = if absolute >= 1.0 {
        2
    } else if absolute >= 0.01 {
        4
    } else {
        8
    };
    format!("${}", trim_decimal(format!("{value:.decimals$}")))
}

fn format_amount(value: f64) -> String {
    let absolute = value.abs();
    if absolute >= 1_000_000_000.0 {
        return format!("{}B", trim_decimal(format!("{:.1}", value / 1e9)));
    }
    if absolute >= 1_000_000.0 {
        return format!("{}M", trim_decimal(format!("{:.1}", value / 1e6)));
    }
    if absolute >= 1_000.0 {
        return format!("{}K", trim_decimal(format!("{:.1}", value / 1e3)));
    }
    grouped_integer(value)
}

fn format_percentage(value: f64) -> String {
    if value.abs() < 0.05 {
        return "+0%".to_owned();
    }
    let prefix = if value >= 0.0 { "+" } else { "" };
    format!("{prefix}{}%", trim_decimal(format!("{value:.1}")))
}

fn age_text(seconds: i64) -> String {
    let seconds = seconds.max(0);
    let days = seconds / 86_400;
    if days >= 365 {
        return format!("{}y", days / 365);
    }
    if days >= 1 {
        return format!("{days}d");
    }
    let hours = seconds / 3_600;
    if hours >= 1 {
        return format!("{hours}h");
    }
    format!("{}m", (seconds / 60).max(1))
}

fn age_from_milliseconds(value: &Value, now_unix: i64) -> Option<String> {
    let milliseconds = number(value);
    (milliseconds > 0.0).then(|| age_text(now_unix.saturating_sub((milliseconds / 1_000.0) as i64)))
}

fn age_from_candles(candles: &[Vec<f64>], now_unix: i64) -> Option<String> {
    candles
        .iter()
        .filter_map(|candle| candle.first().copied())
        .map(|timestamp| timestamp as i64)
        .min()
        .map(|timestamp| age_text(now_unix.saturating_sub(timestamp)))
}

fn pump_progress(pump: Option<&PumpMetadata>) -> Option<f64> {
    let pump = pump.filter(|pump| !pump.complete)?;
    let reserves = number(&pump.real_token_reserves);
    (reserves >= 0.0)
        .then(|| (100.0 - reserves * 100.0 / PUMP_INITIAL_REAL_TOKENS).clamp(0.0, 100.0))
}

fn compact_address(token: &TokenAddress) -> String {
    let prefix = token.address.chars().take(3).collect::<String>();
    let suffix = token
        .address
        .chars()
        .rev()
        .take(4)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    format!("{prefix}...{suffix}")
}

fn html_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn html_link(label: &str, url: &str) -> String {
    format!(
        "<a href=\"{}\">{}</a>",
        html_escape(url),
        html_escape(label)
    )
}

fn social_rows(socials: &BTreeMap<String, String>) -> Vec<String> {
    let mut links = Vec::new();
    let mut seen = HashSet::new();
    for label in ["X", "TG", "Web", "TikTok", "Discord"] {
        if let Some(url) = socials.get(label).filter(|url| !url.is_empty()) {
            links.push(html_link(label, url));
            seen.insert(label.to_owned());
        }
    }
    for (label, url) in socials {
        if !seen.contains(label) && !url.is_empty() {
            links.push(html_link(label, url));
        }
    }
    if links.is_empty() {
        Vec::new()
    } else {
        vec![String::new(), links.join(" | ")]
    }
}

fn encoded_query(value: &str) -> String {
    form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

fn link_rows(signal: &TokenSignal, symbol: &str) -> [String; 2] {
    let token = &signal.token;
    let pair = &signal.pair;
    if !matches!(token.chain_id.as_str(), "ethereum" | "solana") {
        let dex = format!(
            "https://dexscreener.com/{}/{}",
            token.chain_id,
            if pair.pair_address.is_empty() {
                &token.address
            } else {
                &pair.pair_address
            }
        );
        let search = format!(
            "https://x.com/search?f=live&q={}&src=typed_query",
            encoded_query(&format!("(${symbol} OR {})", token.address))
        );
        return [
            [
                html_link("Dexscreener", &dex),
                html_link("Search X", &search),
            ]
            .join(" | "),
            String::new(),
        ];
    }
    let explorer = if token.chain_id == "ethereum" {
        format!("https://etherscan.io/address/{}", token.address)
    } else {
        format!("https://solscan.io/token/{}", token.address)
    };
    let defined = format!("https://www.defined.fi/{}/{}", token.network, token.address);
    let pair_address = if pair.pair_address.is_empty() {
        &token.address
    } else {
        &pair.pair_address
    };
    let gecko = format!(
        "https://www.geckoterminal.com/{}/pools/{pair_address}",
        token.network
    );
    let mut search = format!("(${symbol} OR {}", token.address);
    if !pair.pair_address.is_empty() {
        search.push_str(&format!(" OR url:{}", pair.pair_address));
    }
    search.push(')');
    let x_search = format!(
        "https://x.com/search?f=live&q={}&src=typed_query",
        encoded_query(&search)
    );
    let dexscreener = if pair.url.is_empty() {
        "Dexscreener".to_owned()
    } else {
        html_link("Dexscreener", &pair.url)
    };
    let primary = if pair.pair_address.is_empty() && pair.url.starts_with("https://pump.fun/coin/")
    {
        [
            html_link("Pump.fun", &pair.url),
            html_link("Explorer", &explorer),
            html_link("Search X", &x_search),
        ]
        .join(" | ")
    } else {
        [
            html_link("Defined", &defined),
            dexscreener,
            html_link("GeckoTerminal", &gecko),
            html_link("Explorer", &explorer),
            html_link("Search X", &x_search),
        ]
        .join(" | ")
    };
    let trade = if token.chain_id == "ethereum" {
        [
            html_link(
                "GMGN",
                &format!("https://gmgn.ai/eth/token/{}", token.address),
            ),
            html_link(
                "OKX",
                &format!("https://web3.okx.com/token/ethereum/{}", token.address),
            ),
            html_link(
                "Photon",
                &format!(
                    "https://photon.tinyastro.io/en/r/@respondedor/{}",
                    token.address
                ),
            ),
        ]
        .join(" | ")
    } else {
        [
            html_link(
                "GMGN",
                &format!("https://gmgn.ai/sol/token/{}", token.address),
            ),
            html_link("Axiom", &format!("https://axiom.trade/t/{}", token.address)),
            html_link(
                "Trojan",
                &format!("https://t.me/menelaus_trojanbot?start={}", token.address),
            ),
            html_link(
                "Bloom",
                &format!("https://t.me/BloomSolana_bot?start=ca_{}", token.address),
            ),
            html_link(
                "Photon",
                &format!(
                    "https://photon-sol.tinyastro.io/en/r/@respondedor/{}",
                    token.address
                ),
            ),
        ]
        .join(" | ")
    };
    [primary, trade]
}

fn ath(candles: &[Vec<f64>], reference_price: Option<f64>) -> Option<(f64, i64)> {
    candles
        .iter()
        .filter(|candle| is_usable_chart_candle(candle, reference_price))
        .map(|candle| (candle[2], candle[0] as i64))
        .max_by(|left, right| left.0.total_cmp(&right.0))
}

/// Return whether an OHLC row is safe to use for a linear price chart.
///
/// This keeps malformed provider data from dominating the axis. A reference
/// price is optional because historical rows may be inspected before a live
/// quote is available.
#[must_use]
pub fn is_usable_chart_candle(candle: &[f64], reference_price: Option<f64>) -> bool {
    if candle.len() < 5 || !candle[0].is_finite() {
        return false;
    }
    let [open, high, low, close] = [candle[1], candle[2], candle[3], candle[4]];
    if ![open, high, low, close]
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
        || high < low
        || open < low
        || open > high
        || close < low
        || close > high
        || high / low > MAX_CANDLE_PRICE_RATIO
    {
        return false;
    }
    if let Some(reference) = reference_price.filter(|value| value.is_finite() && *value > 0.0) {
        let high_ratio = high / reference;
        let low_ratio = reference / low;
        // Both ratios are positive, and an overflow to infinity fails the cap too.
        if high_ratio > MAX_CANDLE_PRICE_RATIO || low_ratio > MAX_CANDLE_PRICE_RATIO {
            return false;
        }
    }
    true
}

#[must_use]
pub fn format_signal_caption(signal: &TokenSignal, now_unix: i64) -> String {
    format_signal_caption_for_period(signal, now_unix, None)
}

#[must_use]
pub fn format_signal_caption_for_period(
    signal: &TokenSignal,
    now_unix: i64,
    timeframe: Option<&str>,
) -> String {
    format_signal_caption_for_period_with_candles(signal, now_unix, timeframe, None)
}

#[must_use]
pub fn format_signal_caption_for_period_with_candles(
    signal: &TokenSignal,
    now_unix: i64,
    timeframe: Option<&str>,
    candles: Option<&[Vec<f64>]>,
) -> String {
    let pair = &signal.pair;
    let name = if pair.base_token.name.is_empty() {
        "Token"
    } else {
        &pair.base_token.name
    };
    let symbol = if pair.base_token.symbol.is_empty() {
        "TOKEN".to_owned()
    } else {
        pair.base_token.symbol.to_ascii_uppercase()
    };
    let price = number(&pair.price_usd);
    let market_cap = {
        let market_cap = number(&pair.market_cap);
        if market_cap == 0.0 {
            number(&pair.fdv)
        } else {
            market_cap
        }
    };
    let liquidity = number(&pair.liquidity.usd);
    let displayed_liquidity = if signal.token.chain_id == "solana" {
        liquidity / 2.0
    } else {
        liquidity
    };
    let buys = optional_count(&pair.txns.h1.buys);
    let sells = optional_count(&pair.txns.h1.sells);
    let pump_ath = signal
        .pump
        .as_ref()
        .map_or(0.0, |pump| number(&pump.ath_market_cap));
    let (ath_value, ath_timestamp) = if pump_ath > 0.0 {
        let timestamp = signal
            .pump
            .as_ref()
            .map(|pump| number(&pump.ath_market_cap_timestamp) as i64 / 1_000)
            .filter(|timestamp| *timestamp > 0);
        (pump_ath, timestamp)
    } else if let Some((ath_price, timestamp)) =
        // `is_usable_chart_candle` ignores a reference price that is not positive.
        ath(&signal.candles, Some(price))
    {
        let value = if price > 0.0 && market_cap > 0.0 {
            market_cap * ath_price / price
        } else {
            ath_price
        };
        (value, Some(timestamp))
    } else {
        (0.0, None)
    };
    let ath_line = (ath_value > 0.0).then(|| {
        let drawdown_base = if market_cap > 0.0 { market_cap } else { price };
        let drawdown = if drawdown_base == 0.0 {
            0.0
        } else {
            (drawdown_base - ath_value) / ath_value * 100.0
        };
        let age = ath_timestamp.map_or_else(String::new, |timestamp| {
            format!(
                " / {}d",
                (now_unix.saturating_sub(timestamp) / 86_400).max(1)
            )
        });
        format!(
            "{} ({}{age})",
            format_money(ath_value, false),
            format_percentage(drawdown)
        )
    });
    let age = age_from_milliseconds(&pair.pair_created_at, now_unix)
        .or_else(|| {
            signal
                .pump
                .as_ref()
                .and_then(|pump| age_from_milliseconds(&pump.created_timestamp, now_unix))
        })
        .or_else(|| age_from_candles(&signal.candles, now_unix))
        .unwrap_or_else(|| "?".to_owned());
    let chain = pump_progress(signal.pump.as_ref()).map_or_else(
        || format!("#{}", signal.token.tag),
        |progress| format!("#{} (Pump @ {progress:.0}%)", signal.token.tag),
    );
    let (change, period) = signal_change_for_timeframe(signal, timeframe, candles);
    let change = change.map_or_else(|| "N/A".to_owned(), format_percentage);
    let mut stats = vec![format!(
        "<b>{}</b> USD ({change} {period})",
        optional_money(&pair.price_usd, true)
    )];
    if !pair.market_cap.is_null() || !pair.fdv.is_null() {
        stats.push(format!("MC <b>{}</b>", format_money(market_cap, false)));
    }
    if !pair.volume.h24.is_null() {
        stats.push(format!(
            "Vol 24h <b>{}</b>",
            optional_money(&pair.volume.h24, false)
        ));
    }
    if !pair.liquidity.usd.is_null() {
        stats.push(format!(
            "LP <b>{}</b>",
            format_money(displayed_liquidity, false)
        ));
    }
    if let Some(supply) = signal.supply.filter(|supply| *supply > 0.0) {
        stats.push(format!("Supply <b>{}</b>", format_amount(supply)));
    }
    if period == "1h" && (!pair.txns.h1.buys.is_null() || !pair.txns.h1.sells.is_null()) {
        stats.push(format!("1h: 🟩 {buys} 🟥 {sells}"));
    }
    if let Some(ath_line) = ath_line {
        stats.push(format!("ATH <b>{ath_line}</b>"));
    }
    let mut rows = vec![
        format!("<b>{}</b> (${symbol})", html_escape(name)),
        if age == "?" {
            chain
        } else {
            format!("{chain}, {age}")
        },
        format!(
            "<code>{}</code>",
            html_escape(&compact_address(&signal.token))
        ),
        String::new(),
    ];
    rows.extend(stats);
    rows.extend(social_rows(&signal.socials));
    rows.push(String::new());
    rows.extend(link_rows(signal, &symbol));
    rows.join("\n")
}

#[must_use]
pub fn has_usable_chart(signal: &TokenSignal) -> bool {
    let candles = signal
        .candles
        .iter()
        .filter(|candle| is_usable_chart_candle(candle, None))
        .collect::<Vec<_>>();
    if candles.len() < 5 {
        return false;
    }
    let high = candles
        .iter()
        .map(|candle| candle[2])
        .fold(0.0_f64, f64::max);
    let low = candles
        .iter()
        .map(|candle| candle[3])
        .fold(f64::INFINITY, f64::min);
    // Usable candles have positive prices, so only a flat chart is left to reject.
    (high - low).abs() > f64::EPSILON
}

#[must_use]
pub fn build_signal_keyboard(
    signal_id: &str,
    token: &TokenAddress,
    pair: &TokenPair,
) -> InlineKeyboardMarkup {
    build_signal_keyboard_localized(signal_id, token, pair, Locale::Es)
}

#[must_use]
pub fn build_signal_keyboard_localized(
    signal_id: &str,
    token: &TokenAddress,
    pair: &TokenPair,
    locale: Locale,
) -> InlineKeyboardMarkup {
    use crate::menu_ui::{button, close, localized};
    let dexscreener = if pair.url.is_empty() {
        format!("https://www.defined.fi/{}/{}", token.network, token.address)
    } else {
        pair.url.clone()
    };
    InlineKeyboardMarkup {
        inline_keyboard: vec![
            vec![
                button(
                    localized(locale, "Actualizar", "Refresh"),
                    format!("sig:ref:{signal_id}"),
                ),
                InlineKeyboardButton {
                    text: localized(locale, "Copiar dirección", "Copy address").to_owned(),
                    url: None,
                    callback_data: None,
                    copy_text: Some(CopyTextButton {
                        text: token.address.clone(),
                    }),
                },
            ],
            vec![
                InlineKeyboardButton {
                    text: localized(locale, "Ver gráfico", "Open chart").to_owned(),
                    url: Some(dexscreener),
                    callback_data: None,
                    copy_text: None,
                },
                close(locale, format!("sig:del:{signal_id}")),
            ],
        ],
    }
}

#[must_use]
pub fn callback_text(key: &str, locale: Locale) -> &'static str {
    match (key, locale) {
        ("expired", Locale::Es) => "Esta tarjeta ya venció",
        ("owner_only", Locale::Es) => "Solo quien pidió la tarjeta o un admin puede hacer eso",
        ("owner_only", Locale::En) => "Only the requester or an admin can do that",
        ("deleted", Locale::Es) => "Tarjeta borrada",
        ("deleted", Locale::En) => "Card deleted",
        ("cooldown", Locale::Es) => "Podés actualizar cada 15s",
        ("cooldown", Locale::En) => "You can refresh every 15s",
        ("no_data", Locale::Es) => "No encontré datos nuevos",
        ("no_data", Locale::En) => "I could not find new data",
        ("refresh_failed", Locale::Es) => "No pude actualizar la tarjeta",
        ("refresh_failed", Locale::En) => "I could not refresh the card",
        ("refreshed", Locale::Es) => "Tarjeta actualizada",
        ("refreshed", Locale::En) => "Card refreshed",
        _ => "This card expired",
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::{
        PairInfo, PairLiquidity, PairPriceChange, PairSocial, PairToken, PairTransactionWindows,
        PairTransactions, PairVolume, PairWebsite, PumpMetadata, SignalQuery, SignalState,
        TokenAddress, TokenPair, TokenSignal, age_text, build_signal_keyboard, callback_text,
        choose_best_pair, choose_symbol_pair, detect_signal_query, format_money,
        format_signal_caption, format_signal_caption_for_period,
        format_signal_caption_for_period_with_candles, format_signal_quote,
        format_signal_quote_with_candles, has_candle_change, has_usable_chart,
        is_usable_chart_candle, normalize_token_name, pair_rank, signal_market_values,
        signal_state_key, span_period_label, stable_signal_id, token_from_pair, token_image_url,
        token_socials, trim_decimal,
    };
    use crate::locale::Locale;

    const SOL_MINT: &str = "J8PSdNP3QewKq2Z1JJJFDMaqF7KcaiJhR7gbr5KZpump";
    const EVM: &str = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48";

    fn pair() -> TokenPair {
        TokenPair {
            chain_id: "solana".to_owned(),
            url: "https://dexscreener.com/solana/pair".to_owned(),
            pair_address: "pair1".to_owned(),
            base_token: PairToken {
                address: SOL_MINT.to_owned(),
                name: "Tung Tung".to_owned(),
                symbol: "TRIPLET".to_owned(),
            },
            price_usd: json!("0.0106"),
            price_change: PairPriceChange {
                h1: json!(5.1),
                h24: json!(2.3),
            },
            market_cap: json!(10_580_000),
            volume: PairVolume {
                h24: json!(851_700),
            },
            liquidity: PairLiquidity {
                usd: json!(246_700),
            },
            txns: PairTransactionWindows {
                h1: PairTransactions {
                    buys: json!(122),
                    sells: json!(148),
                },
            },
            pair_created_at: json!(1_710_000_000_000_i64),
            ..TokenPair::default()
        }
    }

    fn candles() -> Vec<Vec<f64>> {
        vec![
            vec![1.0, 1.0, 2.0, 0.8, 1.5, 1_000.0],
            vec![2.0, 1.5, 2.5, 1.2, 1.3, 1_000.0],
            vec![3.0, 1.3, 1.8, 1.0, 1.7, 1_000.0],
        ]
    }

    fn signal() -> TokenSignal {
        TokenSignal {
            token: TokenAddress {
                chain_id: "solana".to_owned(),
                network: "solana".to_owned(),
                tag: "SOL".to_owned(),
                address: SOL_MINT.to_owned(),
            },
            pair: pair(),
            candles: candles(),
            supply: Some(999_900_000.0),
            token_image_url: None,
            socials: BTreeMap::new(),
            pump: None,
        }
    }

    #[test]
    fn cashtags_and_missing_data_are_not_silently_discarded_or_zeroed() {
        for input in ["$F", "$1INCH", "$BRK.B", "$BTC"] {
            assert!(matches!(
                detect_signal_query(input),
                Some(SignalQuery::Symbol(_))
            ));
        }
        for input in ["$", "$two words", "$<bad>"] {
            assert_eq!(detect_signal_query(input), None);
        }
        let mut s = signal();
        s.pair.price_usd = serde_json::Value::Null;
        s.pair.price_change = Default::default();
        s.pair.volume = Default::default();
        s.pair.liquidity = Default::default();
        s.pair.txns = Default::default();
        let caption = format_signal_caption(&s, 0);
        assert!(caption.contains("<b>N/A</b> USD (N/A 24h)"));
        assert!(!caption.contains("Vol 24h"));
        assert!(!caption.contains("LP <b>"));
        assert!(!caption.contains("🟩 N/A"));
        assert_ne!(format_money(0.00000000001, true), "$0");
        assert_eq!(format_money(0.0, true), "$0");
    }

    #[test]
    fn detects_only_complete_solana_evm_and_cashtag_queries() {
        assert!(matches!(
            detect_signal_query(SOL_MINT),
            Some(SignalQuery::Address(TokenAddress { chain_id, .. })) if chain_id == "solana"
        ));
        assert!(matches!(
            detect_signal_query(EVM),
            Some(SignalQuery::Address(TokenAddress { chain_id, address, .. }))
                if chain_id == "ethereum" && address == EVM
        ));
        assert_eq!(
            detect_signal_query("$GLORP"),
            Some(SignalQuery::Symbol("glorp".to_owned()))
        );
        assert_eq!(detect_signal_query(&format!("buy {SOL_MINT}")), None);
        assert!(matches!(
            detect_signal_query("So11111111111111111111111111111111111111112"),
            Some(SignalQuery::Address(TokenAddress { chain_id, .. })) if chain_id == "solana"
        ));
        assert!(matches!(
            detect_signal_query("F3A1baCgv4TF79TSjdMTvpMDtNv8DJvHZwNc9DG8pump"),
            Some(SignalQuery::Address(TokenAddress { chain_id, .. })) if chain_id == "solana"
        ));
        // Exactly eight distinct letters are enough for a 32-byte address.
        assert!(matches!(
            detect_signal_query("ABCDEFGHABCDEFGHABCDEFGHABCDEFGHABCDEFGHABCD"),
            Some(SignalQuery::Address(TokenAddress { chain_id, .. })) if chain_id == "solana"
        ));
        for laugh in [
            "ABCDEFGABCDEFGABCDEFGABCDEFGABCDEFGABCDEFGAB",
            "JAKAJAJJAJAJAJAJAJAJJAJAJAJAJAJAJJAJA",
            "jajajajajajajajajajajajajajajajajajajaja",
            "JAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJAJA",
            "asdkjasdkjaskdjaskdjaksjdkasjdkajsd",
        ] {
            assert_eq!(detect_signal_query(laugh), None, "{laugh}");
        }
        assert_eq!(detect_signal_query("buy $glorp"), None);
    }

    #[test]
    fn detects_supported_provider_urls_as_slug_queries() {
        assert_eq!(
            detect_signal_query("https://coinmarketcap.com/currencies/hunter-biden-s-laptop/"),
            Some(SignalQuery::Slug("hunter-biden-s-laptop".to_owned()))
        );
        assert_eq!(
            detect_signal_query(
                "https://www.coingecko.com/en/coins/hunter-bidens-laptop?utm_source=test"
            ),
            Some(SignalQuery::Slug("hunter-bidens-laptop".to_owned()))
        );
        assert_eq!(
            detect_signal_query("https://example.test/coins/timba"),
            None
        );
        assert_eq!(
            normalize_token_name("Hunter Biden's Laptop"),
            "hunter bidens laptop"
        );
    }

    #[test]
    fn pair_selection_prefers_liquidity_and_exact_supported_symbol() {
        let mut low = pair();
        low.liquidity.usd = json!(10);
        low.volume.h24 = json!(999);
        let mut high = pair();
        high.liquidity.usd = json!(100);
        high.volume.h24 = json!(1);
        assert_eq!(choose_best_pair(&[low, high.clone()]), Some(high));

        let mut unrelated = pair();
        unrelated.base_token.symbol = "NOPE".to_owned();
        unrelated.liquidity.usd = json!(1_000_000);
        let mut exact = pair();
        exact.base_token.symbol = "glorp".to_owned();
        exact.liquidity.usd = json!(1_000);
        assert_eq!(
            choose_symbol_pair(&[unrelated, exact.clone()], "glorp"),
            Some(exact)
        );
    }

    #[test]
    fn compact_signal_quotes_use_the_requested_period() {
        let signal = signal();
        let quote = format_signal_quote(&signal, Some("1h"));
        assert!(quote.contains("+5.1% 1h"));
        assert!(!quote.contains("+2.3% 24h"));
        let unavailable = format_signal_quote(&signal, Some("7d"));
        assert!(unavailable.contains("N/A 7d"));
    }

    #[test]
    fn signal_captions_use_the_requested_period_when_supplied() {
        let signal = signal();
        let caption = format_signal_caption_for_period(&signal, 1_720_000_000, Some("1h"));
        assert!(caption.contains("<b>$0.0106</b> USD (+5.1% 1h)"));
        let unavailable = format_signal_caption_for_period(&signal, 1_720_000_000, Some("7d"));
        assert!(unavailable.contains("<b>$0.0106</b> USD (N/A 7d)"));
    }

    #[test]
    fn missing_change_uses_candle_history_when_it_covers_the_period() {
        let mut signal = signal();
        signal.pair.price_change.h24 = serde_json::Value::Null;
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_086_400.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let quote = format_signal_quote(&signal, Some("24h"));
        assert!(quote.contains("+25% 24h"), "{quote}");
        let caption = format_signal_caption(&signal, 1_700_086_400);
        assert!(caption.contains("+25% 24h"), "{caption}");
    }

    #[test]
    fn weekly_and_monthly_changes_resolve_from_covering_candle_history() {
        let mut signal = signal();
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_701_987_200.0, 2.0, 2.0, 2.0, 125.0],
            vec![1_702_592_000.0, 3.0, 3.0, 3.0, 130.0],
        ];
        let weekly = format_signal_quote(&signal, Some("7d"));
        assert!(weekly.contains("+4% 7d"), "{weekly}");
        let monthly = format_signal_quote(&signal, Some("30d"));
        assert!(monthly.contains("+30% 30d"), "{monthly}");
        let caption = format_signal_caption_for_period(&signal, 1_702_592_000, Some("7d"));
        assert!(caption.contains("+4% 7d"), "{caption}");
    }

    #[test]
    fn short_candle_history_uses_the_available_span_instead_of_na() {
        let mut signal = signal();
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_086_400.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let weekly = format_signal_quote(&signal, Some("7d"));
        assert!(weekly.contains("+25% 1d"), "{weekly}");
        let monthly = format_signal_quote(&signal, Some("30d"));
        assert!(monthly.contains("+25% 1d"), "{monthly}");
        let year = format_signal_quote(&signal, Some("1y"));
        assert!(year.contains("+25% 1d"), "{year}");
    }

    #[test]
    fn requested_year_labels_the_available_day_span() {
        let mut signal = signal();
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_864_000.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let year = format_signal_quote(&signal, Some("1y"));
        assert!(year.contains("+25% 10d"), "{year}");
        let caption = format_signal_caption_for_period(&signal, 1_700_864_000, Some("1y"));
        assert!(caption.contains("+25% 10d"), "{caption}");
        let three_day = format_signal_quote(&signal, Some("3d"));
        assert!(three_day.contains("+25% 3d"), "{three_day}");
        signal.candles = vec![
            vec![1_700_604_800.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_864_000.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let covered = format_signal_quote(&signal, Some("3d"));
        assert!(covered.contains("+25% 3d"), "{covered}");
    }

    #[test]
    fn near_complete_history_keeps_the_requested_label() {
        let mut signal = signal();
        signal.candles = vec![
            vec![1_700_057_600.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_702_592_000.0, 2.0, 2.0, 2.0, 156.0],
        ];
        let monthly = format_signal_quote(&signal, Some("30d"));
        assert!(monthly.contains("+56% 30d"), "{monthly}");
        let caption = format_signal_caption_for_period(&signal, 1_702_592_000, Some("30d"));
        assert!(caption.contains("+56% 30d"), "{caption}");
        assert_eq!(
            span_period_label(2_534_400, 2_592_000, "30d"),
            Some("30d".to_owned())
        );
        assert_eq!(
            span_period_label(864_000, 31_536_000, "1y"),
            Some("10d".to_owned())
        );
    }

    #[test]
    fn stale_reference_price_carries_forward_to_the_requested_window() {
        let mut signal = signal();
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_864_000.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let weekly = format_signal_quote(&signal, Some("7d"));
        assert!(weekly.contains("+25% 7d"), "{weekly}");
        let caption = format_signal_caption_for_period(&signal, 1_700_864_000, Some("7d"));
        assert!(caption.contains("+25% 7d"), "{caption}");
    }

    #[test]
    fn uninformative_period_window_retries_load_time_history() {
        let mut signal = signal();
        signal.pair.price_change.h24 = serde_json::Value::Null;
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_086_400.0, 2.0, 2.0, 2.0, 125.0],
        ];
        let single = vec![vec![1_700_086_400.0, 2.0, 2.0, 2.0, 125.0]];
        let quote = format_signal_quote_with_candles(&signal, Some("24h"), Some(&single));
        assert!(quote.contains("+25% 24h"), "{quote}");
        assert!(!has_candle_change(&single, 86_400));
        assert!(has_candle_change(&signal.candles, 86_400));
    }

    #[test]
    fn period_change_candles_do_not_replace_ath_or_age() {
        let mut signal = signal();
        signal.pair.pair_created_at = json!(1_700_000_000_000_i64);
        let hour = vec![
            vec![1_719_996_400.0, 0.01, 0.02, 0.01, 0.012],
            vec![1_720_000_000.0, 0.012, 0.013, 0.011, 0.0106],
        ];
        let caption = format_signal_caption_for_period_with_candles(
            &signal,
            1_720_000_000,
            Some("7d"),
            Some(hour.as_slice()),
        );
        assert!(caption.contains("ATH <b>$2.50B"), "{caption}");
        assert!(caption.contains("231d"), "{caption}");
        assert!(caption.contains("-11.7% 1h"), "{caption}");
    }

    #[test]
    fn period_change_is_the_one_the_quote_shows() {
        let mut signal = signal();
        signal.pair.price_change.h1 = json!(-11.7);
        // DexScreener's own change wins for 1h.
        assert_eq!(
            super::signal_period_change(&signal, Some("1h"), None),
            Some(-11.7)
        );
        // Without it, the change comes from the candles.
        signal.pair.price_change.h1 = serde_json::Value::Null;
        let candles = [
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_003_600.0, 2.0, 2.0, 2.0, 125.0],
        ];
        assert_eq!(
            super::signal_period_change(&signal, Some("1h"), Some(&candles)),
            Some(25.0)
        );
        assert_eq!(
            super::signal_period_change(&signal, Some("nope"), None),
            None
        );
    }

    #[test]
    fn unparsed_periods_stay_unavailable() {
        let quote = format_signal_quote(&signal(), Some("nope"));
        assert!(quote.contains("N/A nope"), "{quote}");
    }

    #[test]
    fn available_span_labels_use_years_hours_and_minutes() {
        let mut signal = signal();
        signal.pair.price_change.h1 = serde_json::Value::Null;
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_734_560_000.0, 2.0, 2.0, 2.0, 120.0],
        ];
        let five_year = format_signal_quote(&signal, Some("5y"));
        assert!(five_year.contains("+20% 1y"), "{five_year}");

        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_036_000.0, 2.0, 2.0, 2.0, 110.0],
        ];
        let weekly = format_signal_quote(&signal, Some("7d"));
        assert!(weekly.contains("+10% 10h"), "{weekly}");

        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 100.0],
            vec![1_700_000_300.0, 2.0, 2.0, 2.0, 110.0],
        ];
        let hourly = format_signal_quote(&signal, Some("1h"));
        assert!(hourly.contains("+10% 5min"), "{hourly}");
    }

    #[test]
    fn caption_and_keyboard_preserve_the_observable_card_contract() {
        let signal = signal();
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(caption.contains("Tung Tung"));
        assert!(caption.contains("$TRIPLET"));
        assert!(caption.contains("J8P...pump"));
        assert!(!caption.contains(&format!("<code>{SOL_MINT}</code>")));
        assert!(caption.contains("LP <b>$123.3K</b>"));
        assert!(caption.contains("Supply <b>999.9M</b>"));
        assert!(caption.contains("ATH <b>$2.50B"));
        let keyboard = build_signal_keyboard("abc", &signal.token, &signal.pair);
        assert_eq!(
            keyboard.inline_keyboard[0][1]
                .copy_text
                .as_ref()
                .map(|copy| copy.text.as_str()),
            Some(SOL_MINT)
        );
    }

    #[test]
    fn pump_metadata_adds_progress_socials_and_published_ath() {
        let mut signal = signal();
        signal.socials = BTreeMap::from([
            ("X".to_owned(), "https://x.com/token".to_owned()),
            ("TG".to_owned(), "https://t.me/token".to_owned()),
            ("Web".to_owned(), "https://token.test".to_owned()),
        ]);
        signal.pump = Some(PumpMetadata {
            real_token_reserves: json!(489_800_000_000_000_i64),
            ath_market_cap: json!(51_600),
            ath_market_cap_timestamp: json!(1_710_100_000_000_i64),
            ..PumpMetadata::default()
        });
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(caption.contains("#SOL (Pump @ 38%)"));
        assert!(caption.contains("https://x.com/token"));
        assert!(caption.contains("ATH <b>$51.6K"));
    }

    #[test]
    fn published_ath_age_counts_days_from_its_millisecond_timestamp() {
        let mut signal = signal();
        signal.pump = Some(PumpMetadata {
            ath_market_cap: json!(51_600),
            ath_market_cap_timestamp: json!(1_710_100_000_000_i64),
            ..PumpMetadata::default()
        });
        // 9,900,000 seconds after the ATH.
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(caption.contains(" / 114d)</b>"), "{caption}");
    }

    #[test]
    fn captions_ignore_history_far_from_the_live_price() {
        let mut signal = signal();
        signal.pair.price_usd = json!(1.0);
        signal.pair.market_cap = json!(1_000_000.0);
        signal.candles = vec![
            vec![1.0, 0.9, 1.1, 0.8, 1.0],
            // Consistent in itself, but 2.2 million times the live price.
            vec![2.0, 2_000_000.0, 2_200_000.0, 2_000_000.0, 2_000_000.0],
        ];
        let caption = format_signal_caption(&signal, 1_700_000_000);
        assert!(caption.contains("ATH <b>$1.10M"), "{caption}");
    }

    #[test]
    fn a_zero_supply_is_not_shown() {
        let mut signal = signal();
        signal.supply = Some(0.0);
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(!caption.contains("Supply"), "{caption}");
    }

    #[test]
    fn a_zero_close_is_not_a_price() {
        let candles = [
            vec![0.0, 1.0, 1.0, 1.0, 100.0],
            vec![3_600.0, 1.0, 1.0, 1.0, 110.0],
            vec![7_200.0, 1.0, 1.0, 1.0, 0.0],
        ];
        let (change, span) = super::candle_change_for_span(&candles, 3_600).unwrap_or_default();
        assert!((change - 10.0).abs() < 1e-9, "{change}");
        assert_eq!(span, 3_600);
    }

    #[test]
    fn tiny_changes_read_as_zero_and_half_a_tenth_rounds_up() {
        assert_eq!(super::format_percentage(-0.03), "+0%");
        assert_eq!(super::format_percentage(0.05), "+0.1%");
    }

    #[test]
    fn usable_chart_requires_five_nonflat_candles() {
        let mut signal = signal();
        signal.candles.clear();
        assert!(!has_usable_chart(&signal));
        signal.candles = vec![vec![1.0, 1.0, 1.0, 1.0, 1.0]; 5];
        assert!(!has_usable_chart(&signal));
        signal.candles = [candles(), candles()].concat();
        assert!(has_usable_chart(&signal));
        signal.candles.truncate(5);
        assert!(has_usable_chart(&signal));
    }

    #[test]
    fn chart_candle_validation_rejects_provider_outliers() {
        let valid = [1.0, 0.9, 1.1, 0.8, 1.0];
        assert!(is_usable_chart_candle(&valid, Some(1.0)));

        let outlier = [2.0, 1.0, 2_000_000.0, 0.9, 1.1];
        assert!(!is_usable_chart_candle(&outlier, Some(1.0)));

        let malformed = [3.0, 1.0, 0.8, 0.9, 1.1];
        assert!(!is_usable_chart_candle(&malformed, Some(1.0)));
    }

    #[test]
    fn captions_ignore_extreme_history_when_calculating_ath() {
        let mut signal = signal();
        signal.pair.price_usd = json!(1.0);
        signal.pair.market_cap = json!(1_000_000.0);
        signal.pair.fdv = json!(null);
        signal.candles = vec![
            vec![1.0, 0.9, 1.1, 0.8, 1.0],
            vec![2.0, 1.0, 2_000_000.0, 0.9, 1.1],
        ];
        let caption = format_signal_caption(&signal, 1_700_000_000);
        assert!(caption.contains("ATH <b>$1.10M"), "{caption}");
        assert!(!caption.contains("$2T"), "{caption}");
    }

    #[test]
    fn signal_identity_state_and_pair_boundaries_are_stable() {
        let state = SignalState {
            chart_period: None,
            chat_id: "-1001".to_owned(),
            message_id: 20,
            source_message_id: 19,
            requester_id: "42".to_owned(),
            chain_id: "ethereum".to_owned(),
            network: "eth".to_owned(),
            tag: "ETH".to_owned(),
            address: EVM.to_ascii_uppercase(),
            last_refresh_at: Some(100),
            alternatives: None,
        };
        assert_eq!(state.token().chain_id, "ethereum");
        assert_eq!(signal_state_key("abc123"), "token_signal:abc123");
        let first = stable_signal_id(-1001, 20, 42, 1_720_000_000);
        assert_eq!(first.len(), 12);
        assert_eq!(first, stable_signal_id(-1001, 20, 42, 1_720_000_000));
        assert_ne!(first, stable_signal_id(-1001, 21, 42, 1_720_000_000));

        assert_eq!(choose_best_pair(&[]), None);
        let mut liquid = pair();
        liquid.liquidity.usd = json!("100");
        liquid.volume.h24 = json!(10);
        assert_eq!(pair_rank(&liquid), (100.0, 10.0));
        let mut volume_winner = liquid.clone();
        volume_winner.volume.h24 = json!(11);
        assert_eq!(
            choose_best_pair(&[liquid, volume_winner.clone()]),
            Some(volume_winner)
        );

        let mut ethereum = pair();
        ethereum.chain_id = "ethereum".to_owned();
        ethereum.base_token.address = EVM.to_ascii_uppercase();
        assert_eq!(
            token_from_pair(&ethereum),
            Some(TokenAddress {
                chain_id: "ethereum".to_owned(),
                network: "eth".to_owned(),
                tag: "ETH".to_owned(),
                address: EVM.to_owned(),
            })
        );
        ethereum.base_token.address.clear();
        assert_eq!(token_from_pair(&ethereum), None);
        ethereum.chain_id = "unsupported".to_owned();
        ethereum.base_token.address = "value".to_owned();
        assert_eq!(token_from_pair(&ethereum), None);
        assert_eq!(choose_symbol_pair(&[ethereum], "$unknown"), None);
    }

    #[test]
    fn image_and_social_selection_cover_provider_precedence_and_labels() {
        let mut pair = pair();
        pair.info = PairInfo {
            header: "https://img.test/header.png".to_owned(),
            image_url: "https://img.test/image.png".to_owned(),
            open_graph: "https://img.test/og.png".to_owned(),
            websites: vec![
                PairWebsite {
                    label: String::new(),
                    url: String::new(),
                },
                PairWebsite {
                    label: "Official website with long label".to_owned(),
                    url: "https://pair.test".to_owned(),
                },
                PairWebsite {
                    label: "Docs and more".to_owned(),
                    url: "https://docs.test".to_owned(),
                },
            ],
            socials: vec![
                PairSocial {
                    kind: "twitter".to_owned(),
                    url: "https://x.com/pair".to_owned(),
                },
                PairSocial {
                    kind: "telegram".to_owned(),
                    url: "https://t.me/pair".to_owned(),
                },
                PairSocial {
                    kind: "tiktok".to_owned(),
                    url: "https://tiktok.test/pair".to_owned(),
                },
                PairSocial {
                    kind: "discord".to_owned(),
                    url: "https://discord.test/pair".to_owned(),
                },
                PairSocial {
                    kind: String::new(),
                    url: "https://link.test".to_owned(),
                },
                PairSocial {
                    kind: "VeryLongCommunityName".to_owned(),
                    url: "https://other.test".to_owned(),
                },
                PairSocial {
                    kind: "ignored".to_owned(),
                    url: String::new(),
                },
            ],
        };
        assert_eq!(
            token_image_url(&pair, None).as_deref(),
            Some("https://img.test/header.png")
        );
        pair.info.header.clear();
        assert_eq!(
            token_image_url(&pair, None).as_deref(),
            Some("https://img.test/image.png")
        );
        pair.info.image_url.clear();
        assert_eq!(
            token_image_url(&pair, None).as_deref(),
            Some("https://img.test/og.png")
        );

        let pump = PumpMetadata {
            image_uri: "https://pump.test/image.png".to_owned(),
            twitter: " https://x.com/pump ".to_owned(),
            telegram: "https://t.me/pump".to_owned(),
            website: "https://pump.test".to_owned(),
            ..PumpMetadata::default()
        };
        assert_eq!(
            token_image_url(&pair, Some(&pump)).as_deref(),
            Some("https://pump.test/image.png")
        );
        let socials = token_socials(&pair, Some(&pump));
        assert_eq!(
            socials.get("X").map(String::as_str),
            Some("https://x.com/pump")
        );
        assert_eq!(
            socials.get("TG").map(String::as_str),
            Some("https://t.me/pump")
        );
        assert_eq!(
            socials.get("Web").map(String::as_str),
            Some("https://pump.test")
        );
        assert!(socials.contains_key("Docs and mor"));
        assert!(socials.contains_key("TikTok"));
        assert!(socials.contains_key("Discord"));
        assert!(socials.contains_key("Link"));
        assert!(socials.contains_key("verylongcomm"));
    }

    #[test]
    fn caption_formats_empty_evm_data_and_all_numeric_bands_safely() {
        assert_eq!(format_money(1.2345, true), "$1.234");
        assert_eq!(format_money(0.125, true), "$0.125");
        assert_eq!(format_money(0.000_012_34, true), "$0.00001234");
        assert_eq!(format_money(2_000_000_000.0, false), "$2B");
        assert_eq!(format_money(2_500_000.0, false), "$2.50M");
        assert_eq!(format_money(-1_500.0, false), "$-1.5K");
        assert_eq!(format_money(-999.0, false), "$-999");
        assert_eq!(format_money(0.24, false), "$0.24");
        assert_eq!(format_money(0.005, false), "$0.005");
        assert_eq!(age_text(400 * 86_400), "1y");
        assert_eq!(age_text(2 * 86_400), "2d");
        assert_eq!(age_text(7_200), "2h");
        assert_eq!(age_text(-1), "1m");

        let token = TokenAddress {
            chain_id: "ethereum".to_owned(),
            network: "eth".to_owned(),
            tag: "ETH".to_owned(),
            address: EVM.to_owned(),
        };
        let pair = TokenPair {
            chain_id: "ethereum".to_owned(),
            base_token: PairToken {
                address: EVM.to_owned(),
                ..PairToken::default()
            },
            price_usd: json!(2),
            market_cap: json!(0),
            fdv: json!(900),
            liquidity: PairLiquidity { usd: json!(1_000) },
            price_change: PairPriceChange {
                h1: json!(0.01),
                h24: json!(-3.25),
            },
            pair_created_at: json!(0),
            ..TokenPair::default()
        };
        let signal = TokenSignal {
            token,
            pair,
            candles: Vec::new(),
            supply: Some(0.0),
            token_image_url: None,
            socials: BTreeMap::from([(
                "Custom<&".to_owned(),
                "https://social.test/?a=1&b=2".to_owned(),
            )]),
            pump: Some(PumpMetadata {
                complete: true,
                ..PumpMetadata::default()
            }),
        };
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(caption.contains("<b>Token</b> ($TOKEN)"));
        assert!(caption.contains("#ETH"));
        assert!(caption.contains("MC <b>$900</b>"));
        assert!(!caption.contains("ATH <b>"));
        assert!(caption.contains("etherscan.io"));
        assert!(caption.contains("gmgn.ai/eth"));
        assert!(caption.contains("Custom&lt;&amp;"));
        let keyboard = build_signal_keyboard("fallback", &signal.token, &signal.pair);
        assert_eq!(
            keyboard.inline_keyboard[1][0].url.as_deref(),
            Some("https://www.defined.fi/eth/0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48")
        );
    }

    #[test]
    fn card_actions_are_localized_and_copy_the_exact_address() {
        let signal = signal();
        for (locale, refresh, close) in [
            (Locale::Es, "Actualizar", "Cerrar"),
            (Locale::En, "Refresh", "Close"),
        ] {
            let keyboard =
                super::build_signal_keyboard_localized("id", &signal.token, &signal.pair, locale);
            assert_eq!(keyboard.inline_keyboard[0][0].text, refresh);
            assert_eq!(keyboard.inline_keyboard[1][1].text, close);
            assert_eq!(
                keyboard.inline_keyboard[1][1].callback_data.as_deref(),
                Some("sig:del:id")
            );
            assert_eq!(
                keyboard.inline_keyboard[0][1]
                    .copy_text
                    .as_ref()
                    .map(|copy| copy.text.as_str()),
                Some(SOL_MINT)
            );
        }
    }

    #[test]
    fn callback_copy_covers_every_localized_result() {
        for (key, spanish, english) in [
            ("expired", "Esta tarjeta ya venció", "This card expired"),
            (
                "owner_only",
                "Solo quien pidió la tarjeta o un admin puede hacer eso",
                "Only the requester or an admin can do that",
            ),
            ("deleted", "Tarjeta borrada", "Card deleted"),
            (
                "cooldown",
                "Podés actualizar cada 15s",
                "You can refresh every 15s",
            ),
            (
                "no_data",
                "No encontré datos nuevos",
                "I could not find new data",
            ),
            (
                "refresh_failed",
                "No pude actualizar la tarjeta",
                "I could not refresh the card",
            ),
            ("refreshed", "Tarjeta actualizada", "Card refreshed"),
        ] {
            assert_eq!(callback_text(key, Locale::Es), spanish);
            assert_eq!(callback_text(key, Locale::En), english);
        }
        assert_eq!(callback_text("unknown", Locale::Es), "This card expired");
    }

    #[test]
    fn provider_urls_without_a_marker_or_with_invalid_slugs_are_ignored() {
        for input in [
            "https://coinmarketcap.com/exchanges/binance/",
            "https://coinmarketcap.com/currencies/",
            "https://coinmarketcap.com/currencies/bad.slug/",
            "https://www.coingecko.com/en/coins/emoji%F0%9F%9A%80",
        ] {
            assert_eq!(detect_signal_query(input), None, "{input}");
        }
        assert_eq!(normalize_token_name("Biden-s Laptop"), "bidens laptop");
        assert_eq!(normalize_token_name("s club"), "s club");
    }

    #[test]
    fn market_values_render_price_and_change_or_explicit_gaps() {
        let signal = signal();
        assert_eq!(
            signal_market_values(&signal, None),
            ("0.0106".to_owned(), "+2.3% 24h".to_owned())
        );
        let mut missing = signal;
        missing.pair.price_usd = json!("0");
        missing.candles.clear();
        assert_eq!(
            signal_market_values(&missing, Some("7d")),
            ("N/A".to_owned(), "N/A 7d".to_owned())
        );
        missing.pair.price_change.h24 = json!(0.01);
        assert_eq!(signal_market_values(&missing, None).1, "+0% 24h");
    }

    #[test]
    fn other_evm_chains_derive_upper_case_tags_and_reject_non_evm_addresses() {
        let mut base = pair();
        base.chain_id = "base".to_owned();
        base.base_token.address = EVM.to_ascii_uppercase().replacen("0X", "0x", 1);
        assert_eq!(
            token_from_pair(&base),
            Some(TokenAddress {
                chain_id: "base".to_owned(),
                network: "base".to_owned(),
                tag: "BASE".to_owned(),
                address: EVM.to_owned(),
            })
        );
        base.base_token.address = SOL_MINT.to_owned();
        assert_eq!(token_from_pair(&base), None);
    }

    #[test]
    fn socials_fall_back_to_pair_websites_without_pump_metadata() {
        let mut pair = pair();
        pair.info.websites = vec![
            PairWebsite {
                label: String::new(),
                url: String::new(),
            },
            PairWebsite {
                label: "Home".to_owned(),
                url: "https://home.test".to_owned(),
            },
            PairWebsite {
                label: String::new(),
                url: "https://unlabeled.test".to_owned(),
            },
            PairWebsite {
                label: "Documentation site".to_owned(),
                url: "https://docs.test".to_owned(),
            },
        ];
        let socials = token_socials(&pair, None);
        assert_eq!(
            socials.into_iter().collect::<Vec<_>>(),
            vec![
                ("Documentatio".to_owned(), "https://docs.test".to_owned()),
                ("Web".to_owned(), "https://home.test".to_owned()),
            ]
        );
    }

    #[test]
    fn supply_amounts_use_compact_bands_and_round_up_to_grouped_integers() {
        assert_eq!(trim_decimal("100".to_owned()), "100");
        for (supply, expected) in [
            (2_500_000_000.0, "Supply <b>2.5B</b>"),
            (1_500.0, "Supply <b>1.5K</b>"),
            (999.6, "Supply <b>1,000</b>"),
            (999.0, "Supply <b>999</b>"),
            (42.0, "Supply <b>42</b>"),
        ] {
            let mut signal = signal();
            signal.supply = Some(supply);
            let caption = format_signal_caption(&signal, 1_720_000_000);
            assert!(caption.contains(expected), "{supply}: {caption}");
        }
    }

    #[test]
    fn other_chain_and_pump_fun_cards_use_matching_link_rows() {
        let mut other = signal();
        other.token = TokenAddress {
            chain_id: "base".to_owned(),
            network: "base".to_owned(),
            tag: "BASE".to_owned(),
            address: EVM.to_owned(),
        };
        let caption = format_signal_caption(&other, 1_720_000_000);
        assert!(caption.ends_with(
            "<a href=\"https://dexscreener.com/base/pair1\">Dexscreener</a> | <a href=\"https://x.com/search?f=live&amp;q=%28%24TRIPLET+OR+0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48%29&amp;src=typed_query\">Search X</a>\n"
        ), "{caption}");
        other.pair.pair_address.clear();
        let caption = format_signal_caption(&other, 1_720_000_000);
        assert!(caption.contains(&format!("https://dexscreener.com/base/{EVM}")));

        let mut pump = signal();
        pump.pair.pair_address.clear();
        pump.pair.url = format!("https://pump.fun/coin/{SOL_MINT}");
        let caption = format_signal_caption(&pump, 1_720_000_000);
        assert!(caption.contains(&format!(
            "<a href=\"https://pump.fun/coin/{SOL_MINT}\">Pump.fun</a> | <a href=\"https://solscan.io/token/{SOL_MINT}\">Explorer</a> | <a href=\"https://x.com/search?f=live&amp;q=%28%24TRIPLET+OR+{SOL_MINT}%29&amp;src=typed_query\">Search X</a>"
        )), "{caption}");
        assert!(!caption.contains("GeckoTerminal"));
    }

    #[test]
    fn candle_validation_rejects_short_rows_and_reference_outliers() {
        assert!(!is_usable_chart_candle(&[1.0, 1.0, 1.0, 1.0], None));
        assert!(!is_usable_chart_candle(
            &[f64::NAN, 1.0, 1.0, 1.0, 1.0],
            None
        ));
        let candle = [1.0, 10.0, 10.0, 10.0, 10.0];
        assert!(is_usable_chart_candle(&candle, Some(1.0)));
        assert!(!is_usable_chart_candle(&candle, Some(0.000_001)));
        assert!(!is_usable_chart_candle(&candle, Some(1e12)));
    }

    #[test]
    fn published_ath_without_any_current_value_reports_a_flat_drawdown() {
        let mut signal = signal();
        signal.pair.price_usd = serde_json::Value::Null;
        signal.pair.market_cap = serde_json::Value::Null;
        signal.pair.fdv = serde_json::Value::Null;
        signal.pump = Some(PumpMetadata {
            ath_market_cap: json!(50_000),
            complete: true,
            ..PumpMetadata::default()
        });
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(caption.contains("ATH <b>$50K (+0%)</b>"), "{caption}");
    }

    #[test]
    fn negative_grouping_and_candle_ages_are_rendered() {
        assert_eq!(super::grouped_integer(-1_234_567.4), "-1,234,567");
        let mut signal = signal();
        signal.pair.pair_created_at = serde_json::Value::Null;
        signal.candles = vec![
            vec![1_700_000_000.0, 1.0, 1.0, 1.0, 1.0],
            vec![1_700_086_400.0, 1.0, 1.0, 1.0, 1.0],
        ];
        let caption = format_signal_caption(&signal, 1_700_000_000 + 3 * 86_400);
        assert!(caption.contains("#SOL, 3d\n"), "{caption}");
    }

    #[test]
    fn chart_candles_must_be_consistent_and_near_the_live_price() {
        let usable = super::is_usable_chart_candle;
        assert!(usable(&[1.0, 10.0, 12.0, 9.0, 11.0], Some(10.0)));
        for candle in [
            [1.0, 10.0, 9.0, 12.0, 11.0],
            [1.0, 8.0, 12.0, 9.0, 11.0],
            [1.0, 13.0, 12.0, 9.0, 11.0],
            [1.0, 10.0, 12.0, 9.0, 8.0],
            [1.0, 10.0, 12.0, 9.0, 13.0],
            [1.0, 0.0, 12.0, 9.0, 11.0],
            [1.0, f64::NAN, 12.0, 9.0, 11.0],
            [f64::NAN, 10.0, 12.0, 9.0, 11.0],
        ] {
            assert!(!usable(&candle, None));
        }
        assert!(!usable(&[1.0, 10.0, 12.0, 9.0], None));
        // Far from the live price in either direction.
        assert!(!usable(&[1.0, 10.0, 12.0, 9.0, 11.0], Some(0.000_001)));
        assert!(!usable(&[1.0, 10.0, 12.0, 9.0, 11.0], Some(100_000_000.0)));
        // An unusable live price is ignored.
        assert!(usable(&[1.0, 10.0, 12.0, 9.0, 11.0], Some(0.0)));
        assert!(usable(&[1.0, 10.0, 12.0, 9.0, 11.0], Some(f64::NAN)));
    }

    proptest::proptest! {
        #[test]
        fn usable_candles_keep_open_and_close_inside_the_range(
            values in proptest::array::uniform4(-10.0_f64..1_000.0),
            reference in proptest::option::of(-10.0_f64..1_000.0),
        ) {
            let candle = [0.0, values[0], values[1], values[2], values[3]];
            if super::is_usable_chart_candle(&candle, reference) {
                let [open, high, low, close] = values;
                proptest::prop_assert!(low > 0.0 && low <= high);
                proptest::prop_assert!((low..=high).contains(&open));
                proptest::prop_assert!((low..=high).contains(&close));
            }
        }
    }

    #[test]
    fn token_queries_reject_spaces_and_overlong_slugs() {
        assert_eq!(detect_signal_query("two words"), None);
        assert_eq!(detect_signal_query("   "), None);
        let slug = |length: usize| {
            detect_signal_query(&format!(
                "https://coinmarketcap.com/currencies/{}/",
                "a".repeat(length)
            ))
        };
        assert_eq!(slug(128), Some(SignalQuery::Slug("a".repeat(128))));
        assert_eq!(slug(129), None);
    }

    #[test]
    fn uninformative_extra_and_load_time_history_leave_the_change_unavailable() {
        let mut signal = signal();
        signal.pair.price_change.h24 = serde_json::Value::Null;
        let single = vec![vec![1_700_086_400.0, 2.0, 2.0, 2.0, 125.0]];
        signal.candles.clear();
        let quote = format_signal_quote_with_candles(&signal, Some("24h"), Some(&single));
        assert!(quote.contains("N/A 24h"), "{quote}");
        signal.candles.clone_from(&single);
        let quote = format_signal_quote_with_candles(&signal, Some("24h"), Some(&single));
        assert!(quote.contains("N/A 24h"), "{quote}");
    }

    #[test]
    fn infinite_prices_render_as_unavailable() {
        let mut signal = signal();
        signal.pair.price_usd = json!("inf");
        assert_eq!(signal_market_values(&signal, None).0, "N/A");
    }

    #[test]
    fn pairs_without_a_chain_are_not_tokens() {
        let mut pair = pair();
        pair.chain_id = String::new();
        pair.base_token.address = EVM.to_owned();
        assert_eq!(token_from_pair(&pair), None);
    }

    #[test]
    fn blank_pump_images_and_socials_fall_back_to_the_pair() {
        let mut pair = pair();
        pair.info.image_url = "https://example.test/pair.png".to_owned();
        let pump = PumpMetadata {
            twitter: "  ".to_owned(),
            ..PumpMetadata::default()
        };
        assert_eq!(
            token_image_url(&pair, Some(&pump)).as_deref(),
            Some("https://example.test/pair.png")
        );
        assert!(!token_socials(&pair, Some(&pump)).contains_key("X"));
        let socials = BTreeMap::from([("Other".to_owned(), String::new())]);
        assert_eq!(
            super::social_rows(&socials),
            super::social_rows(&BTreeMap::new())
        );
    }

    #[test]
    fn candles_whose_ratio_to_the_live_price_overflows_are_rejected() {
        let usable = super::is_usable_chart_candle;
        assert!(!usable(&[1.0, 1e10, 1e10, 1e9, 1e10], Some(1e-320)));
        assert!(!usable(
            &[1.0, 1.5e-320, 2e-320, 1e-320, 1.5e-320],
            Some(1e10)
        ));
    }

    #[test]
    fn captions_fall_back_to_fdv_and_price_history_and_show_partial_trades() {
        let mut signal = signal();
        signal.pair.market_cap = json!(null);
        signal.pair.fdv = json!(5_000_000);
        signal.pair.txns.h1.buys = json!(null);
        signal.pair.txns.h1.sells = json!(4);
        let caption = format_signal_caption_for_period(&signal, 1_720_000_000, Some("1h"));
        assert!(caption.contains("MC <b>$5M</b>"), "{caption}");
        assert!(caption.contains("1h: 🟩"), "{caption}");
        signal.pair.txns.h1.sells = json!(null);
        let caption = format_signal_caption_for_period(&signal, 1_720_000_000, Some("1h"));
        assert!(!caption.contains("1h: 🟩"), "{caption}");
        // Without a market cap, the ATH is the highest candle price itself.
        signal.pair.fdv = json!(null);
        let caption = format_signal_caption(&signal, 1_720_000_000);
        assert!(!caption.contains("MC <b>"), "{caption}");
        assert!(caption.contains("ATH <b>$2.5 ("), "{caption}");
    }

    #[test]
    fn candle_limits_accept_values_exactly_on_the_bounds() {
        let usable = super::is_usable_chart_candle;
        // The high/low cap also applies without a live price.
        assert!(usable(&[1.0, 1.0, 1_000_000.0, 1.0, 1.0], None));
        assert!(!usable(&[1.0, 1.0, 1_000_001.0, 1.0, 1.0], None));
        // A candle exactly a million times the live price, either way, still counts.
        assert!(usable(&[1.0, 1e6, 1e6, 1e6, 1e6], Some(1.0)));
        assert!(usable(&[1.0, 1.0, 1.0, 1.0, 1.0], Some(1e6)));
        // A range of exactly one epsilon is still a flat chart.
        let mut signal = signal();
        signal.candles = vec![vec![1.0, 1.0, 1.0 + f64::EPSILON, 1.0, 1.0]; 5];
        assert!(!has_usable_chart(&signal));
    }

    #[test]
    fn drawdown_is_measured_against_the_market_cap_when_there_is_one() {
        let mut signal = signal();
        signal.pair.price_usd = json!("1");
        signal.pair.market_cap = json!(1_000_000);
        signal.candles = vec![vec![1_700_000_000.0, 1.0, 2.0, 1.0, 1.0]; 3];
        let caption = format_signal_caption(&signal, 1_700_086_400);
        assert!(caption.contains("ATH <b>$2M ("), "{caption}");
        assert!(caption.contains("-50%"), "{caption}");
        // Without a market cap, the price itself is measured against the ATH price.
        signal.pair.market_cap = json!(null);
        let caption = format_signal_caption(&signal, 1_700_086_400);
        assert!(caption.contains("ATH <b>$2 (-50%"), "{caption}");
    }

    #[test]
    fn a_zero_price_does_not_turn_the_ath_into_infinity() {
        let mut signal = signal();
        signal.pair.price_usd = json!("0");
        signal.pair.market_cap = json!(1_000_000);
        signal.candles = vec![vec![1_700_000_000.0, 1.0, 2.0, 1.0, 1.0]; 3];
        let caption = format_signal_caption(&signal, 1_700_086_400);
        assert!(!caption.to_lowercase().contains("inf"), "{caption}");
        assert!(caption.contains("ATH <b>$2 ("), "{caption}");
    }

    #[test]
    fn hourly_trades_show_exact_counts_and_n_a_for_a_missing_side() {
        let mut signal = signal();
        let caption = format_signal_caption_for_period(&signal, 1_720_000_000, Some("1h"));
        assert!(caption.contains("1h: 🟩 122 🟥 148"), "{caption}");
        signal.pair.txns.h1.buys = json!(null);
        signal.pair.txns.h1.sells = json!(4);
        let caption = format_signal_caption_for_period(&signal, 1_720_000_000, Some("1h"));
        assert!(caption.contains("1h: 🟩 N/A 🟥 4"), "{caption}");
    }

    #[test]
    fn pair_socials_use_the_short_labels_and_do_not_repeat_pump_links() {
        let mut pair = pair();
        pair.info.socials = vec![
            PairSocial {
                kind: "twitter".to_owned(),
                url: "https://x.com/pair".to_owned(),
            },
            PairSocial {
                kind: "telegram".to_owned(),
                url: "https://t.me/pair".to_owned(),
            },
        ];
        let labels = |socials: BTreeMap<String, String>| socials.into_keys().collect::<Vec<_>>();
        assert_eq!(labels(token_socials(&pair, None)), vec!["TG", "X"]);
        let pump = PumpMetadata {
            twitter: "https://x.com/pump".to_owned(),
            telegram: "https://t.me/pump".to_owned(),
            ..PumpMetadata::default()
        };
        let socials = token_socials(&pair, Some(&pump));
        assert_eq!(
            socials.iter().collect::<Vec<_>>(),
            vec![
                (&"TG".to_owned(), &"https://t.me/pump".to_owned()),
                (&"X".to_owned(), &"https://x.com/pump".to_owned()),
            ]
        );
    }

    #[test]
    fn chart_candles_reject_zero_and_negative_prices_without_a_reference() {
        let usable = super::is_usable_chart_candle;
        assert!(!usable(&[1.0, 0.0, 0.0, 0.0, 0.0], None));
        assert!(!usable(&[1.0, -1.0, -1.0, -1.0, -1.0], None));
        assert!(!usable(&[1.0, -2.0, -1.0, -3.0, -2.0], None));
        assert!(usable(&[1.0, 1.0, 1.0, 1.0, 1.0], None));
    }

    #[test]
    fn a_url_followed_by_words_is_not_a_token_query() {
        assert_eq!(
            detect_signal_query("https://coinmarketcap.com/currencies/bitcoin/ is cool"),
            None
        );
        assert_eq!(
            detect_signal_query("https://coinmarketcap.com/currencies/bitcoin/"),
            Some(SignalQuery::Slug("bitcoin".to_owned()))
        );
    }
}
