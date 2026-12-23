//! Typed CriptoYa dollar-market adapter with Python-compatible Redis caches.

use std::thread;
use std::time::Duration;

use bot_core::cache_policy::{CacheDecision, evaluate_cache, request_cache_history_key};
use bot_core::dollar::{CurrencyBands, DollarRate, render_dollar_rates, uses_daily_baselines};
use bot_core::locale::Locale;
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::sync::OnceLock;

use crate::dollar_history::{
    baseline_day, daily_history_for_reply, daily_source, own_closes_for_reply, own_source,
    record_own_closes,
};
use crate::redis_json_cache::{RedisJsonCache, RedisJsonCacheError};
use crate::request_cache::{
    JsonHttpResponse, RequestCache, load_cached_json, python_request_cache_key,
};

const DOLLAR_URL: &str = "https://criptoya.com/api/dolar";
const DOLLAR_REQUEST_ARGUMENTS: &str = concat!(
    "{\"api_url\": \"https://criptoya.com/api/dolar\", ",
    "\"headers\": null, \"parameters\": null}"
);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const HISTORY_REQUEST_TIMEOUT: Duration = Duration::from_secs(20);
const REQUEST_TTL_SECONDS: i64 = 300;
const HISTORY_TTL_SECONDS: i64 = 3 * 24 * 60 * 60;
const FORMATTED_TTL_SECONDS: i64 = 300;
const FORMATTED_STALE_GRACE_SECONDS: i64 = 30 * 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status_code: u16,
    pub body: String,
}

pub use crate::http_client::TransportFailureKind;
use crate::http_client::classify_error;

pub trait DollarTransport {
    fn get(&self) -> Result<HttpResponse, TransportFailureKind>;

    /// Every daily close ArgentinaDatos has, for periods past the hourly
    /// snapshots.
    fn get_daily_history(&self) -> Result<HttpResponse, TransportFailureKind>;

    fn before_retry(&self) {}
}

pub trait DollarCache: RequestCache {
    fn set_if_absent(
        &mut self,
        key: &str,
        value: &str,
        ttl_seconds: i64,
    ) -> Result<bool, Self::Error>;
}

impl DollarCache for RedisJsonCache {
    fn set_if_absent(
        &mut self,
        key: &str,
        value: &str,
        ttl_seconds: i64,
    ) -> Result<bool, RedisJsonCacheError> {
        RedisJsonCache::set_if_absent(self, key, value, ttl_seconds)
    }
}

pub struct ReqwestDollarTransport {
    client: Client,
    dollar_url: String,
    history_url: String,
}

impl ReqwestDollarTransport {
    pub fn new() -> Result<Self, TransportFailureKind> {
        static CLIENT: OnceLock<Client> = OnceLock::new();
        crate::http_client::shared_client(&CLIENT, || {
            Client::builder().timeout(REQUEST_TIMEOUT).build()
        })
        .map(|client| Self {
            client,
            dollar_url: DOLLAR_URL.to_owned(),
            history_url: crate::dollar_history::HISTORY_URL.to_owned(),
        })
        .map_err(|_| TransportFailureKind::Request)
    }

    #[cfg(test)]
    fn with_url(dollar_url: &str) -> Result<Self, TransportFailureKind> {
        Self::new().map(|mut transport| {
            transport.dollar_url = dollar_url.to_owned();
            transport.history_url = dollar_url.to_owned();
            transport
        })
    }

    fn get_url(&self, url: &str, timeout: Duration) -> Result<HttpResponse, TransportFailureKind> {
        let response = self
            .client
            .get(url)
            .timeout(timeout)
            .send()
            .map_err(classify_error)?;
        let status_code = response.status().as_u16();
        response
            .text()
            .map(|body| HttpResponse { status_code, body })
            .map_err(classify_error)
    }
}

impl DollarTransport for ReqwestDollarTransport {
    fn get(&self) -> Result<HttpResponse, TransportFailureKind> {
        self.get_url(&self.dollar_url, REQUEST_TIMEOUT)
    }

    fn get_daily_history(&self) -> Result<HttpResponse, TransportFailureKind> {
        // About 3 MB, 200 KB gzipped: it gets more time than a quote.
        self.get_url(&self.history_url, HISTORY_REQUEST_TIMEOUT)
    }

    fn before_retry(&self) {
        thread::sleep(Duration::from_millis(500));
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DollarMarketLoad {
    pub text: Option<String>,
    pub diagnostics: Vec<String>,
}

/// Refresh the raw dollar response and persist the same hourly snapshot used
/// by the Python cache service. Provider failures remain diagnostic-only so
/// the other independent market refreshes can still run.
pub fn refresh_dollar_snapshot<T: DollarTransport, C: DollarCache>(
    transport: &T,
    cache: &mut C,
    now_unix: i64,
) -> Vec<String> {
    let load = load_cached_json(
        cache,
        &request_key(),
        REQUEST_TTL_SECONDS,
        now_unix,
        "CriptoYa dollar refresh",
        || {
            transport
                .get()
                .map(|response| JsonHttpResponse {
                    status_code: response.status_code,
                    body: response.body,
                })
                .map_err(|error| format!("transport {error:?}"))
        },
        || transport.before_retry(),
    );
    let mut diagnostics = load.diagnostics;
    if let Some(current) = &load.data {
        // Every run overwrites today's close, so the day keeps its last one.
        let closes = parse_rates(current, None, 24)
            .into_iter()
            .filter_map(|rate| Some((own_source(rate.name)?, rate.price)))
            .collect::<Vec<_>>();
        // A cached copy is dated by when CriptoYa sent it, so a price from
        // before midnight never becomes the next day's close.
        let priced_at = load.fetched_at.unwrap_or(now_unix);
        record_own_closes(cache, &closes, priced_at, now_unix, &mut diagnostics);
    }
    if let (true, Some(current)) = (load.refreshed, load.data) {
        let hourly_value = json!({"timestamp": now_unix, "data": current}).to_string();
        let current_history_key = request_cache_history_key(&hour_key(now_unix), request_hash());
        if let Err(error) =
            cache.set_if_absent(&current_history_key, &hourly_value, HISTORY_TTL_SECONDS)
        {
            diagnostics.push(format!(
                "could not write dollar history key {current_history_key}: {error}"
            ));
        }
    }
    // Long `/dolar` periods read this copy and never wait on ArgentinaDatos.
    crate::dollar_history::refresh_daily_history(transport, cache, now_unix, &mut diagnostics);
    diagnostics
}

fn request_hash() -> &'static str {
    "e566a0454c06bb8e67fb679a5d285cecc3edac67b888df87021dcfa94971b49b"
}

fn request_key() -> String {
    python_request_cache_key(DOLLAR_REQUEST_ARGUMENTS)
}

fn div_floor(value: i64, divisor: i64) -> i64 {
    let quotient = value / divisor;
    let remainder = value % divisor;
    if remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

fn civil_date(days_since_epoch: i64) -> (i64, i64, i64) {
    let days = days_since_epoch + 719_468;
    let era = div_floor(days, 146_097);
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    (year, month, day)
}

pub(crate) fn hour_key(timestamp: i64) -> String {
    let hours = div_floor(timestamp, 3_600);
    let hour = hours.rem_euclid(24);
    let (year, month, day) = civil_date(div_floor(timestamp, 86_400));
    format!("{year:04}-{month:02}-{day:02}-{hour:02}")
}

fn cached_value<C: RequestCache>(
    cache: &mut C,
    key: &str,
    diagnostics: &mut Vec<String>,
) -> Option<Value> {
    match cache.get(key) {
        Ok(Some(raw)) => match serde_json::from_str(&raw) {
            Ok(value) => Some(value),
            Err(error) => {
                diagnostics.push(format!("invalid dollar cache key {key}: {error}"));
                None
            }
        },
        Ok(None) => None,
        Err(error) => {
            diagnostics.push(format!("could not read dollar cache key {key}: {error}"));
            None
        }
    }
}

fn number(value: Option<&Value>) -> Option<f64> {
    let value = match value? {
        Value::Number(value) => value.as_f64(),
        Value::String(value) => value.parse().ok(),
        _ => None,
    }?;
    value.is_finite().then_some(value)
}

fn path_number(value: &Value, path: &[&str]) -> Option<f64> {
    let mut current = value;
    for segment in path {
        current = current.get(*segment)?;
    }
    number(Some(current))
}

/// The change since the bot's own hourly snapshot from `hours_ago` hours ago.
/// CriptoYa's `variation` has its own window (often since the previous close),
/// so it only fills in for the 24h view when no snapshot exists.
fn change(current: f64, daily: Option<f64>, history: Option<f64>, hours_ago: i64) -> Option<f64> {
    history
        .filter(|historical| *historical != 0.0)
        .map(|historical| ((current - historical) / historical) * 100.0)
        .or(daily.filter(|_| hours_ago == 24))
}

fn parse_rates(current: &Value, history: Option<&Value>, hours_ago: i64) -> Vec<DollarRate> {
    const SPECS: [(&str, &[&str], &[&str]); 9] = [
        (
            "Mayorista",
            &["mayorista", "price"],
            &["mayorista", "variation"],
        ),
        ("Oficial", &["oficial", "price"], &["oficial", "variation"]),
        ("Tarjeta", &["tarjeta", "price"], &["tarjeta", "variation"]),
        (
            "MEP",
            &["mep", "al30", "ci", "price"],
            &["mep", "al30", "ci", "variation"],
        ),
        (
            "CCL",
            &["ccl", "al30", "ci", "price"],
            &["ccl", "al30", "ci", "variation"],
        ),
        ("Blue", &["blue", "ask"], &["blue", "variation"]),
        (
            "Bitcoin",
            &["cripto", "ccb", "ask"],
            &["cripto", "ccb", "variation"],
        ),
        (
            "USDC",
            &["cripto", "usdc", "ask"],
            &["cripto", "usdc", "variation"],
        ),
        (
            "USDT",
            &["cripto", "usdt", "ask"],
            &["cripto", "usdt", "variation"],
        ),
    ];
    SPECS
        .iter()
        .filter_map(|(name, price_path, variation_path)| {
            let price = path_number(current, price_path)?;
            Some(DollarRate {
                name,
                price,
                change: change(
                    price,
                    path_number(current, variation_path),
                    history.and_then(|history| path_number(history, price_path)),
                    hours_ago,
                ),
            })
        })
        .collect()
}

fn unwrap_data(value: &Value) -> &Value {
    value.get("data").unwrap_or(value)
}

pub(crate) fn tcrm_history<C: RequestCache>(
    cache: &mut C,
    timestamp: i64,
    diagnostics: &mut Vec<String>,
) -> Option<f64> {
    let key = request_cache_history_key(&hour_key(timestamp), crate::bcra::TCRM_100_KEY);
    let value = cached_value(cache, &key, diagnostics)?;
    let recorded_at = value.get("timestamp")?.as_i64()?;
    // Old BCRA keys used local time. Their payload timestamp identifies them.
    if recorded_at.div_euclid(3_600) != timestamp.div_euclid(3_600) {
        return None;
    }
    number(value.get("data")).filter(|value| *value > 0.0)
}

fn tcrm<C: DollarCache>(
    cache: &mut C,
    references: Option<&crate::bcra::DollarReferencesLoad>,
    long_baseline: Option<f64>,
    hours_ago: i64,
    now_unix: i64,
    diagnostics: &mut Vec<String>,
) -> Option<DollarRate> {
    let allow_cached = !references.is_some_and(|value| value.tcrm_100_rejected);
    let current = references
        .and_then(|value| value.tcrm_100)
        .or_else(|| {
            allow_cached
                .then(|| cached_value(cache, crate::bcra::TCRM_100_KEY, diagnostics))
                .flatten()
                .as_ref()
                .and_then(|value| number(value.get("data")))
        })
        .filter(|value| value.is_finite() && *value > 0.0)?;
    let daily_history = references.and_then(|value| value.tcrm_100_previous_day);
    let historical = tcrm_history(
        cache,
        now_unix.saturating_sub(hours_ago.saturating_mul(3_600)),
        diagnostics,
    )
    .or(daily_history.filter(|value| hours_ago == 24 && value.is_finite() && *value > 0.0))
    .or(long_baseline
        .filter(|value| uses_daily_baselines(hours_ago) && value.is_finite() && *value > 0.0));
    let change = historical
        .map(|value| ((current / value) - 1.0) * 100.0)
        .filter(|value| value.is_finite());
    if change.is_none() {
        diagnostics.push(format!("TCRM 100 has no valid {hours_ago}h comparison"));
    }
    Some(DollarRate {
        name: "TCRM 100",
        price: current,
        change,
    })
}

fn currency_bands<C: DollarCache>(
    cache: &mut C,
    now_unix: i64,
    diagnostics: &mut Vec<String>,
) -> Option<CurrencyBands> {
    let cached = cached_value(cache, "bcra_currency_band_limits", diagnostics)?;
    let data = unwrap_data(&cached);
    if !crate::bcra::current_band_date(data, now_unix) {
        return None;
    }
    Some(CurrencyBands {
        lower: number(data.get("lower"))?,
        upper: number(data.get("upper"))?,
        lower_change: number(data.get("lower_change_pct")),
        upper_change: number(data.get("upper_change_pct")),
    })
}

/// The bands with their change over the period shown. BCRA moves them once
/// a day, so 24h keeps the day change, longer periods compare with the
/// limits on the period's first day, and shorter ones show no change.
fn period_bands(
    bands: CurrencyBands,
    hours_ago: i64,
    baselines: Option<&crate::bcra::DollarBaselines>,
) -> CurrencyBands {
    if hours_ago == 24 {
        return bands;
    }
    let past = |pick: fn(&crate::bcra::DollarBaselines) -> Option<f64>| {
        baselines
            .and_then(pick)
            .filter(|_| uses_daily_baselines(hours_ago))
    };
    CurrencyBands {
        lower_change: change(bands.lower, None, past(|value| value.lower_band), hours_ago),
        upper_change: change(bands.upper, None, past(|value| value.upper_band), hours_ago),
        ..bands
    }
}

fn formatted_snapshot<C: DollarCache>(
    cache: &mut C,
    hours_ago: i64,
    now_unix: i64,
    locale: Locale,
    diagnostics: &mut Vec<String>,
) -> Option<String> {
    let language = match locale {
        Locale::Es => "es",
        Locale::En => "en",
    };
    let key = format!("market:dolar:formatted:v4:{language}:{hours_ago}");
    let cached = cached_value(cache, &key, diagnostics)?;
    let timestamp = cached.get("timestamp").and_then(Value::as_i64)?;
    if matches!(
        evaluate_cache(
            Some(timestamp),
            now_unix,
            FORMATTED_TTL_SECONDS,
            FORMATTED_STALE_GRACE_SECONDS,
        ),
        CacheDecision::Fresh | CacheDecision::ServeStale
    ) {
        cached
            .get("value")
            .and_then(Value::as_str)
            .map(str::to_owned)
    } else {
        None
    }
}

fn store_formatted<C: DollarCache>(
    cache: &mut C,
    hours_ago: i64,
    now_unix: i64,
    text: &str,
    locale: Locale,
    diagnostics: &mut Vec<String>,
) {
    let language = match locale {
        Locale::Es => "es",
        Locale::En => "en",
    };
    let key = format!("market:dolar:formatted:v4:{language}:{hours_ago}");
    let value = json!({"timestamp": now_unix, "value": text}).to_string();
    if let Err(error) = cache.set(
        &key,
        &value,
        FORMATTED_TTL_SECONDS + FORMATTED_STALE_GRACE_SECONDS,
    ) {
        diagnostics.push(format!(
            "could not write formatted dollar cache key {key}: {error}"
        ));
    }
}

#[must_use]
pub fn load_dollar_market<T: DollarTransport, C: DollarCache>(
    transport: &T,
    cache: &mut C,
    hours_ago: i64,
    locale: Locale,
    now_unix: i64,
) -> DollarMarketLoad {
    load_dollar_market_with_references(transport, cache, hours_ago, locale, now_unix, None)
}

/// Render fresh BCRA references directly so cache outages cannot discard them.
#[must_use]
pub fn load_dollar_market_with_references<T: DollarTransport, C: DollarCache>(
    transport: &T,
    cache: &mut C,
    hours_ago: i64,
    locale: Locale,
    now_unix: i64,
    references: Option<&crate::bcra::DollarReferencesLoad>,
) -> DollarMarketLoad {
    load_dollar_market_with_history(
        transport, cache, hours_ago, locale, now_unix, references, None,
    )
}

/// Fills the changes the hourly snapshots cannot give, for periods longer
/// than a day: ArgentinaDatos closes first, then the bot's own closes for
/// Bitcoin and USDC, then BCRA's wholesale rate.
fn fill_daily_changes<T: DollarTransport, C: DollarCache>(
    transport: &T,
    cache: &mut C,
    rates: &mut [DollarRate],
    hours_ago: i64,
    now_unix: i64,
    baselines: Option<&crate::bcra::DollarBaselines>,
    diagnostics: &mut Vec<String>,
) {
    // Read only when a row needs it, and at most once.
    let mut history = None;
    let mut own = None;
    let day = baseline_day(now_unix, hours_ago);
    for rate in rates.iter_mut().filter(|rate| rate.change.is_none()) {
        let baseline = daily_source(rate.name)
            .and_then(|source| {
                history
                    .get_or_insert_with(|| {
                        daily_history_for_reply(transport, cache, now_unix, diagnostics)
                    })
                    .as_ref()?
                    .close(source, day)
            })
            .or_else(|| {
                own_source(rate.name).and_then(|source| {
                    own.get_or_insert_with(|| own_closes_for_reply(cache, diagnostics))
                        .as_ref()?
                        .close(source, day)
                })
            })
            .or_else(|| {
                (rate.name == "Mayorista")
                    .then(|| baselines.and_then(|baselines| baselines.wholesale))
                    .flatten()
            });
        rate.change = change(rate.price, None, baseline, hours_ago);
    }
}

/// Like [`load_dollar_market_with_references`], with BCRA values from the
/// start of a long period, for the rows ArgentinaDatos does not cover.
#[must_use]
pub fn load_dollar_market_with_history<T: DollarTransport, C: DollarCache>(
    transport: &T,
    cache: &mut C,
    hours_ago: i64,
    locale: Locale,
    now_unix: i64,
    references: Option<&crate::bcra::DollarReferencesLoad>,
    baselines: Option<&crate::bcra::DollarBaselines>,
) -> DollarMarketLoad {
    let mut diagnostics = Vec::new();
    if let Some(text) = formatted_snapshot(cache, hours_ago, now_unix, locale, &mut diagnostics) {
        return DollarMarketLoad {
            text: Some(text),
            diagnostics,
        };
    }
    let history_key = request_cache_history_key(
        &hour_key(now_unix.saturating_sub(hours_ago.saturating_mul(3_600))),
        request_hash(),
    );
    let history = cached_value(cache, &history_key, &mut diagnostics);
    let load = load_cached_json(
        cache,
        &request_key(),
        REQUEST_TTL_SECONDS,
        now_unix,
        "CriptoYa dollar request",
        || {
            transport
                .get()
                .map(|response| JsonHttpResponse {
                    status_code: response.status_code,
                    body: response.body,
                })
                .map_err(|error| format!("transport {error:?}"))
        },
        || transport.before_retry(),
    );
    diagnostics.extend(load.diagnostics);
    let refreshed = load.refreshed;
    if refreshed && let Some(current) = &load.data {
        let hourly_value = json!({"timestamp": now_unix, "data": current}).to_string();
        let current_history_key = request_cache_history_key(&hour_key(now_unix), request_hash());
        if let Err(error) =
            cache.set_if_absent(&current_history_key, &hourly_value, HISTORY_TTL_SECONDS)
        {
            diagnostics.push(format!(
                "could not write dollar history key {current_history_key}: {error}"
            ));
        }
    }
    let mut rates = load
        .data
        .as_ref()
        .map(|current| parse_rates(current, history.as_ref().map(unwrap_data), hours_ago))
        .unwrap_or_default();
    if uses_daily_baselines(hours_ago) {
        fill_daily_changes(
            transport,
            cache,
            &mut rates,
            hours_ago,
            now_unix,
            baselines,
            &mut diagnostics,
        );
    }
    let has_dollar_quotes = !rates.is_empty();
    if let Some(tcrm) = tcrm(
        cache,
        references,
        baselines.and_then(|value| value.tcrm_100),
        hours_ago,
        now_unix,
        &mut diagnostics,
    ) {
        rates.push(tcrm);
    }
    let bands = references
        .and_then(|value| value.bands.as_ref())
        .map(|bands| CurrencyBands {
            lower: bands.lower,
            upper: bands.upper,
            lower_change: bands.lower_change,
            upper_change: bands.upper_change,
        })
        .or_else(|| currency_bands(cache, now_unix, &mut diagnostics))
        .map(|bands| period_bands(bands, hours_ago, baselines));
    let text = render_dollar_rates(&rates, bands.as_ref(), hours_ago, locale);
    if let Some(text) = &text
        && has_dollar_quotes
    {
        store_formatted(cache, hours_ago, now_unix, text, locale, &mut diagnostics);
    }
    DollarMarketLoad { text, diagnostics }
}

#[cfg(test)]
mod tests {
    type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use super::{
        DollarCache, DollarTransport, HISTORY_TTL_SECONDS, HttpResponse, ReqwestDollarTransport,
        TransportFailureKind, currency_bands, hour_key, load_dollar_market,
        refresh_dollar_snapshot, request_hash, request_key,
    };
    use crate::request_cache::RequestCache;
    use bot_core::locale::Locale;

    #[derive(Default)]
    struct Cache {
        values: HashMap<String, String>,
        writes: Vec<(String, String, i64, bool)>,
        fail_get: bool,
        fail_set: bool,
        fail_set_if_absent: bool,
    }

    impl RequestCache for Cache {
        type Error = &'static str;

        fn get(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
            if self.fail_get {
                Err("synthetic cache read failure")
            } else {
                Ok(self.values.get(key).cloned())
            }
        }

        fn set(&mut self, key: &str, value: &str, ttl_seconds: i64) -> Result<(), Self::Error> {
            if self.fail_set {
                return Err("synthetic cache write failure");
            }
            self.values.insert(key.to_owned(), value.to_owned());
            self.writes
                .push((key.to_owned(), value.to_owned(), ttl_seconds, false));
            Ok(())
        }

        fn take(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
            if self.fail_get {
                Err("synthetic cache read failure")
            } else {
                Ok(self.values.remove(key))
            }
        }

        fn claim(
            &mut self,
            key: &str,
            value: &str,
            _ttl_seconds: i64,
        ) -> Result<bool, Self::Error> {
            if self.fail_set {
                return Err("synthetic cache write failure");
            }
            if self.values.contains_key(key) {
                Ok(false)
            } else {
                self.values.insert(key.to_owned(), value.to_owned());
                Ok(true)
            }
        }
    }

    #[test]
    fn fresh_bcra_references_survive_cache_read_and_write_failures() {
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache {
            fail_get: true,
            fail_set: true,
            fail_set_if_absent: true,
            ..Cache::default()
        };
        let references = crate::bcra::DollarReferencesLoad {
            tcrm_100: Some(1410.0),
            tcrm_100_previous_day: None,
            tcrm_100_rejected: false,
            itcrm: None,
            diagnostics: Vec::new(),
            itcrm_diagnostics: Vec::new(),
            bands: Some(bot_core::bcra::BcraBands {
                lower: 950.0,
                upper: 1550.0,
                date: "30/08/24".to_owned(),
                lower_change: None,
                upper_change: None,
            }),
        };
        let load = super::load_dollar_market_with_references(
            &transport,
            &mut cache,
            24,
            Locale::En,
            1_725_000_000,
            Some(&references),
        );
        let text = load.text.unwrap_or_default();
        assert!(text.contains("TCRM 100: 1,410"), "{text}");
        assert!(text.contains("Lower band: 950"), "{text}");
        assert!(text.contains("Upper band: 1,550"), "{text}");
        assert!(!load.diagnostics.is_empty());
    }

    #[test]
    fn fresh_bcra_prices_survive_a_dollar_provider_failure() {
        let now = 1_725_000_000;
        for tcrm_100 in [Some(1410.0), None] {
            let transport = Transport {
                responses: RefCell::new(VecDeque::new()),
                calls: RefCell::new(0),
            };
            let mut cache = Cache::default();
            let references = crate::bcra::DollarReferencesLoad {
                tcrm_100,
                tcrm_100_previous_day: None,
                tcrm_100_rejected: false,
                itcrm: None,
                diagnostics: Vec::new(),
                bands: Some(bot_core::bcra::BcraBands {
                    lower: 950.0,
                    upper: 1550.0,
                    date: "30/08/24".to_owned(),
                    lower_change: None,
                    upper_change: None,
                }),
                itcrm_diagnostics: Vec::new(),
            };
            let load = super::load_dollar_market_with_references(
                &transport,
                &mut cache,
                24,
                Locale::Es,
                now,
                Some(&references),
            );
            let text = load.text.unwrap_or_default();
            assert!(text.contains("Banda piso: $950"), "{text}");
            assert!(text.contains("Banda techo: $1,550"), "{text}");
            assert_eq!(text.contains("TCRM 100: $1,410"), tcrm_100.is_some());
            assert!(!text.contains("sin datos"));
            assert!(!cache.values.contains_key("market:dolar:formatted:v4:es:24"));
            let recovered = Transport {
                responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                    status_code: 200,
                    body: body(),
                })])),
                calls: RefCell::new(0),
            };
            let load = super::load_dollar_market_with_references(
                &recovered,
                &mut cache,
                24,
                Locale::Es,
                now + 1,
                Some(&references),
            );
            let text = load.text.unwrap_or_default();
            assert!(text.contains("Oficial: $1,420"), "{text}");
            assert_eq!(*recovered.calls.borrow(), 1);
        }
    }

    #[test]
    fn dollar_bands_reject_future_cached_values_in_flat_and_wrapped_payloads() {
        for date in ["2024-08-30", "2024-08-31"] {
            for wrapped in [false, true] {
                let mut cache = Cache::default();
                let data = serde_json::json!({"date_iso":date,"lower":900,"upper":1500});
                let payload = if wrapped {
                    serde_json::json!({"data":data})
                } else {
                    data
                };
                cache
                    .values
                    .insert("bcra_currency_band_limits".to_owned(), payload.to_string());
                assert_eq!(
                    currency_bands(&mut cache, 1_725_000_000, &mut Vec::new()).is_some(),
                    date == "2024-08-30"
                );
            }
        }
    }

    #[test]
    fn cache_take_removes_values_and_propagates_read_failures() {
        let mut cache = Cache::default();
        cache
            .values
            .insert("synthetic".to_owned(), "value".to_owned());
        assert_eq!(cache.take("synthetic"), Ok(Some("value".to_owned())));
        assert_eq!(cache.take("synthetic"), Ok(None));
        cache.fail_get = true;
        assert_eq!(cache.take("synthetic"), Err("synthetic cache read failure"));
    }

    #[test]
    fn cache_claim_is_first_writer_wins_and_propagates_write_failures() {
        let mut cache = Cache::default();
        assert_eq!(cache.claim("synthetic", "first", 60), Ok(true));
        assert_eq!(cache.claim("synthetic", "second", 60), Ok(false));
        assert_eq!(
            cache.values.get("synthetic").map(String::as_str),
            Some("first")
        );
        cache.fail_set = true;
        assert_eq!(
            cache.claim("other", "value", 60),
            Err("synthetic cache write failure")
        );
    }

    #[test]
    fn day_changes_use_the_snapshot_from_24_hours_ago() {
        let current = serde_json::json!({
            "blue": {"ask": 1_100.0, "variation": 6.0},
            "oficial": {"price": 1_000.0, "variation": 2.0},
        });
        // Blue has a snapshot from 24 hours ago, Oficial has none.
        let history = serde_json::json!({"blue": {"ask": 1_000.0}});
        let rates = super::parse_rates(&current, Some(&history), 24);
        let change = |name: &str| {
            rates
                .iter()
                .find(|rate| rate.name == name)
                .and_then(|rate| rate.change)
                .map(|change| (change * 1_000.0).round() / 1_000.0)
        };
        // A real 24h change, not CriptoYa's own window.
        assert_eq!(change("Blue"), Some(10.0));
        // Without a snapshot, CriptoYa's change fills in.
        assert_eq!(change("Oficial"), Some(2.0));
        // Other windows never fall back to CriptoYa's change.
        let rates = super::parse_rates(&current, None, 48);
        assert!(rates.iter().all(|rate| rate.change.is_none()));
    }

    fn tcrm_references(
        tcrm_100: Option<f64>,
        tcrm_100_previous_day: Option<f64>,
    ) -> crate::bcra::DollarReferencesLoad {
        crate::bcra::DollarReferencesLoad {
            tcrm_100,
            tcrm_100_previous_day,
            tcrm_100_rejected: false,
            bands: None,
            itcrm: None,
            diagnostics: Vec::new(),
            itcrm_diagnostics: Vec::new(),
        }
    }

    #[test]
    fn tcrm_changes_use_the_cached_hourly_history_and_ignore_zero_baselines() {
        let now = 1_725_000_000;
        let history_key = bot_core::cache_policy::request_cache_history_key(
            &hour_key(now - 24 * 3_600),
            crate::bcra::TCRM_100_KEY,
        );
        let references = tcrm_references(Some(1_100.0), None);
        for (historical, expected) in [(1_000.0, Some(10.0)), (0.0, None)] {
            let mut cache = Cache::default();
            cache.values.insert(
                history_key.clone(),
                serde_json::json!({"timestamp": now - 24 * 3_600, "data": historical}).to_string(),
            );
            let rate = super::tcrm(
                &mut cache,
                Some(&references),
                None,
                24,
                now,
                &mut Vec::new(),
            );
            assert_eq!(rate.as_ref().map(|rate| rate.price), Some(1_100.0));
            assert_eq!(
                rate.and_then(|rate| rate.change)
                    .map(|change| (change * 1_000.0).round() / 1_000.0),
                expected
            );
        }
    }

    #[test]
    fn tcrm_does_not_use_a_snapshot_written_under_the_wrong_timezone() {
        let now = 1_725_000_000;
        let key = bot_core::cache_policy::request_cache_history_key(
            &hour_key(now - 24 * 3_600),
            crate::bcra::TCRM_100_KEY,
        );
        let mut cache = Cache::default();
        cache.values.insert(
            key,
            serde_json::json!({
                "timestamp": now - 21 * 3_600, "data": 1000.0,
            })
            .to_string(),
        );
        let references = tcrm_references(Some(1100.0), None);
        let rate = super::tcrm(
            &mut cache,
            Some(&references),
            None,
            24,
            now,
            &mut Vec::new(),
        );
        assert_eq!(rate.and_then(|rate| rate.change), None);
    }

    #[test]
    fn daily_tcrm_fallback_is_only_used_for_24h_and_hourly_history_takes_priority() {
        let now = 1_725_000_000;
        for (hours, hourly, daily, expected) in [
            (24, None, Some(1000.0), Some(10.0)),
            (6, None, Some(1000.0), None),
            (48, None, Some(1000.0), None),
            (24, Some(1100.0), Some(1000.0), Some(0.0)),
            (24, None, Some(0.0), None),
            (24, None, Some(-1000.0), None),
            (24, None, Some(f64::INFINITY), None),
            (24, None, Some(f64::MIN_POSITIVE), None),
        ] {
            let mut cache = Cache::default();
            if let Some(value) = hourly {
                let timestamp = now - hours * 3600;
                cache.values.insert(
                    bot_core::cache_policy::request_cache_history_key(
                        &hour_key(timestamp),
                        crate::bcra::TCRM_100_KEY,
                    ),
                    serde_json::json!({"timestamp":timestamp,"data":value}).to_string(),
                );
            }
            let references = tcrm_references(Some(1100.0), daily);
            let mut diagnostics = Vec::new();
            let rate = super::tcrm(
                &mut cache,
                Some(&references),
                None,
                hours,
                now,
                &mut diagnostics,
            );
            assert_eq!(
                rate.and_then(|rate| rate.change)
                    .map(|change| (change * 1000.0).round() / 1000.0),
                expected
            );
        }
    }

    #[test]
    fn an_unavailable_daily_history_leaves_existing_changes_and_missing_changes_intact() {
        let now = 1_725_000_000;
        let transport = Transport {
            responses: RefCell::new(VecDeque::new()),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        cache
            .values
            .insert("dollar_daily_history:attempt".to_owned(), "1".to_owned());
        let mut rates = [
            bot_core::dollar::DollarRate {
                name: "Oficial",
                price: 1_500.0,
                change: None,
            },
            bot_core::dollar::DollarRate {
                name: "Blue",
                price: 1_600.0,
                change: Some(5.0),
            },
        ];
        let mut diagnostics = Vec::new();
        super::fill_daily_changes(
            &transport,
            &mut cache,
            &mut rates,
            168,
            now,
            None,
            &mut diagnostics,
        );
        assert_eq!(rates.map(|rate| rate.change), [None, Some(5.0)]);
        assert_eq!(
            diagnostics,
            ["ArgentinaDatos dollar history was requested in the last 10 minutes"]
        );
    }

    #[test]
    fn daily_bcra_history_recovers_the_change_after_an_empty_hourly_cache() {
        struct OfflineBcra;
        impl crate::bcra::BcraTransport for OfflineBcra {
            fn get(
                &self,
                _: &crate::bcra::BcraRequest,
            ) -> Result<crate::bcra::HttpResponse, TransportFailureKind> {
                Err(TransportFailureKind::Connection)
            }
        }
        let now = 1_725_000_000;
        let mut cache = Cache::default();
        cache.values.insert(
            "request_cache:a0cbcd2d36185480185569e392c8fa794529abcc8114f3550bc5dadefe48b4e5"
                .to_owned(),
            serde_json::json!({"timestamp":now,"data":{"results":[{
                "categoria":"Principales Variables", "idVariable":5,
                "descripcion":"Tipo de cambio mayorista",
                "ultFechaInformada":"2024-08-30", "ultValorInformado":1100.0
            }]}})
            .to_string(),
        );
        cache.values.insert(
            "itcrm_daily_history:v2".to_owned(),
            serde_json::json!({"results":[{"detalle":[
                {"fecha":"2024-08-29","valor":100.0},
                {"fecha":"2024-08-30","valor":100.0}
            ]}]})
            .to_string(),
        );
        let arguments = "{\"api_url\": \"https://api.bcra.gob.ar/estadisticas/v4.0/monetarias/5\", \"headers\": null, \"parameters\": {\"limit\": \"32\"}}";
        cache.values.insert(
            crate::request_cache::python_request_cache_key(arguments),
            serde_json::json!({"timestamp":now,"data":{"results":[{"detalle":[
                {"fecha":"2024-08-29","valor":1000.0},
                {"fecha":"2024-08-30","valor":1100.0}
            ]}]}})
            .to_string(),
        );
        let references = crate::bcra::load_dollar_references(&OfflineBcra, &mut cache, now);
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let load = super::load_dollar_market_with_references(
            &transport,
            &mut cache,
            24,
            Locale::Es,
            now,
            Some(&references),
        );
        let text = load.text.unwrap_or_default();
        assert!(
            text.contains("TCRM 100: $1,100 (+10%)"),
            "{text}; {:?}",
            references.diagnostics
        );
        cache
            .values
            .remove(&crate::request_cache::python_request_cache_key(arguments));
        cache.values.remove("market:dolar:formatted:v4:es:24");
        let references = crate::bcra::load_dollar_references(&OfflineBcra, &mut cache, now);
        let load = super::load_dollar_market_with_references(
            &transport,
            &mut cache,
            24,
            Locale::Es,
            now,
            Some(&references),
        );
        let text = load.text.unwrap_or_default();
        assert!(text.contains("TCRM 100: $1,100\n"), "{text}");
        assert!(!references.diagnostics.is_empty());
    }

    #[test]
    fn provider_payloads_without_rates_render_nothing_and_history_write_failures_are_reported() {
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: "{}".to_owned(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        let load = load_dollar_market(&transport, &mut cache, 24, Locale::Es, 1_725_000_000);
        assert_eq!(load.text, None);
        assert!(
            !cache
                .values
                .keys()
                .any(|key| key.starts_with("market:dolar:formatted"))
        );

        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache {
            fail_set_if_absent: true,
            ..Cache::default()
        };
        let diagnostics = refresh_dollar_snapshot(&transport, &mut cache, 1_725_000_000);
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].starts_with("could not write dollar history key"));
        assert!(diagnostics[0].ends_with("synthetic history write failure"));
        // Each refresh saves today's Bitcoin and USDC closes for long periods.
        let closes = crate::dollar_history::own_closes_for_reply(&mut cache, &mut Vec::new())
            .unwrap_or_default();
        let today = crate::bcra::ba_day(1_725_000_000);
        assert_eq!(
            (
                closes.close("ccb", today),
                closes.close("usdc", today),
                closes.close("usdt", today)
            ),
            (Some(1470.0), Some(1480.0), None)
        );
    }

    #[test]
    fn redis_json_cache_writes_dollar_history_only_when_absent() -> TestResult {
        use crate::redis_connection::{RedisEndpoint, test_support::read_command};
        use std::io::Write as _;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> TestResult {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
            for response in [b"+OK\r\n".as_slice(), b"$-1\r\n".as_slice()] {
                assert_eq!(
                    read_command(&mut stream)?,
                    ["SET", "history:synthetic", "value", "NX", "EX", "60"]
                );
                stream.write_all(response)?;
            }
            Ok(())
        });
        let mut cache = crate::redis_json_cache::RedisJsonCache::new(&RedisEndpoint {
            host: "127.0.0.1".to_owned(),
            port,
            password: None,
        })?;
        let first = DollarCache::set_if_absent(&mut cache, "history:synthetic", "value", 60);
        let second = DollarCache::set_if_absent(&mut cache, "history:synthetic", "value", 60);
        assert!(first?);
        assert!(!second?);
        assert!(matches!(server.join(), Ok(Ok(()))));
        Ok(())
    }

    #[test]
    fn dedicated_refresh_retries_a_transient_provider_failure() {
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([
                Err(TransportFailureKind::Timeout),
                Ok(HttpResponse {
                    status_code: 200,
                    body: body(),
                }),
            ])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        let diagnostics = refresh_dollar_snapshot(&transport, &mut cache, 1_725_000_000);
        assert_eq!(*transport.calls.borrow(), 2);
        assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
        assert!(diagnostics[0].contains("Timeout"));
        assert!(
            cache
                .writes
                .iter()
                .any(
                    |write| write.0.starts_with("request_cache_history:2024-08-30-06:") && write.3
                )
        );
    }

    impl DollarCache for Cache {
        fn set_if_absent(
            &mut self,
            key: &str,
            value: &str,
            ttl_seconds: i64,
        ) -> Result<bool, Self::Error> {
            if self.fail_set_if_absent {
                return Err("synthetic history write failure");
            }
            let inserted = !self.values.contains_key(key);
            if inserted {
                self.values.insert(key.to_owned(), value.to_owned());
            }
            self.writes
                .push((key.to_owned(), value.to_owned(), ttl_seconds, true));
            Ok(inserted)
        }
    }

    struct Transport {
        responses: RefCell<VecDeque<Result<HttpResponse, TransportFailureKind>>>,
        calls: RefCell<usize>,
    }

    impl DollarTransport for Transport {
        fn get(&self) -> Result<HttpResponse, TransportFailureKind> {
            *self.calls.borrow_mut() += 1;
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or(Err(TransportFailureKind::Request))
        }

        /// Serves the trimmed shape of a real ArgentinaDatos response.
        fn get_daily_history(&self) -> Result<HttpResponse, TransportFailureKind> {
            Ok(HttpResponse {
                status_code: 200,
                body: DAILY_HISTORY.to_owned(),
            })
        }
    }

    /// Closes for 2024-08-23 and 2014-08-29, a week and ten years before
    /// the tests' `1_725_000_000` (2024-08-30 06:40 UTC).
    const DAILY_HISTORY: &str = r#"[
        {"casa":"oficial","compra":900,"venta":1000,"fecha":"2024-08-23"},
        {"casa":"blue","compra":1300,"venta":1400,"fecha":"2024-08-23"},
        {"casa":"bolsa","compra":1300,"venta":1300,"fecha":"2024-08-23"},
        {"casa":"oficial","compra":8.3,"venta":8.5,"fecha":"2014-08-29"},
        {"casa":"blue","compra":14,"venta":14.3,"fecha":"2014-08-29"}
    ]"#;

    fn body() -> String {
        serde_json::json!({
            "mayorista":{"price":1400,"variation":1},
            "oficial":{"price":1420,"variation":2},
            "tarjeta":{"price":1988,"variation":3},
            "mep":{"al30":{"ci":{"price":1450,"variation":4}}},
            "ccl":{"al30":{"ci":{"price":1460,"variation":5}}},
            "blue":{"ask":1430,"variation":6},
            "cripto":{
                "ccb":{"ask":1470,"variation":7},
                "usdc":{"ask":1480,"variation":8},
                "usdt":{"ask":1490,"variation":9}
            }
        })
        .to_string()
    }

    #[test]
    fn uses_exact_cache_key_and_renders_all_daily_sources() {
        assert_eq!(
            request_key(),
            "request_cache:e566a0454c06bb8e67fb679a5d285cecc3edac67b888df87021dcfa94971b49b"
        );
        assert_eq!(hour_key(1_725_000_000), "2024-08-30-06");
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        cache.values.insert(
            crate::bcra::TCRM_100_KEY.to_owned(),
            r#"{"timestamp":1725000000,"data":1410}"#.to_owned(),
        );
        cache.values.insert(
            "bcra_currency_band_limits".to_owned(),
            r#"{"data":{"date_iso":"2024-08-30","lower":950,"upper":1550,"lower_change_pct":0.1,"upper_change_pct":0.2}}"#
                .to_owned(),
        );
        let load = load_dollar_market(&transport, &mut cache, 24, Locale::Es, 1_725_000_000);
        let text = load.text.unwrap_or_default();
        for expected in [
            "Mayorista: $1,400 (+1%)",
            "Oficial: $1,420 (+2%)",
            "Tarjeta: $1,988 (+3%)",
            "MEP: $1,450 (+4%)",
            "CCL: $1,460 (+5%)",
            "Blue: $1,430 (+6%)",
            "Bitcoin: $1,470 (+7%)",
            "USDC: $1,480 (+8%)",
            "USDT: $1,490 (+9%)",
            "TCRM 100: $1,410",
            "Banda piso: $950 (+0.1%)",
        ] {
            assert!(text.contains(expected), "missing {expected} in {text}");
        }
        assert!(
            cache
                .writes
                .iter()
                .any(|write| write.0.starts_with("request_cache_history:"))
        );
        assert!(
            cache
                .writes
                .iter()
                .any(|write| write.0 == "market:dolar:formatted:v4:es:24")
        );
    }

    #[test]
    fn long_periods_compare_with_daily_closes_and_bcra_baselines() {
        let quotes = || Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let baselines = crate::bcra::DollarBaselines {
            wholesale: Some(1000.0),
            tcrm_100: Some(1000.0),
            lower_band: Some(1000.0),
            upper_band: Some(1500.0),
            diagnostics: Vec::new(),
        };
        let mut cache = Cache::default();
        cache.values.insert(
            crate::bcra::TCRM_100_KEY.to_owned(),
            r#"{"timestamp":1725000000,"data":1410}"#.to_owned(),
        );
        cache.values.insert(
            "bcra_currency_band_limits".to_owned(),
            r#"{"data":{"date_iso":"2024-08-30","lower":950,"upper":1550,"lower_change_pct":0.1,"upper_change_pct":0.2}}"#
                .to_owned(),
        );
        // The refresh job saved a Bitcoin close a week ago, but no USDC one.
        crate::dollar_history::record_own_closes(
            &mut cache,
            &[("ccb", 1400.0)],
            1_725_000_000 - 7 * 86_400,
            1_725_000_000 - 7 * 86_400,
            &mut Vec::new(),
        );
        let load = super::load_dollar_market_with_history(
            &quotes(),
            &mut cache,
            168,
            Locale::Es,
            1_725_000_000,
            None,
            Some(&baselines),
        );
        let text = load.text.unwrap_or_default();
        for expected in [
            "Dólar en pesos, variación 1w",
            "Oficial: $1,420 (+42%)",
            "Blue: $1,430 (+2.14%)",
            "MEP: $1,450 (+11.54%)",
            "Mayorista: $1,400 (+40%)",
            "TCRM 100: $1,410 (+41%)",
            "Bitcoin: $1,470 (+5%)",
            "Banda piso: $950 (-5%)",
            "Banda techo: $1,550 (+3.33%)",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text}");
        }
        // No daily history for these, and CriptoYa's variation is daily.
        for unchanged in ["Tarjeta: $1,988", "USDC: $1,480"] {
            assert!(text.lines().any(|line| line == unchanged), "{text}");
        }
        assert!(cache.values.contains_key("dollar_daily_history:v1"));

        let load = load_dollar_market(&quotes(), &mut cache, 87_600, Locale::En, 1_725_000_000);
        let text = load.text.unwrap_or_default();
        for expected in [
            "Dollar in pesos, 10y change",
            "Official: 1,420 (+16,605.88%)",
            "Blue: 1,430 (+9,900%)",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text}");
        }
        // Without BCRA baselines the wholesale row has no change.
        assert!(
            text.lines().any(|line| line == "Wholesale: 1,400"),
            "{text}"
        );

        // 48h without hourly snapshots uses the same daily baselines.
        let mut cache = Cache::default();
        cache.values.insert(
            crate::bcra::TCRM_100_KEY.to_owned(),
            r#"{"timestamp":1725000000,"data":1410}"#.to_owned(),
        );
        cache.values.insert(
            "bcra_currency_band_limits".to_owned(),
            r#"{"data":{"date_iso":"2024-08-30","lower":950,"upper":1550,"lower_change_pct":0.1,"upper_change_pct":0.2}}"#
                .to_owned(),
        );
        let load = super::load_dollar_market_with_history(
            &quotes(),
            &mut cache,
            48,
            Locale::Es,
            1_725_000_000,
            None,
            Some(&baselines),
        );
        let text = load.text.unwrap_or_default();
        for expected in [
            "Dólar en pesos, variación 48h",
            "Mayorista: $1,400 (+40%)",
            "TCRM 100: $1,410 (+41%)",
            "Banda piso: $950 (-5%)",
            "Banda techo: $1,550 (+3.33%)",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text}");
        }

        // A century back nothing has a baseline, and the reply says so.
        let load = load_dollar_market(&quotes(), &mut cache, 876_000, Locale::Es, 1_725_000_000);
        let text = load.text.unwrap_or_default();
        assert!(
            text.ends_with("No conseguí cotizaciones de hace 100y"),
            "{text}"
        );
    }

    #[test]
    fn hourly_history_computes_changes_and_stale_formatted_cache_skips_http() {
        let now = 1_725_000_000;
        let mut cache = Cache::default();
        let history_key = format!(
            "request_cache_history:{}:e566a0454c06bb8e67fb679a5d285cecc3edac67b888df87021dcfa94971b49b",
            hour_key(now - 6 * 3_600)
        );
        cache.values.insert(
            history_key,
            format!(r#"{{"timestamp":{},"data":{}}}"#, now - 6 * 3_600, body()),
        );
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body().replace("1400", "1500"),
            })])),
            calls: RefCell::new(0),
        };
        let first = load_dollar_market(&transport, &mut cache, 6, Locale::En, now);
        assert!(
            first
                .text
                .unwrap_or_default()
                .contains("Wholesale: 1,500 (+7.14%)")
        );
        let spanish = load_dollar_market(&transport, &mut cache, 6, Locale::Es, now);
        assert!(
            spanish
                .text
                .as_deref()
                .is_some_and(|text| text.starts_with("Dólar"))
        );
        assert!(cache.values.contains_key("market:dolar:formatted:v4:es:6"));
        let second = load_dollar_market(&transport, &mut cache, 6, Locale::En, now + 301);
        assert_eq!(*transport.calls.borrow(), 1);
        assert_eq!(
            second.text,
            cache
                .values
                .get("market:dolar:formatted:v4:en:6")
                .and_then(|raw| {
                    serde_json::from_str::<serde_json::Value>(raw)
                        .ok()?
                        .get("value")?
                        .as_str()
                        .map(str::to_owned)
                })
        );
    }

    #[test]
    fn provider_failure_returns_no_text_with_diagnostics() {
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([
                Err(TransportFailureKind::Timeout),
                Err(TransportFailureKind::Connection),
            ])),
            calls: RefCell::new(0),
        };
        let load = load_dollar_market(&transport, &mut Cache::default(), 24, Locale::Es, 100);
        assert!(load.text.is_none());
        assert_eq!(*transport.calls.borrow(), 2);
        assert!(load.diagnostics.iter().any(|item| item.contains("Timeout")));
        assert!(
            load.diagnostics
                .iter()
                .any(|item| item.contains("Connection"))
        );
    }

    #[test]
    fn refresh_preserves_the_first_snapshot_in_an_hour() {
        let now = 1_725_000_000;
        let key = bot_core::cache_policy::request_cache_history_key(&hour_key(now), request_hash());
        let first_snapshot = serde_json::json!({
            "timestamp": now - 300,
            "data": {"oficial": {"price": 1_300}}
        })
        .to_string();
        let mut cache = Cache::default();
        cache.values.insert(key.clone(), first_snapshot.clone());
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        assert!(refresh_dollar_snapshot(&transport, &mut cache, now).is_empty());
        assert_eq!(*transport.calls.borrow(), 1);
        assert_eq!(cache.values.get(&key), Some(&first_snapshot));
    }

    #[test]
    fn dedicated_refresh_writes_history_only_for_a_new_provider_response() {
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        let diagnostics = refresh_dollar_snapshot(&transport, &mut cache, 1_725_000_000);
        assert!(diagnostics.is_empty());
        assert_eq!(*transport.calls.borrow(), 1);
        assert!(cache.writes.iter().any(|write| {
            write.0.starts_with("request_cache_history:2024-08-30-06:")
                && write.2 == HISTORY_TTL_SECONDS
                && write.3
        }));

        let transport = Transport {
            responses: RefCell::new(VecDeque::new()),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        cache.values.insert(
            request_key(),
            format!(r#"{{"timestamp":1725000000,"data":{}}}"#, body()),
        );
        let diagnostics = refresh_dollar_snapshot(&transport, &mut cache, 1_725_000_001);
        assert!(diagnostics.is_empty());
        assert_eq!(*transport.calls.borrow(), 0);
        // Only today's own closes (on each run) and the daily history
        // warm-up (only while it is stale) are written.
        let written = |cache: &Cache| {
            cache
                .writes
                .iter()
                .map(|write| write.0.clone())
                .collect::<Vec<_>>()
        };
        let own = "dollar_own_daily_closes:v1";
        assert_eq!(written(&cache), [own, "dollar_daily_history:v1"]);
        let diagnostics = refresh_dollar_snapshot(&transport, &mut cache, 1_725_000_002);
        assert!(diagnostics.is_empty());
        assert_eq!(written(&cache), [own, "dollar_daily_history:v1", own]);

        // Quotes cached at 23:58 in Buenos Aires and read at 00:01 stay
        // the earlier day's close.
        let fetched = 1_724_986_680;
        let mut cache = Cache::default();
        cache.values.insert(
            request_key(),
            format!(r#"{{"timestamp":{fetched},"data":{}}}"#, body()),
        );
        refresh_dollar_snapshot(&transport, &mut cache, fetched + 180);
        assert_eq!(*transport.calls.borrow(), 0);
        let saved = cache.values.get(own).cloned().unwrap_or_default();
        let day = crate::bcra::ba_day(fetched);
        assert_eq!(day + 1, crate::bcra::ba_day(fetched + 180));
        assert!(
            saved.contains(&format!("\"ccb\":[[{day},1470.0]]")),
            "{saved}"
        );
    }

    #[test]
    fn malformed_stale_and_failing_cache_entries_keep_fresh_quotes_available() {
        let now = 1_725_000_000;
        let provider_response = HttpResponse {
            status_code: 200,
            body: serde_json::json!({
                "oficial": {"price": "1420.5", "variation": "2.5"},
                "blue": {"ask": true, "variation": null}
            })
            .to_string(),
        };
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([
                Ok(provider_response.clone()),
                Ok(provider_response),
            ])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        cache.values.insert(
            "market:dolar:formatted:v4:en:6".to_owned(),
            serde_json::json!({"timestamp": now - 100_000, "value": "stale"}).to_string(),
        );
        cache.values.insert(
            format!(
                "request_cache_history:{}:{}",
                hour_key(now - 6 * 3_600),
                request_hash()
            ),
            "not-json".to_owned(),
        );
        cache
            .values
            .insert(crate::bcra::TCRM_100_KEY.to_owned(), "not-json".to_owned());
        cache.values.insert(
            "bcra_currency_band_limits".to_owned(),
            serde_json::json!({"data":{"lower":"invalid","upper":1500}}).to_string(),
        );
        cache.fail_set_if_absent = true;

        let load = load_dollar_market(&transport, &mut cache, 6, Locale::En, now);
        assert!(
            load.text
                .as_deref()
                .is_some_and(|text| text.contains("1,420.5")),
            "text={:?}, diagnostics={:?}",
            load.text,
            load.diagnostics
        );
        for expected in [
            "invalid dollar cache key",
            "could not write dollar history key",
        ] {
            assert!(
                load.diagnostics.iter().any(|item| item.contains(expected)),
                "missing diagnostic {expected}: {:?}",
                load.diagnostics
            );
        }
        cache.fail_set = true;
        let mut write_diagnostics = Vec::new();
        super::store_formatted(
            &mut cache,
            6,
            now,
            "synthetic formatted value",
            Locale::Es,
            &mut write_diagnostics,
        );
        assert!(write_diagnostics[0].contains("could not write formatted dollar cache key"));

        let mut failing_cache = Cache {
            fail_get: true,
            ..Cache::default()
        };
        let transport = Transport {
            responses: RefCell::new(VecDeque::from([
                Err(TransportFailureKind::Timeout),
                Err(TransportFailureKind::Connection),
            ])),
            calls: RefCell::new(0),
        };
        let load = load_dollar_market(&transport, &mut failing_cache, 6, Locale::Es, now);
        assert!(load.text.is_none());
        assert!(
            load.diagnostics
                .iter()
                .any(|item| item.contains("could not read dollar cache key"))
        );
    }

    #[test]
    fn stale_itcrm_references_do_not_fall_back_to_cached_tcrm_100() {
        let now = 1_725_000_000;
        let transport = || Transport {
            responses: RefCell::new(VecDeque::from([Ok(HttpResponse {
                status_code: 200,
                body: body(),
            })])),
            calls: RefCell::new(0),
        };
        let mut cache = Cache::default();
        cache.values.insert(
            crate::bcra::TCRM_100_KEY.to_owned(),
            serde_json::json!({"timestamp": now - 86_400, "data": 1410.0}).to_string(),
        );
        let stale_references = crate::bcra::DollarReferencesLoad {
            tcrm_100: None,
            tcrm_100_previous_day: None,
            tcrm_100_rejected: true,
            bands: None,
            itcrm: Some(bot_core::bcra::ItcrmDetails {
                value: 85.42,
                date: "01/07/24".to_owned(),
            }),
            diagnostics: vec!["ITCRM data is 60 days old (latest 01/07/24)".to_owned()],
            itcrm_diagnostics: Vec::new(),
        };
        let load = super::load_dollar_market_with_references(
            &transport(),
            &mut cache,
            24,
            Locale::Es,
            now,
            Some(&stale_references),
        );
        let text = load.text.unwrap_or_default();
        assert!(!text.contains("TCRM 100"), "{text}");

        // A transient /monetarias outage with fresh ITCRM still uses cached TCRM 100.
        cache.values.remove("market:dolar:formatted:v4:es:24");
        let outage_references = crate::bcra::DollarReferencesLoad {
            tcrm_100: None,
            tcrm_100_previous_day: None,
            tcrm_100_rejected: false,
            bands: None,
            itcrm: Some(bot_core::bcra::ItcrmDetails {
                value: 82.12,
                date: "30/08/24".to_owned(),
            }),
            diagnostics: vec!["BCRA Variables transport Timeout".to_owned()],
            itcrm_diagnostics: Vec::new(),
        };
        let load = super::load_dollar_market_with_references(
            &transport(),
            &mut cache,
            24,
            Locale::Es,
            now,
            Some(&outage_references),
        );
        let text = load.text.unwrap_or_default();
        assert!(text.contains("TCRM 100: $1,410"), "{text}");
    }

    #[test]
    fn reqwest_transport_reads_the_configured_dollar_endpoint() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let server = thread::spawn(move || -> TestResult {
            let (mut stream, _) = listener.accept()?;
            let mut request = [0_u8; 1_024];
            let bytes = stream.read(&mut request).unwrap_or_default();
            assert!(String::from_utf8_lossy(&request[..bytes]).starts_with("GET /dollar HTTP/1.1"));
            let body = r#"{"oficial":{"price":100}}"#;
            let written = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            written?;
            Ok(())
        });
        let transport = ReqwestDollarTransport::with_url(&format!("http://{address}/dollar"))
            .ok()
            .ok_or("unexpected error")?;
        let response = transport.get().ok().ok_or("unexpected error")?;
        assert_eq!(response.status_code, 200);
        assert_eq!(response.body, r#"{"oficial":{"price":100}}"#);
        transport.before_retry();
        assert!(matches!(server.join(), Ok(Ok(()))));
        let unavailable = ReqwestDollarTransport::with_url("http://127.0.0.1:1/dollar")
            .ok()
            .ok_or("unexpected error")?;
        assert!(unavailable.get().is_err());
        Ok(())
    }
}
