//! Unified cryptocurrency and stock price command behavior.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::locale::Locale;
use crate::price_queries::{
    AmountConversion, ChartPeriod, PriceQuery, ProviderScope, parse_price_query,
    price_query_parameter,
};
use crate::stocks::StockQuote;
use crate::token_signals::TokenAddress;

const TIMEFRAMES: [&str; 4] = ["1h", "24h", "7d", "30d"];
const STABLECOINS: [&str; 26] = [
    "BUSD", "DAI", "DOC", "EURT", "FDUSD", "FRAX", "GHO", "GUSD", "LUSD", "MAI", "MIM", "MIMATIC",
    "NUARS", "PAXG", "PYUSD", "RAI", "SUSD", "TUSD", "USDC", "USDD", "USDM", "USDP", "USDT", "UXD",
    "XAUT", "XSGD",
];
const UNAMBIGUOUS_CRYPTO_SYMBOLS: [&str; 12] = [
    "BTC", "BITCOIN", "ETH", "ETHEREUM", "SATS", "XMR", "MONERO", "SOL", "SOLANA", "BNB", "XRP",
    "DOGE",
];
const SUPPORTED_CURRENCIES: [&str; 35] = [
    "ARS", "AUD", "BRL", "BTC", "BUSD", "CAD", "CHF", "CLP", "CNY", "COP", "CZK", "DAI", "DKK",
    "ETH", "EUR", "GBP", "HKD", "ILS", "INR", "ISK", "JPY", "KRW", "MXN", "NZD", "PEN", "SATS",
    "SEK", "SGD", "TWD", "USD", "USDC", "USDT", "UYU", "XAU", "XMR",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarketPriceCommand {
    Unified,
    CryptoOnly,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CryptoQuote {
    pub price: f64,
    pub market_cap: Option<f64>,
    pub volume_24h: Option<f64>,
    pub percent_change_1h: Option<f64>,
    pub percent_change_24h: Option<f64>,
    pub percent_change_7d: Option<f64>,
    pub percent_change_30d: Option<f64>,
}

impl CryptoQuote {
    #[must_use]
    pub fn is_usable(&self) -> bool {
        self.price.is_finite() && self.price > 0.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CryptoAsset {
    pub id: String,
    pub symbol: String,
    pub name: String,
    pub slug: String,
    pub quotes: HashMap<String, CryptoQuote>,
    pub contracts: Vec<TokenAddress>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketCandidate {
    pub id: String,
    pub symbol: String,
    pub name: String,
    pub slug: String,
    pub price: String,
    pub change: String,
    #[serde(default)]
    pub currency: String,
    #[serde(default)]
    pub exchange: String,
    #[serde(default)]
    pub asset_type: String,
    pub contracts: Vec<TokenAddress>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketConversion {
    /// Serialized so callback state remains compatible with Eq and avoids
    /// reformatting a user-supplied decimal amount after selection.
    pub amount: String,
    pub source_symbol: String,
    pub target_symbol: String,
    /// The selected asset is the quote currency in a reverse conversion.
    pub reverse: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketSelection {
    pub query: String,
    pub timeframe: Option<String>,
    pub target_symbol: String,
    pub target_parameter: String,
    #[serde(default)]
    pub conversion: Option<MarketConversion>,
    pub candidates: Vec<MarketCandidate>,
}

#[must_use]
pub fn format_market_selection(selection: &MarketSelection, locale: Locale) -> String {
    let has_stock = selection
        .candidates
        .iter()
        .any(|candidate| candidate.id.starts_with("stock:"));
    let heading = match (has_stock, locale) {
        (true, Locale::Es) => "Encontré varios activos con ese ticker:",
        (true, Locale::En) => "I found several assets with that ticker:",
        (false, Locale::Es) => "Encontré varias monedas con ese ticker:",
        (false, Locale::En) => "I found several coins with that ticker:",
    };
    let conversion = selection
        .conversion
        .as_ref()
        .map_or_else(String::new, |conversion| {
            format!(
                "\n{} {} in {}:",
                conversion.amount, conversion.source_symbol, conversion.target_symbol
            )
        });
    let target = selection
        .conversion
        .as_ref()
        .filter(|conversion| conversion.reverse)
        .map_or_else(
            || {
                if selection.target_symbol.is_empty() {
                    "USD".to_owned()
                } else {
                    selection.target_symbol.clone()
                }
            },
            |conversion| conversion.source_symbol.clone(),
        );
    let lines = selection
        .candidates
        .iter()
        .take(10)
        .enumerate()
        .map(|(index, candidate)| {
            let name = if candidate.name.is_empty() {
                candidate.slug.as_str()
            } else {
                candidate.name.as_str()
            };
            let identity = candidate_identity(candidate);
            let display_currency =
                if candidate.id.starts_with("stock:") && !candidate.currency.trim().is_empty() {
                    candidate.currency.as_str()
                } else {
                    target.as_str()
                };
            format!(
                "{}. {} ({}): {} {} ({}; {})",
                index + 1,
                shorten(name, 100),
                shorten(&candidate.symbol, 24),
                shorten(&candidate.price, 32),
                display_currency,
                shorten(&candidate.change, 24),
                identity,
            )
        })
        .collect::<Vec<_>>();
    let text = format!("{heading}{conversion}\n{}", lines.join("\n"));
    shorten(&text, crate::telegram_actions::MAX_TELEGRAM_TEXT_LENGTH)
}

fn candidate_identity(candidate: &MarketCandidate) -> String {
    if let Some(symbol) = candidate.id.strip_prefix("stock:") {
        let mut identity = vec![format!("Yahoo {}", shorten(symbol, 24))];
        if !candidate.exchange.trim().is_empty() {
            identity.push(shorten(&candidate.exchange, 24));
        }
        if !candidate.asset_type.trim().is_empty() {
            identity.push(shorten(&candidate.asset_type, 24));
        }
        return identity.join(", ");
    }
    if candidate.id.starts_with("token:") {
        return candidate
            .contracts
            .first()
            .map(|contract| {
                format!(
                    "{}:{} {}",
                    contract.chain_id,
                    contract.tag,
                    shorten_address(&contract.address)
                )
            })
            .unwrap_or_else(|| "DEX token".to_owned());
    }
    let mut parts = Vec::new();
    if !candidate.id.trim().is_empty() {
        parts.push(format!("CMC #{}", shorten(&candidate.id, 24)));
    }
    for contract in &candidate.contracts {
        let address = shorten_address(&contract.address);
        parts.push(format!(
            "{}:{} {}",
            contract.chain_id, contract.tag, address
        ));
    }
    if parts.is_empty() {
        shorten(&candidate.slug, 48)
    } else {
        parts.join(" / ")
    }
}

fn shorten(value: &str, limit: usize) -> String {
    let value = value.trim();
    if value.chars().count() <= limit {
        return value.to_owned();
    }
    let mut result = value
        .chars()
        .take(limit.saturating_sub(3))
        .collect::<String>();
    result.push_str("...");
    result
}

fn shorten_address(value: &str) -> String {
    let value = value.trim();
    if value.chars().count() <= 18 {
        return value.to_owned();
    }
    let start = value.chars().take(8).collect::<String>();
    let end = value
        .chars()
        .rev()
        .take(6)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    format!("{start}…{end}")
}

pub trait CryptoMarketProvider {
    fn listings(&mut self, currency: &str) -> Result<Vec<CryptoAsset>, String>;
    fn quotes(
        &mut self,
        identifiers: &[String],
        currency: &str,
        by_slug: bool,
    ) -> Result<Vec<CryptoAsset>, String>;

    fn quotes_by_id(
        &mut self,
        identifiers: &[String],
        currency: &str,
    ) -> Result<Vec<CryptoAsset>, String> {
        self.quotes(identifiers, currency, false)
    }
}

pub type StockLookupRows = Vec<(String, Option<StockQuote>)>;

pub trait UnifiedStockProvider {
    fn lookup(&mut self, query: &str) -> Result<Option<StockLookupRows>, String>;

    fn lookup_with_timeframe(
        &mut self,
        query: &str,
        _timeframe: Option<&str>,
    ) -> Result<Option<StockLookupRows>, String> {
        self.lookup(query)
    }

    /// Resolve a previously selected stock identity without fuzzy discovery.
    /// Providers with a dedicated exact path should override this method.
    fn lookup_exact_with_timeframe(
        &mut self,
        query: &str,
        timeframe: Option<&str>,
    ) -> Result<Option<StockLookupRows>, String> {
        self.lookup_with_timeframe(query, timeframe)
    }
}

/// Identity selected by market resolution, used to fetch a chart without searching again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketChart {
    pub timeframe: Option<String>,
    pub symbol: String,
    pub name: String,
    pub yahoo_symbol: String,
    pub token: Option<TokenAddress>,
    /// The provider identity used to resolve this chart. Keeping it with the
    /// chart lets the dispatcher build a mixed-provider selection when a
    /// unified query also resolves a token signal.
    pub candidate: Option<MarketCandidate>,
}

fn stock_chart(quote: &StockQuote, timeframe: Option<&str>) -> MarketChart {
    MarketChart {
        timeframe: timeframe.map(str::to_owned),
        symbol: quote.symbol.clone(),
        name: quote.name.clone(),
        yahoo_symbol: quote.symbol.clone(),
        token: None,
        candidate: Some(market_stock_candidate(quote, timeframe)),
    }
}

fn company_matches(query: &str, quote: &StockQuote) -> bool {
    let normalized = |value: &str| {
        value
            .to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| {
                !word.is_empty()
                    && !matches!(
                        *word,
                        "inc"
                            | "incorporated"
                            | "corp"
                            | "corporation"
                            | "ltd"
                            | "limited"
                            | "plc"
                            | "company"
                            | "co"
                    )
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    quote
        .symbol
        .eq_ignore_ascii_case(query.trim().trim_start_matches('$'))
        || normalized(&quote.name) == normalized(query)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketPriceExecution {
    pub chart: Option<MarketChart>,
    pub selection: Option<MarketSelection>,
    pub no_assets_found: bool,
    pub text: String,
    pub diagnostics: Vec<String>,
}

#[must_use]
pub fn classify_market_price_command(command: &str) -> Option<MarketPriceCommand> {
    match command {
        "/c" | "/cripto" | "/criptos" | "/crypto" | "/cryptos" => {
            Some(MarketPriceCommand::CryptoOnly)
        }
        "/prices" | "/price" | "/precios" | "/precio" | "/presios" | "/presio" | "/bresio"
        | "/bresios" | "/brecio" | "/brecios" | "/p" => Some(MarketPriceCommand::Unified),
        _ => None,
    }
}

pub fn execute_market_price_command<C: CryptoMarketProvider, S: UnifiedStockProvider>(
    text: &str,
    command: MarketPriceCommand,
    locale: Locale,
    crypto: &mut C,
    stocks: &mut S,
) -> MarketPriceExecution {
    let mut valid = TIMEFRAMES.map(str::to_owned).to_vec();
    if let Some(period) = text.split_whitespace().last()
        && ChartPeriod::parse(period).is_some()
    {
        valid.push(period.to_ascii_lowercase());
    }
    let query = parse_price_query(text, &valid);
    let mut diagnostics = Vec::new();
    let mut no_assets_found = false;
    let mut chart = None;
    let mut selection = None;
    let rendered = match query {
        PriceQuery::UnsupportedTimeframe { timeframe } => invalid_timeframe(&timeframe, locale),
        PriceQuery::AmountConversion(request) => convert_amount(
            &request,
            locale,
            crypto,
            &mut diagnostics,
            &mut no_assets_found,
            &mut selection,
        ),
        PriceQuery::Assets {
            query,
            timeframe,
            target_symbol,
            target_parameter,
            conversion_requested,
            provider_scope,
        } => {
            if !supported_currency(&target_symbol) {
                unsupported_currency(&target_symbol, locale)
            } else if provider_scope == Some(ProviderScope::Stock) {
                if conversion_requested {
                    stock_conversion_error(&query, locale)
                } else {
                    stock_only(
                        &query,
                        timeframe.as_deref(),
                        locale,
                        stocks,
                        &mut diagnostics,
                        true,
                        &mut chart,
                        &mut selection,
                    )
                }
            } else {
                assets(
                    &query,
                    &target_symbol,
                    &target_parameter,
                    timeframe.as_deref(),
                    conversion_requested,
                    command == MarketPriceCommand::CryptoOnly
                        || provider_scope == Some(ProviderScope::Crypto),
                    locale,
                    crypto,
                    stocks,
                    &mut diagnostics,
                    &mut no_assets_found,
                    &mut chart,
                    &mut selection,
                )
            }
        }
    };
    MarketPriceExecution {
        chart,
        selection,
        no_assets_found,
        text: rendered,
        diagnostics,
    }
}

pub fn execute_market_price_candidate<C: CryptoMarketProvider>(
    candidate: &MarketCandidate,
    timeframe: Option<&str>,
    target_symbol: &str,
    target_parameter: &str,
    conversion: Option<&MarketConversion>,
    locale: Locale,
    crypto: &mut C,
) -> MarketPriceExecution {
    let mut diagnostics = Vec::new();
    let assets = match crypto.quotes_by_id(std::slice::from_ref(&candidate.id), target_parameter) {
        Ok(assets) => assets,
        Err(error) => {
            diagnostics.push(format!("CoinMarketCap identity quote: {error}"));
            return MarketPriceExecution {
                chart: None,
                selection: None,
                no_assets_found: true,
                text: quote_unavailable(&candidate.symbol, locale),
                diagnostics,
            };
        }
    };
    let Some(mut asset) = assets.into_iter().find(|asset| asset.id == candidate.id) else {
        return MarketPriceExecution {
            chart: None,
            selection: None,
            no_assets_found: true,
            text: quote_unavailable(&candidate.symbol, locale),
            diagnostics,
        };
    };
    if asset.symbol.is_empty() {
        asset.symbol.clone_from(&candidate.symbol);
    }
    if asset.name.is_empty() {
        asset.name.clone_from(&candidate.name);
    }
    if asset.slug.is_empty() {
        asset.slug.clone_from(&candidate.slug);
    }
    add_missing_contracts(&mut asset.contracts, candidate.contracts.iter().cloned());
    let Some(_quote) = asset
        .quotes
        .get(target_parameter)
        .filter(|quote| quote.is_usable())
    else {
        return MarketPriceExecution {
            chart: None,
            selection: None,
            no_assets_found: true,
            text: quote_unavailable(&asset.symbol, locale),
            diagnostics,
        };
    };
    let text = conversion.map_or_else(
        || {
            format_assets_with_timeframe(
                std::slice::from_ref(&asset),
                target_symbol,
                target_parameter,
                timeframe,
            )
        },
        |conversion| format_selected_conversion(&asset, target_parameter, conversion),
    );
    let chart = conversion.is_none().then(|| MarketChart {
        timeframe: timeframe.map(str::to_owned),
        symbol: asset.symbol.clone(),
        name: asset.name.clone(),
        yahoo_symbol: verified_yahoo_symbol(&asset).unwrap_or_default(),
        token: asset.contracts.first().cloned(),
        candidate: Some(market_candidate(
            &asset,
            target_symbol,
            target_parameter,
            timeframe,
        )),
    });
    MarketPriceExecution {
        chart,
        selection: None,
        no_assets_found: false,
        text,
        diagnostics,
    }
}

/// Resolve a stock candidate selected from a mixed crypto/stock menu.
pub fn execute_stock_candidate<S: UnifiedStockProvider>(
    candidate: &MarketCandidate,
    timeframe: Option<&str>,
    locale: Locale,
    stocks: &mut S,
) -> MarketPriceExecution {
    let symbol = candidate
        .id
        .strip_prefix("stock:")
        .unwrap_or(&candidate.symbol);
    let mut diagnostics = Vec::new();
    let rows = match stocks.lookup_exact_with_timeframe(symbol, timeframe) {
        Ok(Some(rows)) => rows,
        Ok(None) => Vec::new(),
        Err(error) => {
            diagnostics.push(format!("stock candidate lookup: {error}"));
            Vec::new()
        }
    };
    let quote = rows
        .iter()
        .filter_map(|(_, quote)| quote.as_ref())
        .find(|quote| quote.symbol.eq_ignore_ascii_case(symbol))
        .cloned();
    let Some(quote) = quote else {
        diagnostics.push(format!("stock candidate identity unavailable: {symbol}"));
        return MarketPriceExecution {
            chart: None,
            selection: None,
            no_assets_found: true,
            text: quote_unavailable(&candidate.symbol, locale),
            diagnostics,
        };
    };
    MarketPriceExecution {
        chart: Some(stock_chart(&quote, timeframe)),
        selection: None,
        no_assets_found: false,
        text: format_stocks(std::slice::from_ref(&quote), timeframe),
        diagnostics,
    }
}

#[allow(clippy::too_many_arguments)]
fn assets<C: CryptoMarketProvider, S: UnifiedStockProvider>(
    raw_query: &str,
    target_symbol: &str,
    target_parameter: &str,
    timeframe: Option<&str>,
    conversion_requested: bool,
    crypto_only: bool,
    locale: Locale,
    crypto: &mut C,
    stocks: &mut S,
    diagnostics: &mut Vec<String>,
    no_assets_found: &mut bool,
    chart: &mut Option<MarketChart>,
    selection_result: &mut Option<MarketSelection>,
) -> String {
    let listed = match crypto.listings(target_parameter) {
        Ok(rows) => rows,
        Err(error) => {
            diagnostics.push(format!("CoinMarketCap listings: {error}"));
            if !crypto_only && !contains_unambiguous_crypto_symbol(raw_query) {
                let stock = stock_only(
                    raw_query,
                    timeframe,
                    locale,
                    stocks,
                    diagnostics,
                    false,
                    chart,
                    selection_result,
                );
                if !stock.is_empty() {
                    if conversion_requested {
                        *chart = None;
                        return stock_conversion_error(raw_query, locale);
                    }
                    return stock;
                }
            }
            // A provider outage must not substitute a DEX namesake for a known native coin.
            *no_assets_found = !contains_unambiguous_crypto_symbol(raw_query);
            return load_error(locale);
        }
    };
    let mut selection = select_assets(raw_query, &listed);
    canonicalize_rows(&mut selection.rows, &selection.requested);
    retain_usable_quotes(&mut selection.rows, target_parameter, diagnostics);
    selection.count = selection.count.min(selection.rows.len());
    let canonical_ids = missing_canonical_ids(&selection.rows, &selection.requested);
    if !canonical_ids.is_empty() {
        let mut fetched = crypto
            .quotes_by_id(&canonical_ids, target_parameter)
            .unwrap_or_else(|error| {
                diagnostics.push(format!("CoinMarketCap canonical identity quotes: {error}"));
                Vec::new()
            });
        fetched.retain(|asset| canonical_ids.iter().any(|id| id == &asset.id));
        merge_assets(&mut selection.rows, fetched);
        canonicalize_rows(&mut selection.rows, &selection.requested);
        retain_usable_quotes(&mut selection.rows, target_parameter, diagnostics);
    }
    let missing = missing_tokens(&selection.rows, &selection.requested);
    let mut symbol_requests = missing
        .iter()
        .filter(|token| canonical_id_for_token(token).is_none())
        .cloned()
        .collect::<Vec<_>>();
    symbol_requests.extend(explicit_symbol_requests(raw_query, &listed));
    symbol_requests.sort();
    symbol_requests.dedup();
    if !symbol_requests.is_empty() {
        let mut fetched = crypto
            .quotes(&symbol_requests, target_parameter, false)
            .unwrap_or_else(|error| {
                diagnostics.push(format!("CoinMarketCap symbol quotes: {error}"));
                Vec::new()
            });
        retain_requested_symbols(&mut fetched, &symbol_requests);
        merge_assets(&mut selection.rows, fetched);
    }
    let still_missing =
        missing_usable_tokens(&selection.rows, &selection.requested, target_parameter);
    let single_token = raw_query
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .count()
        == 1;
    let slug_requests = explicit_slug_requests(raw_query, &listed)
        .into_iter()
        .collect::<HashSet<_>>();
    if single_token {
        let slugs = still_missing
            .iter()
            .filter(|token| {
                token.len() > 3 && canonical_id_for_token(token).is_none() && {
                    let listed_identity = listed
                        .iter()
                        .any(|asset| asset_tokens(asset).iter().any(|known| known == *token));
                    slug_requests.contains(*token) || !listed_identity
                }
            })
            .map(|token| token.to_lowercase())
            .collect::<Vec<_>>();
        if !slugs.is_empty() {
            let mut slug_fetched = crypto
                .quotes(&slugs, target_parameter, true)
                .unwrap_or_else(|error| {
                    diagnostics.push(format!("CoinMarketCap slug quotes: {error}"));
                    Vec::new()
                });
            retain_requested_slugs(&mut slug_fetched, &still_missing);
            merge_assets(&mut selection.rows, slug_fetched);
        }
    }
    canonicalize_rows(&mut selection.rows, &selection.requested);
    unique_assets(&mut selection.rows);
    retain_usable_quotes(&mut selection.rows, target_parameter, diagnostics);
    selection.count = if selection.explicit_requested.is_empty() {
        selection.count.min(selection.rows.len())
    } else {
        selection.rows.len()
    };
    let mut unresolved = missing_tokens(&selection.rows, &selection.explicit_requested);
    let mut stock_quotes = Vec::new();
    let stock_probe_for_collision = !raw_query.contains(',')
        && selection.explicit_requested.len() == 1
        && !contains_unambiguous_crypto_symbol(raw_query);
    if !crypto_only && (!unresolved.is_empty() || stock_probe_for_collision) {
        let stock_query = if unresolved.is_empty() {
            raw_query.to_owned()
        } else {
            stock_fallback_query(raw_query, &selection, &unresolved)
        };
        match stocks.lookup_with_timeframe(&stock_query, timeframe) {
            Ok(Some(resolved)) => {
                let quotes = unique_stock_quotes(
                    resolved
                        .iter()
                        .filter_map(|(_, quote)| quote.clone())
                        .collect::<Vec<_>>(),
                );
                if !quotes.is_empty() {
                    unresolved = resolved
                        .iter()
                        .filter(|(_, quote)| quote.is_none())
                        .map(|(query, _)| query.to_uppercase())
                        .collect();
                    stock_quotes = quotes;
                }
            }
            Ok(None) => {}
            Err(error) => diagnostics.push(format!("stock fallback: {error}")),
        }
    }
    // A unique company-name match must not be shadowed by a similarly named
    // cryptocurrency. Multiple stock listings remain selectable instead of
    // being collapsed into an arbitrary exchange.
    if !crypto_only
        && selection.requested.len() == 1
        && !selection.rows.is_empty()
        && !contains_unambiguous_crypto_symbol(raw_query)
        && let [quote] = stock_quotes.as_slice()
        && company_matches(raw_query, quote)
        && !quote
            .symbol
            .eq_ignore_ascii_case(raw_query.trim().trim_start_matches('$'))
    {
        if conversion_requested {
            return stock_conversion_error(raw_query, locale);
        }
        *chart = Some(stock_chart(quote, timeframe));
        return format_stocks(std::slice::from_ref(quote), timeframe);
    }
    let stock_search_is_ambiguous = stock_quotes.len() > 1;
    if !raw_query.contains(',')
        && (selection.explicit_requested.len() == 1 || stock_search_is_ambiguous)
        && !conversion_requested
        && unresolved.is_empty()
        && selection.rows.len() + stock_quotes.len() > 1
    {
        let mut ranked_assets = selection.rows.iter().collect::<Vec<_>>();
        ranked_assets.sort_by(|left, right| compare_market_assets(left, right, target_parameter));
        stock_quotes.sort_by(|left, right| compare_stock_quotes(raw_query, left, right));
        let mut ranked = ranked_assets
            .into_iter()
            .map(|asset| {
                (
                    crypto_likelihood(raw_query, asset, target_parameter),
                    market_candidate(asset, target_symbol, target_parameter, timeframe),
                )
            })
            .chain(stock_quotes.iter().map(|quote| {
                (
                    stock_likelihood(raw_query, quote),
                    market_stock_candidate(quote, timeframe),
                )
            }))
            .collect::<Vec<_>>();
        // A stable sort keeps each kind's own order within a tier.
        ranked.sort_by_key(|(likelihood, _)| *likelihood);
        let mut candidates = ranked
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect::<Vec<_>>();
        candidates.truncate(10);
        *selection_result = Some(MarketSelection {
            query: raw_query.to_owned(),
            timeframe: timeframe.map(str::to_owned),
            target_symbol: target_symbol.to_owned(),
            target_parameter: target_parameter.to_owned(),
            conversion: None,
            candidates,
        });
        return String::new();
    }
    if !conversion_requested
        && selection.rows.len() + stock_quotes.len() == 1
        && unresolved.is_empty()
    {
        *chart = if let Some(asset) = selection.rows.first() {
            Some(MarketChart {
                timeframe: timeframe.map(str::to_owned),
                symbol: asset.symbol.clone(),
                name: asset.name.clone(),
                yahoo_symbol: verified_yahoo_symbol(asset).unwrap_or_default(),
                token: asset.contracts.first().cloned(),
                candidate: Some(market_candidate(
                    asset,
                    target_symbol,
                    target_parameter,
                    timeframe,
                )),
            })
        } else {
            stock_quotes
                .first()
                .map(|quote| stock_chart(quote, timeframe))
        };
    }
    if !stock_quotes.is_empty() && conversion_requested {
        *chart = None;
        let error = stock_conversion_error(
            &stock_quotes
                .iter()
                .map(|quote| quote.symbol.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            locale,
        );
        let crypto_text = format_assets_with_timeframe(
            &selection.rows[..selection.rows.len().min(selection.count)],
            target_symbol,
            target_parameter,
            timeframe,
        );
        return if crypto_text.is_empty() {
            error
        } else {
            format!("{crypto_text}\n{error}")
        };
    }
    if unresolved.is_empty() && selection.rows.is_empty() && stock_quotes.is_empty() {
        return String::new();
    }
    if !unresolved.is_empty() && selection.rows.is_empty() && stock_quotes.is_empty() {
        *no_assets_found = true;
        return missing_assets(&unresolved, locale);
    }
    let mut parts = Vec::new();
    let crypto_text = format_assets_with_timeframe(
        &selection.rows[..selection.rows.len().min(selection.count)],
        target_symbol,
        target_parameter,
        timeframe,
    );
    if !crypto_text.is_empty() {
        parts.push(crypto_text);
    }
    let stock_text = format_stocks(&stock_quotes, timeframe);
    if !stock_text.is_empty() {
        parts.push(stock_text);
    }
    if !unresolved.is_empty() {
        parts.push(missing_assets(&unresolved, locale));
    }
    parts.join("\n")
}

fn contains_unambiguous_crypto_symbol(query: &str) -> bool {
    query
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .map(normalized)
        .any(|token| {
            UNAMBIGUOUS_CRYPTO_SYMBOLS.contains(&token.as_str())
                || canonical_id_for_token(&token).is_some()
                || STABLECOINS.contains(&token.as_str())
                || matches!(token.as_str(), "STABLES" | "STABLECOINS")
        })
}

fn canonical_id_for_token(token: &str) -> Option<&'static str> {
    match normalized(token).as_str() {
        "BTC" | "BITCOIN" | "SATS" => Some("1"),
        "LTC" | "LITECOIN" => Some("2"),
        "XRP" => Some("52"),
        "DOGE" | "DOGECOIN" => Some("74"),
        "XMR" | "MONERO" => Some("328"),
        "ETH" | "ETHEREUM" => Some("1027"),
        "BNB" => Some("1839"),
        "SOL" | "SOLANA" => Some("5426"),
        "ADA" | "CARDANO" => Some("2010"),
        "TRX" | "TRON" => Some("1958"),
        "BCH" => Some("1831"),
        "LINK" | "CHAINLINK" => Some("1975"),
        "MATIC" | "POLYGON" => Some("3890"),
        "DOT" | "POLKADOT" => Some("6636"),
        "UNI" | "UNISWAP" => Some("7083"),
        "AVAX" | "AVALANCHE" => Some("5805"),
        "SHIB" | "SHIBAINU" => Some("5994"),
        _ => None,
    }
}

fn canonicalize_rows(rows: &mut Vec<CryptoAsset>, requested: &[String]) {
    let canonical = requested
        .iter()
        .filter_map(|token| canonical_id_for_token(token).map(|id| (token, id)))
        .collect::<HashMap<_, _>>();
    if canonical.is_empty() {
        return;
    }
    rows.retain(|asset| {
        !asset_tokens(asset)
            .iter()
            .any(|token| canonical.contains_key(token))
            || canonical.values().any(|id| *id == asset.id.as_str())
    });
}

fn missing_canonical_ids(rows: &[CryptoAsset], requested: &[String]) -> Vec<String> {
    let present = rows
        .iter()
        .filter_map(|asset| (!asset.id.is_empty()).then_some(asset.id.as_str()))
        .collect::<HashSet<_>>();
    let mut ids = requested
        .iter()
        .filter_map(|token| canonical_id_for_token(token))
        .filter(|id| !present.contains(id))
        .map(str::to_owned)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    ids.sort();
    ids
}

fn explicit_symbol_requests(raw_query: &str, listed: &[CryptoAsset]) -> Vec<String> {
    let mut seen = HashSet::new();
    raw_query
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .filter_map(|raw| {
            let token = normalized(raw);
            if token.is_empty() || canonical_id_for_token(&token).is_some() {
                return None;
            }
            let exact_symbol = listed
                .iter()
                .any(|asset| normalized(&asset.symbol) == token);
            if raw.trim_start().starts_with('$') || exact_symbol {
                seen.insert(token.clone()).then_some(token)
            } else {
                None
            }
        })
        .collect()
}

fn explicit_slug_requests(raw_query: &str, listed: &[CryptoAsset]) -> Vec<String> {
    let mut seen = HashSet::new();
    raw_query
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .filter_map(|raw| {
            let token = normalized(raw);
            if token.len() <= 3
                || raw.trim_start().starts_with('$')
                || canonical_id_for_token(&token).is_some()
                || listed
                    .iter()
                    .any(|asset| normalized(&asset.symbol) == token)
            {
                return None;
            }
            let exact_identity = listed
                .iter()
                .any(|asset| normalized(&asset.name) == token || normalized(&asset.slug) == token);
            exact_identity.then(|| seen.insert(token.clone()).then_some(token))?
        })
        .collect()
}

struct Selection {
    rows: Vec<CryptoAsset>,
    count: usize,
    requested: Vec<String>,
    explicit_requested: Vec<String>,
}

fn select_assets(text: &str, listed: &[CryptoAsset]) -> Selection {
    let top_n = requested_count(text);
    if !text.chars().any(char::is_alphabetic) {
        return Selection {
            rows: listed.to_vec(),
            count: if top_n == 0 { 10 } else { top_n },
            requested: Vec::new(),
            explicit_requested: Vec::new(),
        };
    }
    let single = normalized(text);
    if !text.contains(',') {
        let exact_matches = listed
            .iter()
            .filter(|asset| {
                normalized(&asset.symbol) == single
                    || normalized(&asset.name) == single
                    || normalized(&asset.slug) == single
            })
            .collect::<Vec<_>>();
        let exact_symbol_matches = listed
            .iter()
            .filter(|asset| normalized(&asset.symbol) == single)
            .collect::<Vec<_>>();
        // Canonical native symbols have an established interpretation. Keep
        // the existing preference for those names while exposing genuinely
        // ambiguous tickers (such as LIBRA) to the selection UI.
        if contains_unambiguous_crypto_symbol(text)
            && let Some(asset) = canonical_id_for_token(&single)
                .and_then(|id| exact_matches.iter().find(|asset| asset.id == id))
                .or_else(|| exact_matches.first())
        {
            return Selection {
                rows: vec![(*asset).clone()],
                count: 1,
                requested: vec![single.clone()],
                explicit_requested: vec![single],
            };
        }
        // A single top-list symbol is not proof that the ticker is unique:
        // CMC's symbol endpoint can contain lower-ranked namesakes.  Let the
        // caller perform that discovery before deciding whether to show one
        // quote or an identity menu.  Exact names/slugs remain direct when
        // they do not also collide with a ticker.
        if exact_symbol_matches.is_empty()
            && let [asset] = exact_matches.as_slice()
        {
            return Selection {
                rows: vec![(*asset).clone()],
                count: 1,
                requested: vec![single.clone()],
                explicit_requested: vec![single],
            };
        }
    }
    let raw_tokens = text
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    let coins = expand_tokens(&raw_tokens);
    let explicit_requested = fallback_tokens(&coins[..raw_tokens.len().min(coins.len())]);
    let requested = fallback_tokens(&coins);
    let requested_set = coins.iter().cloned().collect::<HashSet<_>>();
    let mut rows = Vec::new();
    let mut identities = HashSet::new();
    for (index, coin) in listed.iter().enumerate() {
        let symbol = normalized(&coin.symbol);
        let exact_symbol = requested_set.contains(&symbol);
        if !exact_symbol && index >= top_n {
            continue;
        }
        let identity = if coin.id.is_empty() {
            symbol.clone()
        } else {
            coin.id.clone()
        };
        if identities.insert(identity) {
            rows.push(coin.clone());
        }
    }
    let count = if rows.is_empty() && explicit_requested.is_empty() {
        0
    } else {
        rows.len()
    };
    Selection {
        rows,
        count,
        requested,
        explicit_requested,
    }
}

fn expand_tokens(tokens: &[&str]) -> Vec<String> {
    let mut result = tokens
        .iter()
        .map(|token| normalized(token))
        .collect::<Vec<_>>();
    if result
        .iter()
        .any(|token| token == "STABLES" || token == "STABLECOINS")
    {
        result.extend(STABLECOINS.iter().map(|token| (*token).to_owned()));
    }
    result
}

fn fallback_tokens(tokens: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    tokens
        .iter()
        .filter(|token| token.as_str() != "STABLES" && token.as_str() != "STABLECOINS")
        .filter(|token| token.parse::<u64>().is_err())
        .filter(|token| seen.insert((*token).clone()))
        .cloned()
        .collect()
}

fn asset_tokens(asset: &CryptoAsset) -> [String; 3] {
    [
        normalized(&asset.symbol),
        normalized(&asset.name),
        normalized(&asset.slug),
    ]
}

fn missing_tokens(rows: &[CryptoAsset], requested: &[String]) -> Vec<String> {
    let matched = rows.iter().flat_map(asset_tokens).collect::<HashSet<_>>();
    requested
        .iter()
        .filter(|token| {
            !matched.contains(*token)
                && canonical_id_for_token(token)
                    .is_none_or(|id| !rows.iter().any(|asset| asset.id == id))
        })
        .cloned()
        .collect()
}

fn missing_usable_tokens(
    rows: &[CryptoAsset],
    requested: &[String],
    parameter: &str,
) -> Vec<String> {
    let matched = rows
        .iter()
        .filter(|asset| {
            asset
                .quotes
                .get(parameter)
                .is_some_and(CryptoQuote::is_usable)
        })
        .flat_map(asset_tokens)
        .collect::<HashSet<_>>();
    requested
        .iter()
        .filter(|token| {
            !matched.contains(*token)
                && canonical_id_for_token(token).is_none_or(|id| {
                    !rows.iter().any(|asset| {
                        asset.id == id
                            && asset
                                .quotes
                                .get(parameter)
                                .is_some_and(CryptoQuote::is_usable)
                    })
                })
        })
        .cloned()
        .collect()
}

fn retain_requested_symbols(rows: &mut Vec<CryptoAsset>, requested: &[String]) {
    let requested = requested.iter().collect::<HashSet<_>>();
    rows.retain(|asset| requested.contains(&normalized(&asset.symbol)));
}

fn retain_requested_slugs(rows: &mut Vec<CryptoAsset>, requested: &[String]) {
    let requested = requested.iter().collect::<HashSet<_>>();
    rows.retain(|asset| requested.contains(&normalized(&asset.slug)));
}

fn unique_assets(rows: &mut Vec<CryptoAsset>) {
    let mut unique = Vec::with_capacity(rows.len());
    for asset in rows.drain(..) {
        if let Some(existing) = unique.iter_mut().find(|existing: &&mut CryptoAsset| {
            !asset.id.is_empty() && existing.id == asset.id
                || asset.id.is_empty()
                    && existing.id.is_empty()
                    && existing.symbol == asset.symbol
                    && existing.slug == asset.slug
        }) {
            merge_asset(existing, asset);
        } else {
            unique.push(asset);
        }
    }
    *rows = unique;
}

fn merge_asset(existing: &mut CryptoAsset, incoming: CryptoAsset) {
    if existing.symbol.is_empty() {
        existing.symbol = incoming.symbol.clone();
    }
    if existing.name.is_empty() {
        existing.name = incoming.name.clone();
    }
    if existing.slug.is_empty() {
        existing.slug = incoming.slug.clone();
    }
    for (currency, incoming_quote) in incoming.quotes {
        let Some(existing_quote) = existing.quotes.get_mut(&currency) else {
            existing.quotes.insert(currency, incoming_quote);
            continue;
        };
        if !existing_quote.is_usable() && incoming_quote.is_usable() {
            existing_quote.price = incoming_quote.price;
        }
        if incoming_quote.market_cap.is_some() {
            existing_quote.market_cap = incoming_quote.market_cap;
        }
        if incoming_quote.volume_24h.is_some() {
            existing_quote.volume_24h = incoming_quote.volume_24h;
        }
        if incoming_quote.percent_change_1h.is_some() {
            existing_quote.percent_change_1h = incoming_quote.percent_change_1h;
        }
        if incoming_quote.percent_change_24h.is_some() {
            existing_quote.percent_change_24h = incoming_quote.percent_change_24h;
        }
        if incoming_quote.percent_change_7d.is_some() {
            existing_quote.percent_change_7d = incoming_quote.percent_change_7d;
        }
        if incoming_quote.percent_change_30d.is_some() {
            existing_quote.percent_change_30d = incoming_quote.percent_change_30d;
        }
    }
    add_missing_contracts(&mut existing.contracts, incoming.contracts);
}

/// Adds contracts not already listed; addresses compare case-insensitively.
fn add_missing_contracts(
    contracts: &mut Vec<TokenAddress>,
    incoming: impl IntoIterator<Item = TokenAddress>,
) {
    for contract in incoming {
        if !contracts.iter().any(|known| {
            known.chain_id == contract.chain_id
                && known.network == contract.network
                && known.address.eq_ignore_ascii_case(&contract.address)
        }) {
            contracts.push(contract);
        }
    }
}

fn merge_assets(rows: &mut Vec<CryptoAsset>, incoming: Vec<CryptoAsset>) {
    for asset in incoming {
        if let Some(existing) = rows.iter_mut().find(|existing| {
            !asset.id.is_empty() && existing.id == asset.id
                || asset.id.is_empty()
                    && existing.id.is_empty()
                    && existing.symbol == asset.symbol
                    && existing.slug == asset.slug
        }) {
            merge_asset(existing, asset);
        } else {
            rows.push(asset);
        }
    }
}

fn retain_usable_quotes(
    rows: &mut Vec<CryptoAsset>,
    parameter: &str,
    diagnostics: &mut Vec<String>,
) {
    let unusable = rows
        .iter()
        .filter(|asset| {
            !asset
                .quotes
                .get(parameter)
                .is_some_and(CryptoQuote::is_usable)
        })
        .map(|asset| asset.symbol.clone())
        .collect::<Vec<_>>();
    if unusable.is_empty() {
        return;
    }
    diagnostics.push(format!(
        "CoinMarketCap rows without a usable {parameter} quote: {}",
        unusable.join(", ")
    ));
    rows.retain(|asset| {
        asset
            .quotes
            .get(parameter)
            .is_some_and(CryptoQuote::is_usable)
    });
}

fn stock_fallback_query(raw: &str, selection: &Selection, unresolved: &[String]) -> String {
    if selection.rows.is_empty() && !raw.contains(',') && unresolved.len() > 1 {
        return raw.to_owned();
    }
    if !raw.contains(',') {
        return unresolved.join(",");
    }
    // Every unresolved token comes from splitting this same raw query, so at
    // least one comma-separated segment always contains it.
    let unresolved = unresolved.iter().cloned().collect::<HashSet<_>>();
    raw.split(',')
        .map(str::trim)
        .filter(|segment| {
            let tokens = expand_tokens(&segment.split_whitespace().collect::<Vec<_>>());
            tokens.iter().any(|token| unresolved.contains(token))
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn convert_amount<C: CryptoMarketProvider>(
    request: &AmountConversion,
    locale: Locale,
    crypto: &mut C,
    diagnostics: &mut Vec<String>,
    no_assets_found: &mut bool,
    selection_result: &mut Option<MarketSelection>,
) -> String {
    if !supported_currency(&request.target_symbol) {
        return unsupported_currency(&request.target_symbol, locale);
    }
    let listed = match crypto.listings(&request.target_parameter) {
        Ok(rows) => rows,
        Err(error) => {
            diagnostics.push(format!("CoinMarketCap conversion listings: {error}"));
            *no_assets_found = true;
            return load_error(locale);
        }
    };
    let direct = conversion_candidates(
        listed,
        &request.source_symbol,
        &request.target_parameter,
        crypto,
        diagnostics,
    );
    if !direct.is_empty() {
        return format_or_select_conversion(
            request,
            &direct,
            false,
            &request.target_symbol,
            &request.target_parameter,
            selection_result,
        );
    }
    let source_parameter = price_query_parameter(&request.source_symbol);
    let reversed = match crypto.listings(&source_parameter) {
        Ok(rows) => rows,
        Err(error) => {
            diagnostics.push(format!(
                "CoinMarketCap reverse conversion listings: {error}"
            ));
            *no_assets_found = true;
            return load_error(locale);
        }
    };
    let reversed = conversion_candidates(
        reversed,
        &request.target_symbol,
        &source_parameter,
        crypto,
        diagnostics,
    );
    if reversed.is_empty() {
        *no_assets_found = true;
        unsupported_pair(locale)
    } else {
        format_or_select_conversion(
            request,
            &reversed,
            true,
            &request.source_symbol,
            &source_parameter,
            selection_result,
        )
    }
}

fn conversion_candidates<C: CryptoMarketProvider>(
    listed: Vec<CryptoAsset>,
    token: &str,
    currency: &str,
    crypto: &mut C,
    diagnostics: &mut Vec<String>,
) -> Vec<CryptoAsset> {
    let token = normalized(token);
    let canonical_id = canonical_id_for_token(&token);
    let has_exact_symbol = listed
        .iter()
        .any(|asset| normalized(&asset.symbol) == token);
    let mut candidates = listed
        .into_iter()
        .filter(|asset| {
            if let Some(id) = canonical_id {
                return asset.id == id;
            }
            if has_exact_symbol {
                normalized(&asset.symbol) == token
            } else {
                normalized(&asset.name) == token || normalized(&asset.slug) == token
            }
        })
        .collect::<Vec<_>>();
    if canonical_id.is_some() || has_exact_symbol || candidates.is_empty() {
        let mut fetched = if let Some(id) = canonical_id {
            crypto
                .quotes_by_id(&[id.to_owned()], currency)
                .unwrap_or_else(|error| {
                    diagnostics.push(format!("CoinMarketCap conversion identity quotes: {error}"));
                    Vec::new()
                })
        } else {
            crypto
                .quotes(std::slice::from_ref(&token), currency, false)
                .unwrap_or_else(|error| {
                    diagnostics.push(format!("CoinMarketCap conversion symbol quotes: {error}"));
                    Vec::new()
                })
        };
        if canonical_id.is_some() {
            fetched.retain(|asset| canonical_id == Some(asset.id.as_str()));
        } else {
            retain_requested_symbols(&mut fetched, std::slice::from_ref(&token));
        }
        merge_assets(&mut candidates, fetched);
    }
    candidates.retain(|asset| {
        asset
            .quotes
            .get(currency)
            .is_some_and(CryptoQuote::is_usable)
    });
    unique_assets(&mut candidates);
    candidates
}

#[allow(clippy::too_many_arguments)]
fn format_or_select_conversion(
    request: &AmountConversion,
    candidates: &[CryptoAsset],
    reverse: bool,
    display_currency: &str,
    quote_parameter: &str,
    selection_result: &mut Option<MarketSelection>,
) -> String {
    // Callers only pass non-empty candidate lists.
    if let [asset] = candidates {
        let conversion = MarketConversion {
            amount: trimmed(request.amount, 8),
            source_symbol: request.source_symbol.clone(),
            target_symbol: request.target_symbol.clone(),
            reverse,
        };
        return format_selected_conversion(asset, quote_parameter, &conversion);
    }
    let mut market_candidates = candidates
        .iter()
        .map(|asset| market_candidate(asset, display_currency, quote_parameter, None))
        .collect::<Vec<_>>();
    market_candidates.sort_by(|left, right| {
        left.name
            .to_ascii_lowercase()
            .cmp(&right.name.to_ascii_lowercase())
            .then_with(|| left.id.cmp(&right.id))
    });
    market_candidates.truncate(10);
    *selection_result = Some(MarketSelection {
        query: format!(
            "{} {} {}",
            request.amount, request.source_symbol, request.target_symbol
        ),
        timeframe: None,
        target_symbol: request.target_symbol.clone(),
        target_parameter: quote_parameter.to_owned(),
        conversion: Some(MarketConversion {
            amount: trimmed(request.amount, 8),
            source_symbol: request.source_symbol.clone(),
            target_symbol: request.target_symbol.clone(),
            reverse,
        }),
        candidates: market_candidates,
    });
    String::new()
}

fn quote_change_for_timeframe<'a>(
    quote: &CryptoQuote,
    timeframe: Option<&'a str>,
) -> (Option<f64>, &'a str) {
    match timeframe {
        Some("1h") => (quote.percent_change_1h, "1h"),
        Some("24h") => (quote.percent_change_24h, "24h"),
        Some("7d") => (quote.percent_change_7d, "7d"),
        Some("30d") => (quote.percent_change_30d, "30d"),
        Some(period) => (None, period),
        None => (quote.percent_change_24h, "24h"),
    }
}

fn format_assets_with_timeframe(
    rows: &[CryptoAsset],
    display: &str,
    parameter: &str,
    timeframe: Option<&str>,
) -> String {
    rows.iter()
        .filter_map(|asset| {
            let quote = asset
                .quotes
                .get(parameter)
                .filter(|quote| quote.is_usable())?;
            let price = quote.price
                * if display == "SATS" {
                    100_000_000.0
                } else {
                    1.0
                };
            let (change, period) = quote_change_for_timeframe(quote, timeframe);
            Some(crate::output_format::quote(
                &asset.symbol,
                price,
                display,
                change,
                period,
            ))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn compare_market_assets(
    left: &CryptoAsset,
    right: &CryptoAsset,
    quote_parameter: &str,
) -> Ordering {
    // Prefer established assets, then use trading activity when market-cap
    // data is tied or unavailable. Names and IDs only provide deterministic
    // ordering after the market signals are exhausted.
    let left_quote = left.quotes.get(quote_parameter);
    let right_quote = right.quotes.get(quote_parameter);
    compare_market_metric(
        left_quote.and_then(|quote| quote.market_cap),
        right_quote.and_then(|quote| quote.market_cap),
    )
    .then_with(|| {
        compare_market_metric(
            left_quote.and_then(|quote| quote.volume_24h),
            right_quote.and_then(|quote| quote.volume_24h),
        )
    })
    .then_with(|| {
        left.name
            .to_ascii_lowercase()
            .cmp(&right.name.to_ascii_lowercase())
    })
    .then_with(|| left.id.cmp(&right.id))
}

/// How a query names an asset: by its exact ticker, by its name, or only
/// loosely (a ticker or name that starts with the query).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QueryMatch {
    Ticker,
    Name,
    Loose,
}

/// The sort key that puts the asset a mixed query most likely means first.
/// A ticker or name match on a well-known asset wins: a coin worth at least
/// $1B, or a stock on its home listing (not OTC, not a foreign copy like
/// `TTWO.MX`). So `/p ANT` shows Anthropic before a small coin with the same
/// ticker, and `/p apple` shows AAPL before a token named APPLE. A coin wins
/// a tie with a stock.
type Likelihood = (bool, bool, QueryMatch, bool);

const WELL_KNOWN_COIN_MARKET_CAP: f64 = 1e9;

fn likelihood(query_match: QueryMatch, well_known: bool, is_stock: bool) -> Likelihood {
    (
        query_match == QueryMatch::Loose,
        !well_known,
        query_match,
        is_stock,
    )
}

fn crypto_likelihood(query: &str, asset: &CryptoAsset, quote_parameter: &str) -> Likelihood {
    let query = normalized(query);
    // A coin can match only one word of a longer query, as SKY does for
    // `sky harbour`.
    let query_match = if normalized(&asset.symbol) == query {
        QueryMatch::Ticker
    } else if normalized(&asset.name) == query || normalized(&asset.slug) == query {
        QueryMatch::Name
    } else {
        QueryMatch::Loose
    };
    let well_known = asset
        .quotes
        .get(quote_parameter)
        .and_then(|quote| quote.market_cap)
        .is_some_and(|market_cap| market_cap >= WELL_KNOWN_COIN_MARKET_CAP);
    likelihood(query_match, well_known, false)
}

fn stock_likelihood(query: &str, quote: &StockQuote) -> Likelihood {
    let ticker = normalized(query);
    let symbol = normalized(&quote.symbol);
    let (base, foreign) = symbol
        .split_once('.')
        .map_or((symbol.as_str(), false), |(base, _)| (base, true));
    let query_match = if base == ticker {
        QueryMatch::Ticker
    } else if company_matches(query, quote) {
        QueryMatch::Name
    } else {
        QueryMatch::Loose
    };
    let exchange = quote.exchange.to_ascii_lowercase();
    let over_the_counter = exchange.contains("otc") || exchange == "pnk";
    likelihood(query_match, !foreign && !over_the_counter, true)
}

fn compare_market_metric(left: Option<f64>, right: Option<f64>) -> Ordering {
    match (
        left.filter(|value| value.is_finite() && *value > 0.0),
        right.filter(|value| value.is_finite() && *value > 0.0),
    ) {
        (Some(left), Some(right)) => right.total_cmp(&left),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn market_candidate(
    asset: &CryptoAsset,
    display: &str,
    parameter: &str,
    timeframe: Option<&str>,
) -> MarketCandidate {
    let (price, change) = asset
        .quotes
        .get(parameter)
        .filter(|quote| quote.is_usable())
        .map(|quote| {
            let multiplier = if display == "SATS" {
                100_000_000.0
            } else {
                1.0
            };
            let (value, period) = quote_change_for_timeframe(quote, timeframe);
            let change = value.map_or_else(
                || format!("N/A {period}"),
                |value| format!("{}% {period}", signed_trimmed(value, 2)),
            );
            (trimmed(quote.price * multiplier, 12), change)
        })
        .unwrap_or_else(|| {
            let period = timeframe.unwrap_or("24h");
            ("N/A".to_owned(), format!("N/A {period}"))
        });
    MarketCandidate {
        id: asset.id.clone(),
        symbol: asset.symbol.clone(),
        name: asset.name.clone(),
        slug: asset.slug.clone(),
        price,
        change,
        currency: String::new(),
        exchange: String::new(),
        asset_type: String::new(),
        contracts: asset.contracts.clone(),
    }
}

fn market_stock_candidate(quote: &StockQuote, timeframe: Option<&str>) -> MarketCandidate {
    let period = timeframe.unwrap_or_else(|| crate::stocks::stock_change_period(quote));
    MarketCandidate {
        id: format!("stock:{}", quote.symbol),
        symbol: quote.symbol.clone(),
        name: quote.name.clone(),
        slug: quote.symbol.to_ascii_lowercase(),
        price: trimmed(quote.price, 12),
        change: format_stock_change(quote.variation, period),
        currency: quote.currency.clone(),
        exchange: quote.exchange.clone(),
        asset_type: if quote.asset_type.trim().is_empty() {
            "Equity".to_owned()
        } else {
            quote.asset_type.clone()
        },
        contracts: Vec::new(),
    }
}

fn format_selected_conversion(
    asset: &CryptoAsset,
    target_parameter: &str,
    conversion: &MarketConversion,
) -> String {
    let Some(amount) = conversion
        .amount
        .parse::<f64>()
        .ok()
        .filter(|amount| amount.is_finite() && *amount >= 0.0)
    else {
        return String::new();
    };
    let Some(quote) = asset
        .quotes
        .get(target_parameter)
        .filter(|quote| quote.is_usable())
    else {
        return String::new();
    };
    let source_amount = if conversion.source_symbol == "SATS" {
        amount / 100_000_000.0
    } else {
        amount
    };
    let target_amount = if conversion.reverse {
        source_amount / quote.price
    } else {
        source_amount * quote.price
    } * if conversion.target_symbol == "SATS" {
        100_000_000.0
    } else {
        1.0
    };
    if !target_amount.is_finite() {
        return String::new();
    }
    format!(
        "{} {} = {} {}",
        conversion.amount,
        conversion.source_symbol,
        trimmed(target_amount, 8),
        conversion.target_symbol
    )
}

fn verified_yahoo_symbol(asset: &CryptoAsset) -> Option<String> {
    let symbol = match asset.id.as_str() {
        "1" => "BTC-USD",
        "2" => "LTC-USD",
        "52" => "XRP-USD",
        "74" => "DOGE-USD",
        "328" => "XMR-USD",
        "1027" => "ETH-USD",
        "1831" => "BCH-USD",
        "1839" => "BNB-USD",
        "1958" => "TRX-USD",
        "1975" => "LINK-USD",
        "2010" => "ADA-USD",
        "3890" => "MATIC-USD",
        "5426" => "SOL-USD",
        "5805" => "AVAX-USD",
        "5994" => "SHIB-USD",
        "6636" => "DOT-USD",
        "7083" => "UNI-USD",
        _ => return None,
    };
    Some(symbol.to_owned())
}

fn compare_stock_quotes(query: &str, left: &StockQuote, right: &StockQuote) -> Ordering {
    let query_text = query;
    let query = normalized(query_text);
    let relevance =
        |quote: &StockQuote| {
            let symbol = normalized(&quote.symbol);
            if symbol == query {
                return 0;
            }
            if quote.symbol.rsplit_once('.').is_some_and(|(base, suffix)| {
                !base.is_empty() && !suffix.is_empty() && base == query
            }) {
                return 1;
            }
            if company_matches(query_text, quote) {
                return 2;
            }
            if !query.is_empty() && symbol.starts_with(&query) {
                return 3;
            }
            let name = quote.name.to_ascii_lowercase();
            let query_words = query.to_ascii_lowercase();
            if !query_words.is_empty() && name.starts_with(&query_words) {
                return 4;
            }
            if !query_words.is_empty() && name.contains(&query_words) {
                return 5;
            }
            6
        };
    relevance(left)
        .cmp(&relevance(right))
        .then_with(|| normalized(&left.symbol).cmp(&normalized(&right.symbol)))
        .then_with(|| left.exchange.cmp(&right.exchange))
        .then_with(|| left.asset_type.cmp(&right.asset_type))
        .then_with(|| left.name.cmp(&right.name))
}

#[allow(clippy::too_many_arguments)]
fn stock_only<S: UnifiedStockProvider>(
    query: &str,
    timeframe: Option<&str>,
    locale: Locale,
    stocks: &mut S,
    diagnostics: &mut Vec<String>,
    missing_error: bool,
    chart: &mut Option<MarketChart>,
    selection_result: &mut Option<MarketSelection>,
) -> String {
    if query.trim().is_empty() {
        return if missing_error {
            missing_assets(&[query.to_uppercase()], locale)
        } else {
            String::new()
        };
    }
    let resolved = match stocks.lookup_with_timeframe(query, timeframe) {
        Ok(Some(resolved)) => resolved,
        Ok(None) => Vec::new(),
        Err(error) => {
            diagnostics.push(format!("stock lookup: {error}"));
            Vec::new()
        }
    };
    let quotes = unique_stock_quotes(
        resolved
            .iter()
            .filter_map(|(_, quote)| quote.clone())
            .collect::<Vec<_>>(),
    );
    if quotes.len() > 1 && !query.contains(',') {
        let mut quotes = quotes;
        quotes.sort_by(|left, right| compare_stock_quotes(query, left, right));
        let mut candidates = quotes
            .iter()
            .map(|quote| market_stock_candidate(quote, timeframe))
            .collect::<Vec<_>>();
        candidates.truncate(10);
        *selection_result = Some(MarketSelection {
            query: query.to_owned(),
            timeframe: timeframe.map(str::to_owned),
            target_symbol: "USD".to_owned(),
            target_parameter: "USD".to_owned(),
            conversion: None,
            candidates,
        });
        return String::new();
    }
    if quotes.len() == 1 && resolved.iter().filter(|(_, quote)| quote.is_some()).count() == 1 {
        *chart = quotes.first().map(|quote| stock_chart(quote, timeframe));
    }
    let mut parts = Vec::new();
    let text = format_stocks(&quotes, timeframe);
    if !text.is_empty() {
        parts.push(text);
    }
    let missing = resolved
        .iter()
        .filter(|(_, quote)| quote.is_none())
        .map(|(query, _)| query.to_uppercase())
        .collect::<Vec<_>>();
    if missing_error && (!missing.is_empty() || quotes.is_empty()) {
        let missing = if missing.is_empty() {
            vec![query.to_uppercase()]
        } else {
            missing
        };
        parts.push(missing_assets(&missing, locale));
    }
    parts.join("\n")
}

fn unique_stock_quotes(quotes: Vec<StockQuote>) -> Vec<StockQuote> {
    let mut unique = Vec::with_capacity(quotes.len());
    for quote in quotes {
        let duplicate = unique.iter().any(|known: &StockQuote| {
            known.symbol.eq_ignore_ascii_case(&quote.symbol)
                && known.exchange.eq_ignore_ascii_case(&quote.exchange)
                && known.asset_type.eq_ignore_ascii_case(&quote.asset_type)
        });
        if !duplicate {
            unique.push(quote);
        }
    }
    unique
}

fn format_stocks(quotes: &[StockQuote], timeframe: Option<&str>) -> String {
    quotes
        .iter()
        .map(|quote| crate::stocks::render_stock_quote(&quote.symbol, quote, timeframe))
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_stock_change(variation: f64, period: &str) -> String {
    if variation.is_finite() {
        format!("{variation:+.2}% {period}")
    } else {
        format!("N/A {period}")
    }
}

fn requested_count(text: &str) -> usize {
    text.to_uppercase()
        .replace(' ', "")
        .split(',')
        .filter_map(|token| token.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map(|value| value.trunc() as usize)
        .max()
        .unwrap_or(0)
}

fn normalized(value: &str) -> String {
    value
        .to_uppercase()
        .replace(' ', "")
        .trim_start_matches('$')
        .to_owned()
}
fn supported_currency(value: &str) -> bool {
    SUPPORTED_CURRENCIES.contains(&value)
}
fn trimmed(value: f64, decimals: usize) -> String {
    format!("{value:.decimals$}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}
fn signed_trimmed(value: f64, decimals: usize) -> String {
    format!("{value:+.decimals$}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

fn invalid_timeframe(value: &str, locale: Locale) -> String {
    match locale {
        Locale::Es => format!(
            "No conozco el período '{value}'. Usá {} o N[h/d/w/m/mo/y]",
            TIMEFRAMES.join(", ")
        ),
        Locale::En => format!(
            "Unknown period '{value}'. Use {} or N[h/d/w/m/mo/y]",
            TIMEFRAMES.join(", ")
        ),
    }
}
fn unsupported_currency(value: &str, locale: Locale) -> String {
    match locale {
        Locale::Es => format!("No manejo la moneda {value}. Probá con USD, ARS o EUR"),
        Locale::En => format!("Unsupported currency: {value}. Try USD, ARS or EUR"),
    }
}
fn load_error(locale: Locale) -> String {
    match locale {
        Locale::Es => "No pude cargar los precios de crypto. Probá de nuevo",
        Locale::En => "I could not load crypto prices. Try again",
    }
    .to_owned()
}
fn unsupported_pair(locale: Locale) -> String {
    match locale {
        Locale::Es => "No laburo con esos ponzis, boludo",
        Locale::En => "I do not support that asset pair",
    }
    .to_owned()
}
fn missing_assets(values: &[String], locale: Locale) -> String {
    let values = values.join(", ");
    match locale {
        Locale::Es => format!(
            "No encontré estos activos: {values}. Probá con el nombre completo, el ticker con su mercado o el contrato"
        ),
        Locale::En => format!(
            "I could not find these assets: {values}. Try the full name, an exchange-qualified ticker or the contract"
        ),
    }
}

fn quote_unavailable(symbol: &str, locale: Locale) -> String {
    match locale {
        Locale::Es => format!("No pude conseguir una cotización para {symbol}"),
        Locale::En => format!("I could not get a quote for {symbol}"),
    }
}
fn stock_conversion_error(value: &str, locale: Locale) -> String {
    let value = value.to_uppercase();
    match locale {
        Locale::Es => format!("{value}: las acciones solo se cotizan en su moneda original"),
        Locale::En => format!("{value}: stocks are only quoted in their own currency"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coin(symbol: &str, price: f64) -> CryptoAsset {
        let id = match symbol {
            "BTC" => "1",
            "LTC" => "2",
            "XRP" => "52",
            "DOGE" => "74",
            "XMR" => "328",
            "ETH" => "1027",
            "BNB" => "1839",
            "SOL" => "5426",
            "ADA" => "2010",
            _ => symbol,
        };
        CryptoAsset {
            id: id.to_owned(),
            symbol: symbol.to_owned(),
            name: symbol.to_owned(),
            slug: symbol.to_lowercase(),
            quotes: HashMap::from([(
                "USD".to_owned(),
                CryptoQuote {
                    price,
                    market_cap: None,
                    volume_24h: None,
                    percent_change_1h: Some(1.0),
                    percent_change_24h: Some(2.5),
                    percent_change_7d: Some(7.0),
                    percent_change_30d: Some(30.0),
                },
            )]),
            contracts: Vec::new(),
        }
    }

    /// Moves the synthetic USD quote to another quote currency.
    fn rekey(mut asset: CryptoAsset, currency: &str) -> CryptoAsset {
        let quotes = std::mem::take(&mut asset.quotes);
        asset.quotes = quotes
            .into_values()
            .map(|quote| (currency.to_owned(), quote))
            .collect();
        asset
    }

    fn stock(symbol: &str) -> StockQuote {
        StockQuote {
            symbol: symbol.to_owned(),
            name: symbol.to_owned(),
            price: 123.45,
            currency: "USD".to_owned(),
            exchange: "Synthetic".to_owned(),
            asset_type: String::new(),
            variation: 1.25,
            change_window: crate::stocks::ChangeWindow::PreviousClose,
        }
    }

    fn listed_stock(symbol: &str, name: &str, exchange: &str, currency: &str) -> StockQuote {
        let mut quote = stock(symbol);
        quote.name = name.to_owned();
        quote.exchange = exchange.to_owned();
        quote.currency = currency.to_owned();
        quote.asset_type = "Equity".to_owned();
        quote
    }

    #[test]
    fn canonical_bitcoin_and_apple_beat_namesake_tokens() {
        let mut bitcoin = coin("BTC", 79_000.0);
        bitcoin.name = "Bitcoin".to_owned();
        bitcoin.slug = "bitcoin".to_owned();
        let result = execute_market_price_command(
            "bitcoin",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![bitcoin, coin("BITCOIN", 0.001)]], vec![]),
            &mut Stocks::default(),
        );
        assert!(result.text.starts_with("BTC:"));
        assert!(!result.text.contains("BITCOIN:"));
        assert_eq!(
            result
                .chart
                .as_ref()
                .map(|chart| chart.yahoo_symbol.as_str()),
            Some("BTC-USD")
        );
        let mut apple = stock("AAPL");
        apple.name = "Apple Inc.".to_owned();
        let result = execute_market_price_command(
            "apple",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![]], vec![vec![coin("APPLE", 0.00008273)]]),
            &mut stocks(vec![("apple".to_owned(), Some(apple))]),
        );
        assert!(result.text.starts_with("AAPL:"));
        assert!(!result.text.contains("APPLE:"));
        assert_eq!(
            result
                .chart
                .as_ref()
                .map(|chart| chart.yahoo_symbol.as_str()),
            Some("AAPL")
        );
    }

    #[test]
    fn empty_crypto_queries_return_the_provider_top_list_without_a_bitcoin_default() {
        let result = execute_market_price_command(
            "",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(
                vec![vec![coin("BTC", 50_000.0), coin("ETH", 2_500.0)]],
                Vec::new(),
            ),
            &mut Stocks::default(),
        );
        assert!(result.text.contains("BTC: 50000 USD"));
        assert!(result.text.contains("ETH: 2500 USD"));
        assert!(result.chart.is_none());
        assert!(!result.no_assets_found);
    }

    #[test]
    fn every_chart_period_uses_the_requested_change_period() {
        for period in ["1h", "2h", "7d", "1m", "1mo", "1w", "1y", "5y"] {
            let result = execute_market_price_command(
                &format!("btc {period}"),
                MarketPriceCommand::CryptoOnly,
                Locale::En,
                &mut Scripted::ok(vec![vec![coin("BTC", 50_000.0)]], Vec::new()),
                &mut Stocks::default(),
            );
            let expected = match period {
                "1h" => "BTC: 50000 USD (+1% 1h)".to_owned(),
                "7d" => "BTC: 50000 USD (+7% 7d)".to_owned(),
                _ => format!("BTC: 50000 USD (N/A {period})"),
            };
            assert_eq!(result.text, expected, "{period}");
            assert_eq!(
                result
                    .chart
                    .as_ref()
                    .and_then(|chart| chart.timeframe.as_deref()),
                Some(period),
                "{period}"
            );
        }
    }

    #[test]
    fn ambiguous_tickers_return_identity_candidates_instead_of_combined_quotes()
    -> Result<(), String> {
        let mut first = coin("LIBRA", 0.007);
        first.id = "1001".to_owned();
        first.name = "Libra Finance".to_owned();
        let mut second = coin("LIBRA", 0.00009);
        second.id = "1002".to_owned();
        second.name = "Libra Protocol".to_owned();
        let result = execute_market_price_command(
            "$libra 1h",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![first, second]], vec![]),
            &mut Stocks::default(),
        );
        assert!(result.text.is_empty());
        assert!(!result.no_assets_found);
        let selection = result.selection.ok_or("ambiguous ticker selection")?;
        assert_eq!(selection.timeframe.as_deref(), Some("1h"));
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.id.as_str())
                .collect::<Vec<_>>(),
            vec!["1001", "1002"]
        );
        Ok(())
    }

    #[test]
    fn ambiguous_tickers_prioritize_market_cap_then_volume() -> Result<(), String> {
        let set_metrics = |asset: &mut CryptoAsset, market_cap, volume_24h| {
            let quote = asset.quotes.get_mut("USD").ok_or("missing USD quote")?;
            quote.market_cap = market_cap;
            quote.volume_24h = volume_24h;
            Ok::<_, String>(())
        };
        let mut cap_winner = coin("TRUMP", 2.0);
        cap_winner.id = "1001".to_owned();
        cap_winner.name = "Zeta Trump".to_owned();
        set_metrics(&mut cap_winner, Some(200.0), Some(1.0))?;
        let mut volume_tiebreaker = coin("TRUMP", 2.0);
        volume_tiebreaker.id = "1002".to_owned();
        volume_tiebreaker.name = "Alpha Trump".to_owned();
        set_metrics(&mut volume_tiebreaker, Some(200.0), Some(50.0))?;
        let mut lower_cap = coin("TRUMP", 2.0);
        lower_cap.id = "1003".to_owned();
        lower_cap.name = "Omega Trump".to_owned();
        set_metrics(&mut lower_cap, Some(100.0), Some(999.0))?;
        let mut volume_only = coin("TRUMP", 2.0);
        volume_only.id = "1004".to_owned();
        volume_only.name = "Beta Trump".to_owned();
        set_metrics(&mut volume_only, None, Some(10.0))?;
        let mut no_metrics = coin("TRUMP", 2.0);
        no_metrics.id = "1005".to_owned();
        no_metrics.name = "Aardvark Trump".to_owned();

        let result = execute_market_price_command(
            "$trump",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(
                vec![vec![
                    cap_winner,
                    volume_tiebreaker,
                    lower_cap,
                    volume_only,
                    no_metrics,
                ]],
                vec![],
            ),
            &mut Stocks::default(),
        );
        let selection = result.selection.ok_or("ambiguous ticker selection")?;
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.id.as_str())
                .collect::<Vec<_>>(),
            vec!["1002", "1001", "1003", "1004", "1005"]
        );
        Ok(())
    }

    #[test]
    fn a_top_list_ticker_is_checked_for_lower_ranked_namesakes() -> Result<(), String> {
        let mut listed = coin("LIBRA", 0.007);
        listed.id = "1001".to_owned();
        listed.name = "Libra Finance".to_owned();
        let mut namesake = coin("LIBRA", 0.00009);
        namesake.id = "1002".to_owned();
        namesake.name = "Libra Protocol".to_owned();
        let result = execute_market_price_command(
            "libra",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![listed]], vec![vec![namesake]]),
            &mut Stocks::default(),
        );
        let selection = result
            .selection
            .ok_or("single top-list ticker was not disambiguated")?;
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.id.as_str())
                .collect::<Vec<_>>(),
            vec!["1001", "1002"]
        );
        assert!(result.text.is_empty());
        assert!(result.chart.is_none());
        Ok(())
    }

    #[test]
    fn exact_names_and_unlisted_slugs_keep_their_identity() -> Result<(), String> {
        let mut named = coin("LIBRA", 0.007);
        named.name = "Libra Finance".to_owned();
        named.slug = "libra-finance".to_owned();
        let named_result = execute_market_price_command(
            "libra finance",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![named]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(named_result.text, "LIBRA: 0.007 USD (+2.5% 24h)");

        let mut fetched = coin("MYST", 0.25);
        fetched.id = "777".to_owned();
        fetched.name = "Mysterious Token".to_owned();
        fetched.slug = "mysterious-token".to_owned();
        let slug_result = execute_market_price_command(
            "mysterious-token",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![Vec::new()], vec![Vec::new(), vec![fetched]]),
            &mut Stocks::default(),
        );
        assert_eq!(slug_result.text, "MYST: 0.25 USD (+2.5% 24h)");
        assert_eq!(
            slug_result
                .chart
                .as_ref()
                .map(|chart| chart.symbol.as_str()),
            Some("MYST")
        );
        Ok(())
    }

    #[test]
    fn unusable_quotes_are_reported_without_an_empty_or_fake_price_line() {
        let result = execute_market_price_command(
            "magaiba",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![vec![coin("MAGAIBA", 0.0)]], vec![]),
            &mut Stocks::default(),
        );
        assert!(result.no_assets_found);
        assert!(!result.text.is_empty());
        assert!(!result.text.contains("N/A USD"));
    }

    #[test]
    fn missing_timeframe_change_stays_explicit_without_a_spurious_percent_sign()
    -> Result<(), String> {
        let mut asset = coin("BTC", 50_000.0);
        let quote = asset.quotes.get_mut("USD").ok_or("synthetic USD quote")?;
        quote.percent_change_24h = None;
        let result = execute_market_price_command(
            "btc",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![asset]], vec![]),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "BTC: 50000 USD (N/A 24h)");
        Ok(())
    }

    #[test]
    fn known_crypto_aliases_use_the_canonical_coin_id_and_chart_symbol() {
        for (symbol, alias, id) in [
            ("BTC", "Bitcoin", "1"),
            ("LTC", "Litecoin", "2"),
            ("XRP", "xrp", "52"),
            ("DOGE", "Dogecoin", "74"),
            ("XMR", "Monero", "328"),
            ("ETH", "Ethereum", "1027"),
            ("BNB", "bnb", "1839"),
            ("SOL", "Solana", "5426"),
            ("ADA", "Cardano", "2010"),
            ("TRX", "Tron", "1958"),
            ("BCH", "bch", "1831"),
            ("LINK", "Chainlink", "1975"),
            ("MATIC", "Polygon", "3890"),
            ("DOT", "Polkadot", "6636"),
            ("UNI", "Uniswap", "7083"),
            ("AVAX", "Avalanche", "5805"),
            ("SHIB", "ShibaInu", "5994"),
        ] {
            assert_eq!(canonical_id_for_token(alias), Some(id), "{alias}");
            assert_eq!(canonical_id_for_token(symbol), Some(id), "{symbol}");
            let mut asset = coin(symbol, 1.0);
            asset.id = id.to_owned();
            assert_eq!(verified_yahoo_symbol(&asset), Some(format!("{symbol}-USD")));
        }
    }

    #[test]
    fn unknown_crypto_symbols_do_not_become_guessed_yahoo_targets() {
        let mut asset = coin("TRUMP", 2.2);
        asset.id = "99999".to_owned();
        let result = execute_market_price_command(
            "trump",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![asset]], vec![]),
            &mut Stocks::default(),
        );
        assert_eq!(
            result
                .chart
                .as_ref()
                .map(|chart| chart.yahoo_symbol.as_str()),
            Some("")
        );
    }

    #[test]
    fn failed_market_provider_keeps_token_fallback_available() {
        let result = execute_market_price_command(
            "timba",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::failing(),
            &mut Stocks::default(),
        );
        assert!(result.no_assets_found);
        assert!(result.chart.is_none());
    }

    #[test]
    fn recognizes_every_public_alias() {
        for alias in [
            "/prices", "/price", "/precios", "/precio", "/presios", "/presio", "/bresio",
            "/bresios", "/brecio", "/brecios", "/p",
        ] {
            assert_eq!(
                classify_market_price_command(alias),
                Some(MarketPriceCommand::Unified)
            );
        }
        for alias in ["/c", "/cripto", "/criptos", "/crypto", "/cryptos"] {
            assert_eq!(
                classify_market_price_command(alias),
                Some(MarketPriceCommand::CryptoOnly)
            );
        }
    }

    #[test]
    fn formats_timeframes_stables_missing_and_stock_fallback() {
        let mut crypto = Scripted::ok(
            vec![vec![coin("BTC", 50_000.0), coin("USDT", 1.0)]],
            vec![Vec::new(), Vec::new()],
        );
        let mut stocks = stocks(vec![(
            "NVDA".to_owned(),
            Some(StockQuote {
                symbol: "NVDA".to_owned(),
                name: String::new(),
                price: 123.45,
                currency: "USD".to_owned(),
                exchange: String::new(),
                asset_type: String::new(),
                variation: 1.25,
                change_window: crate::stocks::ChangeWindow::PreviousClose,
            }),
        )]);
        let result = execute_market_price_command(
            "btc nvda 7d",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut crypto,
            &mut stocks,
        );
        assert_eq!(
            result.text,
            "BTC: 50000 USD (+7% 7d)\nNVDA: 123.45 USD (+1.25% 7d)"
        );
        let result = execute_market_price_command(
            "btc 2h",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("BTC", 50_000.0)]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "BTC: 50000 USD (N/A 2h)");
        let monthly = execute_market_price_command(
            "btc 30d",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("BTC", 50_000.0)]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(monthly.text, "BTC: 50000 USD (+30% 30d)");
        assert_eq!(
            result
                .chart
                .as_ref()
                .and_then(|chart| chart.timeframe.as_deref()),
            Some("2h")
        );
    }

    #[test]
    fn converts_grouped_amounts_using_multiword_coin_names() {
        let mut bitcoin_cash = coin("BCH", 250.0);
        bitcoin_cash.name = "Bitcoin Cash".to_owned();
        let result = execute_market_price_command(
            "1.000 bitcoin cash in usd",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut Scripted::ok(vec![vec![bitcoin_cash]], vec![]),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "1000 BITCOINCASH = 250000 USD");
    }

    #[test]
    fn converts_direct_and_reverse_amounts() {
        let direct = rekey(coin("USDT", 7.8), "HKD");
        let result = execute_market_price_command(
            "2000 usdt in hkd",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut Scripted::ok(vec![vec![direct]], vec![]),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "2000 USDT = 15600 HKD");
        let target = rekey(coin("USDT", 7.8), "HKD");
        let result = execute_market_price_command(
            "2000 hkd in usdt",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut Scripted::ok(vec![Vec::new(), vec![target]], vec![]),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "2000 HKD = 256.41025641 USDT");
    }

    #[test]
    fn converts_satoshi_amounts_in_both_directions() {
        let result = execute_market_price_command(
            "1 sats in usd",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("BTC", 50_000.0)]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "1 SATS = 0.0005 USD");

        let result = execute_market_price_command(
            "1 usd in sats",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![Vec::new(), vec![coin("BTC", 50_000.0)]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "1 USD = 2000 SATS");
    }

    #[test]
    fn expands_stables_and_respects_top_n_and_explicit_lists() {
        let listed = vec![
            coin("BTC", 50_000.0),
            coin("USDT", 1.0),
            coin("USDC", 0.999),
        ];
        let result = execute_market_price_command(
            "stables",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![listed.clone()], Vec::new()),
            &mut Stocks::default(),
        );
        assert!(!result.text.contains("BTC:"));
        assert!(result.text.contains("USDT:"));
        assert!(result.text.contains("USDC:"));

        let result = execute_market_price_command(
            "2",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![listed.clone()], Vec::new()),
            &mut Stocks::default(),
        );
        assert!(result.text.contains("BTC:"));
        assert!(result.text.contains("USDT:"));
        assert!(!result.text.contains("USDC:"));

        let result = execute_market_price_command(
            "btc,usdc",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![listed], Vec::new()),
            &mut Stocks::default(),
        );
        assert!(result.text.contains("BTC:"));
        assert!(!result.text.contains("USDT:"));
        assert!(result.text.contains("USDC:"));
    }

    #[test]
    fn reports_unresolved_market_queries_without_parsing_localized_text() {
        for (query, listed, missing) in [
            ("timba", Vec::new(), true),
            ("btc", vec![coin("BTC", 50_000.0)], false),
            ("btc timba", vec![coin("BTC", 50_000.0)], false),
        ] {
            for locale in [Locale::Es, Locale::En] {
                let result = execute_market_price_command(
                    query,
                    MarketPriceCommand::Unified,
                    locale,
                    &mut Scripted::ok(vec![listed.clone()], Vec::new()),
                    &mut Stocks::default(),
                );
                assert_eq!(result.no_assets_found, missing);
            }
        }
    }

    #[test]
    fn fetches_missing_symbols_then_slugs_and_reports_only_unresolved_assets() {
        let result = execute_market_price_command(
            "btc zzz yyy",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(
                vec![vec![coin("BTC", 50_000.0)]],
                vec![vec![coin("ZZZ", 2.0)], Vec::new()],
            ),
            &mut Stocks::default(),
        );
        assert!(result.text.contains("BTC:"));
        assert!(result.text.contains("ZZZ:"));
        assert!(result.text.ends_with("No encontré estos activos: YYY. Probá con el nombre completo, el ticker con su mercado o el contrato"));
    }

    #[test]
    fn rejects_provider_results_that_do_not_exactly_match_the_requested_asset() {
        let mut misleading_usd = coin("xUSD", 1.0);
        misleading_usd.name = "USD".to_owned();
        misleading_usd.slug = "usd".to_owned();
        let result = execute_market_price_command(
            "btc usd 24h",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(
                vec![vec![coin("BTC", 50_000.0), misleading_usd.clone()]],
                vec![vec![misleading_usd], Vec::new()],
            ),
            &mut Stocks::default(),
        );

        assert_eq!(
            result.text,
            "BTC: 50000 USD (+2.5% 24h)\nNo encontré estos activos: USD. Probá con el nombre completo, el ticker con su mercado o el contrato"
        );
    }

    #[test]
    fn accepts_unambiguous_long_asset_slugs() {
        let mut bitcoin = coin("BTC", 50_000.0);
        bitcoin.name = "Bitcoin".to_owned();
        bitcoin.slug = "bitcoin".to_owned();

        let result = execute_market_price_command(
            "bitcoin",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![vec![bitcoin]], Vec::new()),
            &mut Stocks::default(),
        );

        assert_eq!(result.text, "BTC: 50000 USD (+2.5% 24h)");
    }

    #[test]
    fn preserves_company_names_and_combines_crypto_with_stock_fallback() {
        let result = execute_market_price_command(
            "btc, Mercado Libre",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut Scripted::ok(
                vec![vec![coin("BTC", 50_000.0)]],
                vec![Vec::new(), Vec::new()],
            ),
            &mut stocks(vec![("Mercado Libre".to_owned(), Some(stock("MELI")))]),
        );
        assert_eq!(
            result.text,
            "BTC: 50000 USD (+2.5% 24h)\nMELI: 123.45 USD (+1.25% 1d)"
        );
    }

    #[test]
    fn provider_scopes_control_collision_and_stock_modifier_behavior() {
        let result = execute_market_price_command(
            "stock:META",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![("META".to_owned(), Some(stock("META")))]),
        );
        assert_eq!(result.text, "META: 123.45 USD (+1.25% 1d)");

        let result = execute_market_price_command(
            "stock:NVDA in EUR",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut Stocks::default(),
        );
        assert_eq!(
            result.text,
            "NVDA: stocks are only quoted in their own currency"
        );

        let result = execute_market_price_command(
            "crypto:META",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![Vec::new()], vec![Vec::new(), Vec::new()]),
            &mut stocks(vec![("META".to_owned(), Some(stock("META")))]),
        );
        assert_eq!(
            result.text,
            "I could not find these assets: META. Try the full name, an exchange-qualified ticker or the contract"
        );
    }

    #[test]
    fn unified_lookup_offers_a_menu_for_crypto_and_stock_collisions() -> Result<(), String> {
        let result = execute_market_price_command(
            "rkh 1m",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("RKH", 1.0)]], Vec::new()),
            &mut stocks(vec![("RKH".to_owned(), Some(stock("RKHNF")))]),
        );
        assert!(result.text.is_empty());
        let selection = result
            .selection
            .as_ref()
            .ok_or("collision should produce a selection")?;
        assert_eq!(selection.timeframe.as_deref(), Some("1m"));
        assert_eq!(selection.candidates.len(), 2);
        assert_eq!(selection.candidates[0].id, "RKH");
        assert_eq!(selection.candidates[1].id, "stock:RKHNF");
        assert!(format_market_selection(selection, Locale::En).contains("several assets"));

        let selected = execute_stock_candidate(
            &selection.candidates[1],
            Some("1m"),
            Locale::En,
            &mut stocks(vec![("RKHNF".to_owned(), Some(stock("RKHNF")))]),
        );
        assert_eq!(selected.text, "RKHNF: 123.45 USD (+1.25% 1m)");
        assert_eq!(
            selected
                .chart
                .as_ref()
                .and_then(|chart| chart.timeframe.as_deref()),
            Some("1m")
        );

        let selected_bare = execute_stock_candidate(
            &MarketCandidate {
                id: "stock:RKH".to_owned(),
                symbol: "RKH".to_owned(),
                name: "Rockhopper".to_owned(),
                slug: "rkh".to_owned(),
                price: "N/A".to_owned(),
                change: "N/A".to_owned(),
                currency: "USD".to_owned(),
                exchange: "".to_owned(),
                asset_type: "Equity".to_owned(),
                contracts: Vec::new(),
            },
            Some("1m"),
            Locale::En,
            &mut stocks(vec![("RKH".to_owned(), Some(stock("RKHNF")))]),
        );
        assert!(selected_bare.no_assets_found);
        assert!(selected_bare.chart.is_none());
        assert!(
            selected_bare
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("identity unavailable"))
        );

        let exact_collision = execute_market_price_command(
            "meta",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("META", 2.0)]], Vec::new()),
            &mut stocks(vec![("META".to_owned(), Some(stock("META")))]),
        );
        assert!(exact_collision.selection.is_some());
        Ok(())
    }

    #[test]
    fn mixed_lookups_put_the_most_likely_asset_first() {
        let ids = |query: &str, coins: Vec<CryptoAsset>, quotes: Vec<StockQuote>| {
            let rows = quotes
                .into_iter()
                .map(|quote| (query.to_uppercase(), Some(quote)))
                .collect();
            execute_market_price_command(
                query,
                MarketPriceCommand::Unified,
                Locale::En,
                &mut Scripted::ok(vec![coins], Vec::new()),
                &mut stocks(rows),
            )
            .selection
            .into_iter()
            .flat_map(|selection| selection.candidates)
            .map(|candidate| candidate.id)
            .collect::<Vec<_>>()
        };
        let with_market_cap = |mut asset: CryptoAsset, market_cap: f64| {
            for quote in asset.quotes.values_mut() {
                quote.market_cap = Some(market_cap);
            }
            asset
        };
        // A small coin loses to the home listing of a stock with the same
        // ticker, but beats its OTC and foreign listings and loose matches.
        assert_eq!(
            ids(
                "ant",
                vec![with_market_cap(coin("ANT", 1.0), 5e6)],
                vec![
                    listed_stock("ANTH", "Anthera", "OTC Markets", "USD"),
                    listed_stock("ANT.MX", "Anthropic, PBC", "Mexico", "MXN"),
                    listed_stock("ANTX", "Antex", "NASDAQ", "USD"),
                    listed_stock("ANT", "Anthropic, PBC", "NASDAQ", "USD"),
                ],
            ),
            [
                "stock:ANT",
                "ANT",
                "stock:ANT.MX",
                "stock:ANTX",
                "stock:ANTH"
            ]
        );
        // A well-known coin wins a tie with a stock.
        assert_eq!(
            ids(
                "ondo",
                vec![with_market_cap(coin("ONDO", 1.5), 4e9)],
                vec![listed_stock("ONDO", "Ondo Holdings", "NASDAQ", "USD")],
            ),
            ["ONDO", "stock:ONDO"]
        );
        // A company name beats a small token's exact ticker.
        assert_eq!(
            ids(
                "apple",
                vec![coin("APPLE", 0.01)],
                vec![
                    listed_stock("AAPL.MX", "Apple Inc.", "Mexico", "MXN"),
                    listed_stock("AAPL", "Apple Inc.", "NASDAQ", "USD"),
                ],
            ),
            ["stock:AAPL", "APPLE", "stock:AAPL.MX"]
        );
        // A coin named by its full name is a name match too.
        let mut zephyr = with_market_cap(coin("ZEPH", 2.0), 2e9);
        zephyr.name = "Zephyr".to_owned();
        assert_eq!(
            ids(
                "zephyr",
                vec![zephyr],
                vec![listed_stock("ZPHR", "Zephyr Mining", "NASDAQ", "USD")],
            ),
            ["ZEPH", "stock:ZPHR"]
        );
        // A slug is a name too.
        let mut by_slug = coin("ZPR", 2.0);
        by_slug.name = "Zephyr Protocol".to_owned();
        by_slug.slug = "zephyr".to_owned();
        assert_eq!(
            ids(
                "zephyr",
                vec![by_slug],
                vec![listed_stock("ZPHR", "Zephyr Mining", "NASDAQ", "USD")],
            ),
            ["ZPR", "stock:ZPHR"]
        );
        // A coin that matches one word of a company name comes after the
        // company.
        assert_eq!(
            ids(
                "sky harbour",
                vec![with_market_cap(coin("SKY", 0.1), 2e9)],
                vec![
                    listed_stock("SKYH", "Sky Harbour Inc.", "NYSE", "USD"),
                    listed_stock("SKYH.MX", "Sky Harbour Inc.", "Mexico", "MXN"),
                ],
            ),
            ["stock:SKYH", "stock:SKYH.MX", "SKY"]
        );
    }

    #[test]
    fn stock_discovery_keeps_rkh_listings_ranked_and_scoped() -> Result<(), String> {
        let rockhaven = listed_stock("RKHNF", "Rockhaven Resources Ltd.", "OTC Markets", "USD");
        let rockhopper = listed_stock("RKH.L", "Rockhopper Exploration plc", "London", "GBp");
        let rockhopper_cxe = listed_stock("RKHL.XC", "Rockhopper Exploration plc", "CXE", "EUR");
        let duplicate_rockhopper = rockhopper.clone();
        let rkh_stocks = stocks(vec![
            ("rkh".to_owned(), Some(rockhaven)),
            ("rkh".to_owned(), Some(rockhopper)),
            ("rkh".to_owned(), Some(rockhopper_cxe)),
            ("rkh".to_owned(), Some(duplicate_rockhopper)),
        ]);
        let result = execute_market_price_command(
            "rkh 1m",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("RKH", 1.0)]], Vec::new()),
            &mut rkh_stocks.clone(),
        );
        let selection = result
            .selection
            .ok_or("mixed RKH lookup should be selectable")?;
        let stock_candidates = selection
            .candidates
            .iter()
            .filter(|candidate| candidate.id.starts_with("stock:"))
            .collect::<Vec<_>>();
        assert_eq!(stock_candidates.len(), 3);
        assert_eq!(stock_candidates[0].symbol, "RKH.L");
        assert_eq!(stock_candidates[0].exchange, "London");
        assert_eq!(stock_candidates[0].asset_type, "Equity");
        assert_eq!(stock_candidates[0].currency, "GBp");
        let menu = format_market_selection(&selection, Locale::En);
        assert!(menu.contains("Rockhopper Exploration plc"));
        assert!(menu.contains("RKH.L"));
        assert!(menu.contains("London"));
        assert!(menu.contains("Equity"));
        assert!(menu.contains("GBp"));

        let mut stock_only = rkh_stocks.clone();
        let scoped = execute_market_price_command(
            "stock:rkh 1m",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stock_only,
        );
        assert!(scoped.selection.is_some());
        assert!(scoped.text.is_empty());

        let mut exact_stocks = stocks(vec![(
            "RKH.L".to_owned(),
            Some(listed_stock(
                "RKH.L",
                "Rockhopper Exploration plc",
                "London",
                "GBp",
            )),
        )]);
        let exact = execute_market_price_command(
            "stock:RKH.L 1m",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut exact_stocks,
        );
        assert_eq!(exact.text, "RKH.L: 123.45 GBp (+1.25% 1m)");
        assert_eq!(
            exact
                .chart
                .as_ref()
                .map(|chart| chart.yahoo_symbol.as_str()),
            Some("RKH.L")
        );

        let mut crypto_only_stocks = rkh_stocks;
        let crypto_only = execute_market_price_command(
            "rkh 1m",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::ok(vec![vec![coin("RKH", 1.0)]], Vec::new()),
            &mut crypto_only_stocks,
        );
        assert!(!crypto_only.text.contains("RKH.L"));
        assert!(crypto_only.selection.is_none());
        Ok(())
    }

    #[test]
    fn company_name_search_keeps_distinct_stock_exchanges_selectable() -> Result<(), String> {
        let mut stocks = stocks(vec![
            (
                "Rockhopper Exploration".to_owned(),
                Some(listed_stock(
                    "RKH.L",
                    "Rockhopper Exploration plc",
                    "London",
                    "GBp",
                )),
            ),
            (
                "Rockhopper Exploration".to_owned(),
                Some(listed_stock(
                    "R4Y.F",
                    "Rockhopper Exploration plc",
                    "Frankfurt",
                    "EUR",
                )),
            ),
        ]);
        let result = execute_market_price_command(
            "Rockhopper Exploration 1m",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks,
        );
        let selection = result
            .selection
            .ok_or("company-name search should show listings")?;
        assert_eq!(selection.candidates.len(), 2);
        assert_eq!(selection.candidates[0].symbol, "R4Y.F");
        assert_eq!(selection.candidates[1].symbol, "RKH.L");
        Ok(())
    }

    #[test]
    fn candidate_resolution_is_identity_bound_and_preserves_contracts() -> Result<(), String> {
        let contract = TokenAddress {
            chain_id: "solana".to_owned(),
            network: "solana".to_owned(),
            tag: "SOL".to_owned(),
            address: "F3A1baCgv4TF79TSjdMTvpMDtNv8DJvHZwNc9DG8pump".to_owned(),
        };
        let candidate = MarketCandidate {
            id: "42".to_owned(),
            symbol: "LIBRA".to_owned(),
            name: "Libra Finance".to_owned(),
            slug: "libra-finance".to_owned(),
            price: "1.5".to_owned(),
            change: "+2.5%".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: vec![contract.clone()],
        };
        let mut asset = coin("LIBRA", 1.5);
        asset.id = candidate.id.clone();
        asset.symbol.clear();
        asset.name.clear();
        asset.slug.clear();
        let result = execute_market_price_candidate(
            &candidate,
            Some("7d"),
            "USD",
            "USD",
            None,
            Locale::En,
            &mut Scripted::ok(Vec::new(), vec![vec![asset.clone()]]),
        );
        assert_eq!(result.text, "LIBRA: 1.5 USD (+7% 7d)");
        let chart = result
            .chart
            .as_ref()
            .ok_or("candidate quote did not retain chart identity")?;
        assert_eq!(chart.timeframe.as_deref(), Some("7d"));
        assert_eq!(chart.token.as_ref(), Some(&contract));

        let conversion = MarketConversion {
            amount: "2".to_owned(),
            source_symbol: "LIBRA".to_owned(),
            target_symbol: "USD".to_owned(),
            reverse: false,
        };
        let converted = execute_market_price_candidate(
            &candidate,
            None,
            "USD",
            "USD",
            Some(&conversion),
            Locale::En,
            &mut Scripted::ok(Vec::new(), vec![vec![asset]]),
        );
        assert_eq!(converted.text, "2 LIBRA = 3 USD");
        assert!(converted.chart.is_none());
        Ok(())
    }

    #[test]
    fn candidate_resolution_rejects_wrong_id_unusable_quote_and_provider_failure() {
        let candidate = MarketCandidate {
            id: "42".to_owned(),
            symbol: "LIBRA".to_owned(),
            name: "Libra Finance".to_owned(),
            slug: "libra-finance".to_owned(),
            price: "1".to_owned(),
            change: "N/A".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: Vec::new(),
        };
        let mut wrong_id = coin("LIBRA", 1.0);
        wrong_id.id = "99".to_owned();
        let wrong = execute_market_price_candidate(
            &candidate,
            None,
            "USD",
            "USD",
            None,
            Locale::En,
            &mut Scripted::ok(Vec::new(), vec![vec![wrong_id]]),
        );
        assert!(wrong.no_assets_found);
        assert!(wrong.text.contains("get a quote"));

        let mut unusable_asset = coin("LIBRA", 0.0);
        unusable_asset.id = candidate.id.clone();
        let unusable = execute_market_price_candidate(
            &candidate,
            None,
            "USD",
            "USD",
            None,
            Locale::En,
            &mut Scripted::ok(Vec::new(), vec![vec![unusable_asset]]),
        );
        assert!(unusable.no_assets_found);
        assert!(unusable.text.contains("LIBRA"));

        let failed = execute_market_price_candidate(
            &candidate,
            None,
            "USD",
            "USD",
            None,
            Locale::En,
            &mut Scripted::failing(),
        );
        assert!(failed.no_assets_found);
        assert_eq!(
            failed.diagnostics,
            vec!["CoinMarketCap identity quote: synthetic failure"]
        );
    }

    #[test]
    fn market_selection_text_is_bounded_and_includes_candidate_identity() {
        let contract = TokenAddress {
            chain_id: "solana".to_owned(),
            network: "solana".to_owned(),
            tag: "SOL".to_owned(),
            address: "123456789012345678901234567890123456789012".to_owned(),
        };
        let mut candidates = vec![MarketCandidate {
            id: "".to_owned(),
            symbol: "LIBRA".to_owned(),
            name: String::new(),
            slug: "libra-finance".to_owned(),
            price: "0.007".to_owned(),
            change: "N/A".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: Vec::new(),
        }];
        candidates.extend((1..=10).map(|index| MarketCandidate {
            id: index.to_string(),
            symbol: "LIBRA".to_owned(),
            name: format!("Libra {index}"),
            slug: format!("libra-{index}"),
            price: "0.007".to_owned(),
            change: "N/A".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: if index == 1 {
                vec![contract.clone()]
            } else {
                Vec::new()
            },
        }));
        let selection = MarketSelection {
            query: "libra".to_owned(),
            timeframe: None,
            target_symbol: "USD".to_owned(),
            target_parameter: "USD".to_owned(),
            conversion: None,
            candidates,
        };
        let text = format_market_selection(&selection, Locale::En);
        assert!(text.chars().count() <= crate::telegram_actions::MAX_TELEGRAM_TEXT_LENGTH);
        assert!(text.contains("libra-finance"));
        assert!(text.contains("solana:SOL"));
        assert!(!text.contains("11. Libra"));
    }

    #[test]
    fn provider_failure_keeps_unified_stock_fallback_but_crypto_only_fails() {
        let result = execute_market_price_command(
            "nvda",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::failing(),
            &mut stocks(vec![("nvda".to_owned(), Some(stock("NVDA")))]),
        );
        assert_eq!(result.text, "NVDA: 123.45 USD (+1.25% 1d)");
        assert_eq!(
            result.diagnostics,
            vec!["CoinMarketCap listings: synthetic failure"]
        );

        let result = execute_market_price_command(
            "btc",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::failing(),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "I could not load crypto prices. Try again");

        let result = execute_market_price_command(
            "btc",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::failing(),
            &mut stocks(vec![("btc".to_owned(), Some(stock("BTC")))]),
        );
        assert_eq!(result.text, "I could not load crypto prices. Try again");
    }

    #[test]
    fn supports_satoshi_display_without_mutating_provider_data() {
        let btc = rekey(coin("BTC", 1.0), "BTC");
        let original = btc.clone();
        let result = execute_market_price_command(
            "btc in sats",
            MarketPriceCommand::CryptoOnly,
            Locale::Es,
            &mut Scripted::ok(vec![vec![btc]], Vec::new()),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "BTC: 100000000 SATS (+2.5% 24h)");
        assert_eq!(original.quotes["BTC"].price, 1.0);
    }

    /// The only crypto fake, so every generic market function has a single
    /// instantiation: each call consumes the next queued result and is logged.
    #[derive(Default)]
    struct Scripted {
        listings: std::collections::VecDeque<Result<Vec<CryptoAsset>, String>>,
        quotes: std::collections::VecDeque<Result<Vec<CryptoAsset>, String>>,
        fail_all: bool,
        calls: Vec<String>,
    }
    impl Scripted {
        fn new(
            listings: Vec<Result<Vec<CryptoAsset>, String>>,
            quotes: Vec<Result<Vec<CryptoAsset>, String>>,
        ) -> Self {
            Self {
                listings: listings.into(),
                quotes: quotes.into(),
                fail_all: false,
                calls: Vec::new(),
            }
        }
        fn ok(listings: Vec<Vec<CryptoAsset>>, quotes: Vec<Vec<CryptoAsset>>) -> Self {
            Self::new(
                listings.into_iter().map(Ok).collect(),
                quotes.into_iter().map(Ok).collect(),
            )
        }
        fn failing() -> Self {
            Self {
                fail_all: true,
                ..Self::default()
            }
        }
        fn next(&mut self, listing: bool, call: String) -> Result<Vec<CryptoAsset>, String> {
            self.calls.push(call);
            if self.fail_all {
                return Err("synthetic failure".to_owned());
            }
            let queue = if listing {
                &mut self.listings
            } else {
                &mut self.quotes
            };
            queue.pop_front().unwrap_or(Ok(Vec::new()))
        }
    }
    impl CryptoMarketProvider for Scripted {
        fn listings(&mut self, currency: &str) -> Result<Vec<CryptoAsset>, String> {
            self.next(true, format!("listings {currency}"))
        }
        fn quotes(
            &mut self,
            identifiers: &[String],
            currency: &str,
            by_slug: bool,
        ) -> Result<Vec<CryptoAsset>, String> {
            self.next(
                false,
                format!("quotes {} {currency} {by_slug}", identifiers.join(",")),
            )
        }
    }

    /// The only stock fake: a fixed lookup result plus the queries it received.
    #[derive(Clone)]
    struct Stocks {
        result: Result<Option<StockLookupRows>, String>,
        queries: Vec<String>,
    }
    impl Default for Stocks {
        fn default() -> Self {
            stocks(Vec::new())
        }
    }
    impl Stocks {
        fn with(result: Result<Option<StockLookupRows>, String>) -> Self {
            Self {
                result,
                queries: Vec::new(),
            }
        }
    }
    fn stocks(rows: StockLookupRows) -> Stocks {
        Stocks::with(Ok(Some(rows)))
    }
    impl UnifiedStockProvider for Stocks {
        fn lookup(&mut self, query: &str) -> Result<Option<StockLookupRows>, String> {
            self.queries.push(query.to_owned());
            self.result.clone()
        }
    }

    fn contract(address: &str) -> TokenAddress {
        TokenAddress {
            chain_id: "solana".to_owned(),
            network: "solana".to_owned(),
            tag: "SOL".to_owned(),
            address: address.to_owned(),
        }
    }

    fn candidate(id: &str, symbol: &str, name: &str) -> MarketCandidate {
        MarketCandidate {
            id: id.to_owned(),
            symbol: symbol.to_owned(),
            name: name.to_owned(),
            slug: symbol.to_ascii_lowercase(),
            price: "1".to_owned(),
            change: "+1% 24h".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: Vec::new(),
        }
    }

    fn run(
        text: &str,
        command: MarketPriceCommand,
        locale: Locale,
        crypto: &mut impl CryptoMarketProvider,
        stocks: &mut impl UnifiedStockProvider,
    ) -> MarketPriceExecution {
        execute_market_price_command(text, command, locale, crypto, stocks)
    }

    #[test]
    fn selection_menus_localize_headings_conversions_and_token_identities() {
        let mut stock_candidate = candidate("stock:MELI", "MELI", "MercadoLibre");
        stock_candidate.currency = "USD".to_owned();
        let long_name = "N".repeat(120);
        let mut token = candidate("token:abc", "PUMP", &long_name);
        token.contracts = vec![contract("ShortAddr")];
        let bare_token = candidate("token:def", "DEF", "");
        let selection = MarketSelection {
            query: "2 meli usd".to_owned(),
            timeframe: None,
            target_symbol: String::new(),
            target_parameter: "USD".to_owned(),
            conversion: Some(MarketConversion {
                amount: "2".to_owned(),
                source_symbol: "PUMP".to_owned(),
                target_symbol: "USD".to_owned(),
                reverse: false,
            }),
            candidates: vec![stock_candidate, token, bare_token],
        };
        let text = format_market_selection(&selection, Locale::Es);
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines[0], "Encontré varios activos con ese ticker:");
        assert_eq!(lines[1], "2 PUMP in USD:");
        assert_eq!(
            lines[2],
            "1. MercadoLibre (MELI): 1 USD (+1% 24h; Yahoo MELI)"
        );
        // Long names are cut to 100 characters and an empty target falls back to USD.
        assert_eq!(
            lines[3],
            format!(
                "2. {}... (PUMP): 1 USD (+1% 24h; solana:SOL ShortAddr)",
                "N".repeat(97)
            )
        );
        assert_eq!(lines[4], "3. def (DEF): 1 USD (+1% 24h; DEX token)");

        let reverse = MarketSelection {
            conversion: Some(MarketConversion {
                amount: "5".to_owned(),
                source_symbol: "HKD".to_owned(),
                target_symbol: "LIBRA".to_owned(),
                reverse: true,
            }),
            target_symbol: "LIBRA".to_owned(),
            candidates: vec![candidate("42", "LIBRA", "Libra")],
            ..selection
        };
        let text = format_market_selection(&reverse, Locale::Es);
        assert_eq!(
            text,
            "Encontré varias monedas con ese ticker:\n5 HKD in LIBRA:\n1. Libra (LIBRA): 1 HKD (+1% 24h; CMC #42)"
        );
    }

    #[test]
    fn rejects_unknown_aliases_periods_and_currencies_in_both_languages() {
        assert_eq!(classify_market_price_command("/pricez"), None);
        let mut crypto = Scripted::default();
        let mut stocks = Stocks::default();
        let cases = [
            (
                "btc 0h",
                Locale::Es,
                "No conozco el período '0h'. Usá 1h, 24h, 7d, 30d o N[h/d/w/m/mo/y]",
            ),
            (
                "btc 0h",
                Locale::En,
                "Unknown period '0h'. Use 1h, 24h, 7d, 30d or N[h/d/w/m/mo/y]",
            ),
            (
                "btc in xyz",
                Locale::Es,
                "No manejo la moneda XYZ. Probá con USD, ARS o EUR",
            ),
            (
                "btc in xyz",
                Locale::En,
                "Unsupported currency: XYZ. Try USD, ARS or EUR",
            ),
            (
                "2 btc in xyz",
                Locale::En,
                "Unsupported currency: XYZ. Try USD, ARS or EUR",
            ),
        ];
        for (text, locale, expected) in cases {
            let result = run(
                text,
                MarketPriceCommand::Unified,
                locale,
                &mut crypto,
                &mut stocks,
            );
            assert_eq!(result.text, expected, "{text}");
            assert!(!result.no_assets_found);
        }
        // Rejections happen before any provider is contacted.
        assert!(crypto.calls.is_empty());
    }

    #[test]
    fn candidate_resolution_deduplicates_contracts_and_rejects_bad_amounts() -> Result<(), String> {
        let known = contract("F3A1baCgv4TF79TSjdMTvpMDtNv8DJvHZwNc9DG8pump");
        let mut selected = candidate("42", "LIBRA", "Libra");
        selected.contracts = vec![
            contract("f3a1bacgv4tf79tsjdmtvpmdtnv8djvhzwnc9dg8pump"),
            contract("SecondAddress"),
        ];
        let mut asset = coin("LIBRA", 2.0);
        asset.id = "42".to_owned();
        asset.contracts = vec![known.clone()];
        let result = execute_market_price_candidate(
            &selected,
            None,
            "USD",
            "USD",
            None,
            Locale::En,
            &mut Scripted::new(Vec::new(), vec![Ok(vec![asset.clone()])]),
        );
        let chart = result.chart.ok_or("chart")?;
        assert_eq!(chart.token, Some(known.clone()));
        let merged = chart.candidate.ok_or("candidate")?.contracts;
        assert_eq!(merged, vec![known, contract("SecondAddress")]);

        for amount in ["abc", "-1", "1e308"] {
            let mut huge = asset.clone();
            for quote in huge.quotes.values_mut() {
                quote.price = 1e10;
            }
            let conversion = MarketConversion {
                amount: amount.to_owned(),
                source_symbol: "LIBRA".to_owned(),
                target_symbol: "USD".to_owned(),
                reverse: false,
            };
            let converted = execute_market_price_candidate(
                &selected,
                None,
                "USD",
                "USD",
                Some(&conversion),
                Locale::En,
                &mut Scripted::new(Vec::new(), vec![Ok(vec![huge])]),
            );
            assert_eq!(converted.text, "", "{amount}");
            assert!(converted.chart.is_none());
        }
        Ok(())
    }

    #[test]
    fn stock_candidates_report_missing_and_failed_lookups() {
        let selected = candidate("stock:RKH", "RKH", "Rockhopper");
        let missing =
            execute_stock_candidate(&selected, None, Locale::En, &mut Stocks::with(Ok(None)));
        assert!(missing.no_assets_found);
        assert_eq!(missing.text, "I could not get a quote for RKH");
        assert_eq!(
            missing.diagnostics,
            vec!["stock candidate identity unavailable: RKH"]
        );

        let mut stocks = Stocks::with(Err("yahoo down".to_owned()));
        let failed = execute_stock_candidate(&selected, Some("7d"), Locale::Es, &mut stocks);
        assert_eq!(failed.text, "No pude conseguir una cotización para RKH");
        assert_eq!(
            failed.diagnostics,
            vec![
                "stock candidate lookup: yahoo down",
                "stock candidate identity unavailable: RKH"
            ]
        );
        assert_eq!(stocks.queries, vec!["RKH"]);
    }

    #[test]
    fn provider_outage_rejects_stock_conversions_and_empty_queries() {
        for (locale, expected) in [
            (
                Locale::En,
                "NVDA: stocks are only quoted in their own currency",
            ),
            (
                Locale::Es,
                "NVDA: las acciones solo se cotizan en su moneda original",
            ),
        ] {
            let result = run(
                "nvda in eur",
                MarketPriceCommand::Unified,
                locale,
                &mut Scripted::failing(),
                &mut stocks(vec![("nvda".to_owned(), Some(stock("NVDA")))]),
            );
            assert_eq!(result.text, expected);
            assert!(result.chart.is_none());
        }

        let mut stocks = Stocks::with(Ok(None));
        let result = run(
            "",
            MarketPriceCommand::Unified,
            Locale::Es,
            &mut Scripted::failing(),
            &mut stocks,
        );
        assert_eq!(
            result.text,
            "No pude cargar los precios de crypto. Probá de nuevo"
        );
        assert!(result.no_assets_found);
        // An empty query never reaches the stock provider.
        assert!(stocks.queries.is_empty());
    }

    #[test]
    fn canonical_identities_are_fetched_by_id_when_missing_from_listings() {
        let mut ether = coin("ETH2", 2_500.0);
        ether.id = "1027".to_owned();
        ether.name = "Ether".to_owned();
        let mut unrelated = coin("ETH3", 1.0);
        unrelated.id = "999".to_owned();
        let mut crypto = Scripted::new(vec![Ok(Vec::new())], vec![Ok(vec![ether, unrelated])]);
        let result = run(
            "eth",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "ETH2: 2500 USD (+2.5% 24h)");
        assert!(!result.no_assets_found);
        assert_eq!(crypto.calls, vec!["listings USD", "quotes 1027 USD false"]);

        let mut crypto = Scripted::new(vec![Ok(Vec::new())], vec![Err("rate limited".to_owned())]);
        let result = run(
            "eth",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert!(result.no_assets_found);
        assert!(
            result
                .text
                .starts_with("I could not find these assets: ETH.")
        );
        assert_eq!(
            result.diagnostics,
            vec!["CoinMarketCap canonical identity quotes: rate limited"]
        );
    }

    #[test]
    fn symbol_and_slug_quote_failures_are_diagnosed() {
        let mut crypto = Scripted::new(
            vec![Ok(Vec::new())],
            vec![Err("symbols down".to_owned()), Err("slugs down".to_owned())],
        );
        let result = run(
            "zzzz",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert!(result.no_assets_found);
        assert_eq!(
            result.diagnostics,
            vec![
                "CoinMarketCap symbol quotes: symbols down",
                "CoinMarketCap slug quotes: slugs down"
            ]
        );
        assert_eq!(
            crypto.calls,
            vec![
                "listings USD",
                "quotes ZZZZ USD false",
                "quotes zzzz USD true"
            ]
        );
    }

    #[test]
    fn stock_fallback_absence_and_failure_leave_assets_unresolved() {
        for (result, diagnostics) in [
            (Ok(None), Vec::<String>::new()),
            (
                Err("yahoo down".to_owned()),
                vec!["stock fallback: yahoo down".to_owned()],
            ),
        ] {
            let mut stocks = Stocks::with(result);
            let outcome = run(
                "zzz",
                MarketPriceCommand::Unified,
                Locale::En,
                &mut Scripted::default(),
                &mut stocks,
            );
            assert!(outcome.no_assets_found);
            assert!(
                outcome
                    .text
                    .starts_with("I could not find these assets: ZZZ.")
            );
            assert_eq!(outcome.diagnostics, diagnostics);
            assert_eq!(stocks.queries, vec!["ZZZ"]);
        }
    }

    #[test]
    fn company_name_matches_still_reject_currency_conversion() {
        let mut apple = stock("AAPL");
        apple.name = "Apple Inc.".to_owned();
        let result = run(
            "apple in eur",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::new(
                vec![Ok(Vec::new())],
                vec![Ok(vec![rekey(coin("APPLE", 0.0001), "EUR")])],
            ),
            &mut stocks(vec![("apple".to_owned(), Some(apple))]),
        );
        assert_eq!(
            result.text,
            "APPLE: stocks are only quoted in their own currency"
        );
        assert!(result.chart.is_none());
    }

    #[test]
    fn a_single_stock_fallback_carries_its_chart() {
        let mut stocks = Stocks::with(Ok(Some(vec![("nvda".to_owned(), Some(stock("NVDA")))])));
        let result = run(
            "nvda",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks,
        );
        assert_eq!(result.text, "NVDA: 123.45 USD (+1.25% 1d)");
        let chart = result.chart.map(|chart| chart.yahoo_symbol);
        assert_eq!(chart.as_deref(), Some("NVDA"));
        assert_eq!(stocks.queries, vec!["NVDA"]);
    }

    #[test]
    fn stock_results_in_a_conversion_are_rejected_next_to_crypto_quotes() {
        let result = run(
            "btc, nvda in eur",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::new(
                vec![Ok(vec![rekey(coin("BTC", 50_000.0), "EUR")])],
                Vec::new(),
            ),
            &mut stocks(vec![("nvda".to_owned(), Some(stock("NVDA")))]),
        );
        assert_eq!(
            result.text,
            "BTC: 50000 EUR (+2.5% 24h)\nNVDA: stocks are only quoted in their own currency"
        );
        assert!(result.chart.is_none());

        let result = run(
            "nvda in eur",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![("nvda".to_owned(), Some(stock("NVDA")))]),
        );
        assert_eq!(
            result.text,
            "NVDA: stocks are only quoted in their own currency"
        );
    }

    #[test]
    fn empty_top_lists_and_id_less_rows_render_deterministically() {
        let result = run(
            "",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::default(),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "");
        assert!(!result.no_assets_found);

        let mut id_less = coin("FOO", 3.0);
        id_less.id.clear();
        let mut duplicate = id_less.clone();
        duplicate.name = "Foo duplicate".to_owned();
        let result = run(
            "btc,foo",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut Scripted::new(
                vec![Ok(vec![coin("BTC", 50_000.0), id_less, duplicate])],
                Vec::new(),
            ),
            &mut Stocks::default(),
        );
        assert_eq!(
            result.text,
            "BTC: 50000 USD (+2.5% 24h)\nFOO: 3 USD (+2.5% 24h)"
        );

        let mut crypto = Scripted::new(vec![Ok(vec![coin("BTC", 50_000.0)])], Vec::new());
        let result = run(
            "stables",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "");
        assert!(!result.no_assets_found);
    }

    #[test]
    fn conversion_provider_failures_and_unsupported_pairs() {
        let mut crypto = Scripted::new(vec![Err("down".to_owned())], Vec::new());
        let result = run(
            "2 btc in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "I could not load crypto prices. Try again");
        assert!(result.no_assets_found);
        assert_eq!(
            result.diagnostics,
            vec!["CoinMarketCap conversion listings: down"]
        );

        let mut crypto = Scripted::new(
            vec![Ok(Vec::new()), Err("reverse down".to_owned())],
            vec![Ok(Vec::new())],
        );
        let result = run(
            "2 foo in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "I could not load crypto prices. Try again");
        assert!(result.no_assets_found);
        assert_eq!(
            result.diagnostics,
            vec!["CoinMarketCap reverse conversion listings: reverse down"]
        );
        assert_eq!(
            crypto.calls,
            vec!["listings USD", "quotes FOO USD false", "listings FOO"]
        );

        for (locale, expected) in [
            (Locale::Es, "No laburo con esos ponzis, boludo"),
            (Locale::En, "I do not support that asset pair"),
        ] {
            let mut crypto = Scripted::new(
                Vec::new(),
                vec![Err("ids down".to_owned()), Err("symbols down".to_owned())],
            );
            let result = run(
                "2 btc in usd",
                MarketPriceCommand::Unified,
                locale,
                &mut crypto,
                &mut Stocks::default(),
            );
            assert_eq!(result.text, expected);
            assert!(result.no_assets_found);
            assert_eq!(
                result.diagnostics,
                vec![
                    "CoinMarketCap conversion identity quotes: ids down",
                    "CoinMarketCap conversion symbol quotes: symbols down"
                ]
            );
        }
    }

    #[test]
    fn ambiguous_conversions_merge_provider_rows_before_offering_a_menu() -> Result<(), String> {
        let mut partial = coin("FOO", 0.0);
        partial.id = "500".to_owned();
        partial.name.clear();
        partial.slug.clear();
        partial.contracts = vec![contract("FirstContractAddress123")];
        let mut duplicate_listing = coin("FOO", 2.0);
        duplicate_listing.id = "500".to_owned();
        duplicate_listing.name = "Ignored".to_owned();
        // A later duplicate without a change figure must not erase a known one.
        for quote in duplicate_listing.quotes.values_mut() {
            quote.percent_change_24h = None;
        }
        let mut other = coin("FOO", 1.0);
        other.id = "600".to_owned();
        other.name = "Another Foo".to_owned();
        let mut fetched = coin("FOO", 2.0);
        fetched.id = "500".to_owned();
        fetched.name = "Foo".to_owned();
        fetched.slug = "foo".to_owned();
        for quote in fetched.quotes.values_mut() {
            quote.market_cap = Some(10.0);
            quote.volume_24h = Some(5.0);
            quote.percent_change_24h = Some(3.0);
        }
        fetched.quotes.extend(rekey(coin("FOO", 1.8), "EUR").quotes);
        fetched.contracts = vec![
            contract("FIRSTCONTRACTADDRESS123"),
            contract("SecondContractAddress456"),
        ];
        let mut crypto = Scripted::new(
            vec![Ok(vec![partial, other, duplicate_listing])],
            vec![Ok(vec![fetched])],
        );
        let result = run(
            "3 foo in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "");
        let selection = result.selection.ok_or("conversion menu")?;
        assert_eq!(selection.query, "3 FOO USD");
        assert_eq!(
            selection.conversion,
            Some(MarketConversion {
                amount: "3".to_owned(),
                source_symbol: "FOO".to_owned(),
                target_symbol: "USD".to_owned(),
                reverse: false,
            })
        );
        let summary = selection
            .candidates
            .iter()
            .map(|candidate| {
                (
                    candidate.id.as_str(),
                    candidate.name.as_str(),
                    candidate.price.as_str(),
                    candidate.change.as_str(),
                    candidate.contracts.len(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            summary,
            vec![
                ("600", "Another Foo", "1", "+2.5% 24h", 0),
                ("500", "Foo", "2", "+3% 24h", 2),
            ]
        );

        // Two id-less rows for the same symbol and slug collapse into one conversion.
        let mut first = coin("BAR", 4.0);
        first.id.clear();
        let second = first.clone();
        let third = first.clone();
        let result = run(
            "2 bar in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::new(vec![Ok(vec![first, second])], vec![Ok(vec![third])]),
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "2 BAR = 8 USD");
        assert!(result.selection.is_none());
        Ok(())
    }

    #[test]
    fn ranking_helpers_order_by_market_signals_and_stock_relevance() {
        assert_eq!(compare_market_metric(Some(2.0), Some(1.0)), Ordering::Less);
        assert_eq!(compare_market_metric(Some(1.0), None), Ordering::Less);
        assert_eq!(compare_market_metric(None, Some(1.0)), Ordering::Greater);
        assert_eq!(
            compare_market_metric(Some(f64::NAN), Some(0.0)),
            Ordering::Equal
        );

        let quote = |symbol: &str, name: &str| listed_stock(symbol, name, "X", "USD");
        let mut quotes = [
            quote("QQQ", "Unrelated"),
            quote("ABC", "The rock collective"),
            quote("XYZ", "Rockets Unlimited"),
            quote("ROCKY", "Rocky Mountain"),
            quote("ZZZ", "Rock Inc"),
            quote("ROCK.L", "Rock London"),
            quote("ROCK", "Rock Holdings"),
        ];
        quotes.sort_by(|left, right| compare_stock_quotes("rock", left, right));
        assert_eq!(
            quotes
                .iter()
                .map(|quote| quote.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["ROCK", "ROCK.L", "ZZZ", "ROCKY", "XYZ", "ABC", "QQQ"]
        );
    }

    #[test]
    fn candidates_render_satoshis_and_missing_quotes_explicitly() {
        let btc = rekey(coin("BTC", 0.5), "BTC");
        let sats = market_candidate(&btc, "SATS", "BTC", Some("7d"));
        assert_eq!(sats.price, "50000000");
        assert_eq!(sats.change, "+7% 7d");

        let unusable = coin("DEAD", 0.0);
        let missing = market_candidate(&unusable, "USD", "USD", None);
        assert_eq!(
            (missing.price.as_str(), missing.change.as_str()),
            ("N/A", "N/A 24h")
        );
        let missing = market_candidate(&unusable, "USD", "USD", Some("7d"));
        assert_eq!(missing.change, "N/A 7d");

        let conversion = MarketConversion {
            amount: "1".to_owned(),
            source_symbol: "DEAD".to_owned(),
            target_symbol: "USD".to_owned(),
            reverse: false,
        };
        assert_eq!(
            format_selected_conversion(&unusable, "USD", &conversion),
            ""
        );

        let mut odd = stock("ODD");
        odd.variation = f64::NAN;
        assert_eq!(market_stock_candidate(&odd, None).change, "N/A 1d");
        odd.change_window = crate::stocks::ChangeWindow::Hours24;
        assert_eq!(market_stock_candidate(&odd, None).change, "N/A 24h");
    }

    #[test]
    fn stock_scope_reports_empty_absent_and_failed_lookups() {
        let result = run(
            "stock:",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut Stocks::default(),
        );
        assert!(result.text.starts_with("I could not find these assets: . "));

        for (lookup, missing, diagnostics) in [
            (Ok(None), "ACME", Vec::<String>::new()),
            (Ok(Some(Vec::new())), "ACME", Vec::new()),
            (
                Err("down".to_owned()),
                "ACME",
                vec!["stock lookup: down".to_owned()],
            ),
            (
                Ok(Some(vec![("acme co".to_owned(), None)])),
                "ACME CO",
                Vec::new(),
            ),
        ] {
            let mut stocks = Stocks::with(lookup);
            let result = run(
                "stock:acme",
                MarketPriceCommand::Unified,
                Locale::En,
                &mut Scripted::default(),
                &mut stocks,
            );
            assert_eq!(
                result.text,
                format!(
                    "I could not find these assets: {missing}. Try the full name, an exchange-qualified ticker or the contract"
                )
            );
            assert_eq!(result.diagnostics, diagnostics);
            assert_eq!(stocks.queries, vec!["acme"]);
        }

        let mut odd = listed_stock("ODD.L", "Odd plc", "London", "GBp");
        odd.variation = f64::NAN;
        let result = run(
            "stock:odd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![
                ("odd".to_owned(), Some(odd)),
                (
                    "odd".to_owned(),
                    Some(listed_stock("ODD", "Odd Inc", "NASDAQ", "USD")),
                ),
            ]),
        );
        let changes = result
            .selection
            .map(|selection| {
                selection
                    .candidates
                    .into_iter()
                    .map(|candidate| candidate.change)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        assert_eq!(changes, vec!["+1.25% 1d", "N/A 1d"]);
    }

    #[test]
    fn canonical_matches_count_even_when_the_provider_renames_the_symbol() {
        let mut renamed = coin("XBT", 60_000.0);
        renamed.id = "1".to_owned();
        renamed.name = "Bitcoin Core".to_owned();
        renamed.slug = "bitcoin-core".to_owned();
        let mut crypto = Scripted::new(vec![Ok(Vec::new())], vec![Ok(vec![renamed])]);
        let result = run(
            "btc",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "XBT: 60000 USD (+2.5% 24h)");
        assert!(!result.no_assets_found);
        // No symbol or slug lookup is needed once the canonical id resolved.
        assert_eq!(crypto.calls, vec!["listings USD", "quotes 1 USD false"]);
    }

    #[test]
    fn explicit_symbol_quotes_fill_identity_gaps_in_listed_rows() {
        let mut unnamed = coin("FOO", 5.0);
        unnamed.id = "700".to_owned();
        unnamed.symbol.clear();
        let mut fetched = coin("FOO", 5.0);
        fetched.id = "700".to_owned();
        let mut crypto = Scripted::new(vec![Ok(vec![unnamed])], vec![Ok(vec![fetched])]);
        let result = run(
            "$foo",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "FOO: 5 USD (+2.5% 24h)");
        assert_eq!(crypto.calls, vec!["listings USD", "quotes FOO USD false"]);
    }

    #[test]
    fn ties_fall_back_to_ids_exchanges_types_and_names() {
        let mut first = coin("TWIN", 1.0);
        first.id = "902".to_owned();
        first.name = "Twin".to_owned();
        let mut second = first.clone();
        second.id = "901".to_owned();
        assert_eq!(
            compare_market_assets(&first, &second, "USD"),
            Ordering::Greater
        );

        let quote = |exchange: &str, asset_type: &str, name: &str| {
            let mut quote = listed_stock("ROCK", name, exchange, "USD");
            quote.asset_type = asset_type.to_owned();
            quote
        };
        let mut quotes = [
            quote("NYSE", "Equity", "Rock B"),
            quote("NYSE", "Equity", "Rock A"),
            quote("LSE", "Equity", "Rock C"),
            quote("NYSE", "ETF", "Rock D"),
        ];
        quotes.sort_by(|left, right| compare_stock_quotes("rock", left, right));
        assert_eq!(
            quotes
                .iter()
                .map(|quote| quote.name.as_str())
                .collect::<Vec<_>>(),
            vec!["Rock C", "Rock D", "Rock A", "Rock B"]
        );
    }

    #[test]
    fn conversion_menus_order_same_named_assets_by_id() -> Result<(), String> {
        let mut later = coin("DUP", 1.0);
        later.id = "20".to_owned();
        later.name = "Dup".to_owned();
        let mut earlier = later.clone();
        earlier.id = "10".to_owned();
        let result = run(
            "1 dup in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![later, earlier]], Vec::new()),
            &mut Stocks::default(),
        );
        let selection = result.selection.ok_or("conversion menu")?;
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.id.as_str())
                .collect::<Vec<_>>(),
            vec!["10", "20"]
        );
        Ok(())
    }

    #[test]
    fn listed_slugs_are_requested_by_slug_when_the_ticker_differs() {
        let mut listed = coin("LIBRA", 0.0);
        listed.id = "31".to_owned();
        listed.name = "Libra Finance".to_owned();
        listed.slug = "libra-finance".to_owned();
        let mut fetched = coin("LIBRA", 0.5);
        fetched.id = "31".to_owned();
        fetched.slug = "libra-finance".to_owned();
        let mut crypto = Scripted::ok(vec![vec![listed]], vec![Vec::new(), vec![fetched]]);
        let result = run(
            "libra-finance",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "LIBRA: 0.5 USD (+2.5% 24h)");
        // The listing had no usable quote: the symbol lookup finds nothing, so the
        // exact listed slug is fetched by slug.
        assert_eq!(
            crypto.calls,
            vec![
                "listings USD",
                "quotes LIBRA-FINANCE USD false",
                "quotes libra-finance USD true"
            ]
        );
    }

    #[test]
    fn partially_resolved_stock_fallbacks_report_the_missing_queries() {
        let result = run(
            "zzz, yyy",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![
                ("zzz".to_owned(), Some(stock("ZZZ"))),
                ("yyy".to_owned(), None),
            ]),
        );
        assert_eq!(
            result.text,
            "ZZZ: 123.45 USD (+1.25% 1d)\nI could not find these assets: YYY. Try the full name, an exchange-qualified ticker or the contract"
        );
        assert!(!result.no_assets_found);
    }

    #[test]
    fn canonical_conversions_keep_only_the_canonical_identity() {
        let mut impostor = coin("BTC", 1.0);
        impostor.id = "999".to_owned();
        let mut crypto = Scripted::ok(Vec::new(), vec![vec![impostor, coin("BTC", 50_000.0)]]);
        let result = run(
            "2 btc in usd",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "2 BTC = 100000 USD");
        assert_eq!(crypto.calls, vec!["listings USD", "quotes 1 USD false"]);
    }

    #[test]
    fn quotes_need_a_finite_positive_price() {
        let mut asset = coin("BTC", f64::NAN);
        assert!(!asset.quotes["USD"].is_usable());
        asset
            .quotes
            .insert("USD".to_owned(), coin("BTC", 0.0).quotes["USD"].clone());
        assert!(!asset.quotes["USD"].is_usable());
    }

    #[test]
    fn merging_keeps_known_values_and_adds_contracts_from_other_networks() {
        let mut existing = coin("ABC", 0.0);
        existing.contracts = vec![contract("mint")];
        let mut incoming = coin("ABC", 0.0);
        for quote in incoming.quotes.values_mut() {
            quote.percent_change_1h = None;
            quote.percent_change_7d = None;
            quote.percent_change_30d = None;
        }
        let mut other_network = contract("mint");
        other_network.network = "devnet".to_owned();
        let mut other_chain = contract("mint");
        other_chain.chain_id = "eclipse".to_owned();
        incoming.contracts = vec![contract("MINT"), other_network, other_chain];
        merge_asset(&mut existing, incoming);
        let quote = &existing.quotes["USD"];
        assert!(quote.price.abs() < f64::EPSILON);
        assert_eq!(quote.percent_change_1h, Some(1.0));
        assert_eq!(quote.percent_change_7d, Some(7.0));
        assert_eq!(quote.percent_change_30d, Some(30.0));
        assert_eq!(existing.contracts.len(), 3);
    }

    #[test]
    fn assets_without_ids_merge_only_on_matching_symbol_and_slug() {
        let unnamed = |symbol: &str, slug: &str| {
            let mut asset = coin(symbol, 1.0);
            asset.id = String::new();
            asset.slug = slug.to_owned();
            asset
        };
        let mut rows = vec![
            unnamed("ABC", "abc"),
            unnamed("ABC", "abc-two"),
            unnamed("XYZ", "abc"),
        ];
        unique_assets(&mut rows);
        assert_eq!(rows.len(), 3);
        let mut rows = vec![coin("BTC", 1.0), unnamed("ABC", "abc")];
        merge_assets(
            &mut rows,
            vec![unnamed("BTC", "btc"), unnamed("XYZ", "abc")],
        );
        assert_eq!(rows.len(), 4);
        // Without ids, the same symbol on another slug is another asset.
        let mut rows = vec![unnamed("ABC", "abc")];
        merge_assets(
            &mut rows,
            vec![unnamed("ABC", "abc-two"), unnamed("ABC", "abc")],
        );
        assert_eq!(
            rows.iter()
                .map(|asset| asset.slug.as_str())
                .collect::<Vec<_>>(),
            ["abc", "abc-two"]
        );
    }

    #[test]
    fn a_namesake_of_a_canonical_coin_is_dropped_from_the_listings() {
        let impostor = || {
            let mut impostor = coin("BTC", 1.0);
            impostor.id = "999".to_owned();
            impostor
        };
        // A list of coins takes every listed row with a requested symbol, so
        // only the canonical id tells Bitcoin from a token that copies its ticker.
        let mut crypto = Scripted::ok(
            vec![vec![
                impostor(),
                coin("BTC", 50_000.0),
                coin("ETH", 2_500.0),
            ]],
            Vec::new(),
        );
        let result = run(
            "btc, eth",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(
            result.text,
            "BTC: 50000 USD (+2.5% 24h)\nETH: 2500 USD (+2.5% 24h)"
        );
        assert_eq!(crypto.calls, vec!["listings USD"]);

        // With only the namesake listed, the canonical coin is fetched by id
        // and replaces it.
        let mut crypto = Scripted::ok(vec![vec![impostor()]], vec![vec![coin("BTC", 50_000.0)]]);
        let result = run(
            "btc",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            &mut crypto,
            &mut Stocks::default(),
        );
        assert_eq!(result.text, "BTC: 50000 USD (+2.5% 24h)");
        assert_eq!(crypto.calls, vec!["listings USD", "quotes 1 USD false"]);
    }

    #[test]
    fn canonical_requests_are_missing_until_their_own_id_has_a_usable_quote() {
        assert_eq!(
            missing_usable_tokens(&[coin("ETH", 1.0)], &["BTC".to_owned()], "USD"),
            vec!["BTC".to_owned()]
        );
    }

    #[test]
    fn crypto_symbol_detection_splits_on_commas_and_knows_stablecoins() {
        assert!(contains_unambiguous_crypto_symbol("foo,ltc"));
        assert!(contains_unambiguous_crypto_symbol("usdt"));
        assert!(!contains_unambiguous_crypto_symbol("foo"));
    }

    #[test]
    fn explicit_requests_skip_bare_dollar_signs_and_match_names() {
        assert_eq!(
            explicit_symbol_requests("$ btc $abc", &[]),
            vec!["ABC".to_owned()]
        );
        let mut asset = coin("EXC", 1.0);
        asset.name = "Example Coin".to_owned();
        asset.slug = "exc-other".to_owned();
        assert_eq!(
            explicit_slug_requests("examplecoin", &[asset]),
            vec!["EXAMPLECOIN".to_owned()]
        );
    }

    #[test]
    fn slug_requests_split_on_commas_and_spaces_and_skip_listed_symbols() {
        let named = |symbol: &str, name: &str| {
            let mut asset = coin(symbol, 1.0);
            asset.name = name.to_owned();
            asset
        };
        assert_eq!(
            explicit_slug_requests(
                "examplecoin, othercoin othercoin",
                &[named("EXC", "Examplecoin"), named("OTC", "Othercoin")]
            ),
            vec!["EXAMPLECOIN".to_owned(), "OTHERCOIN".to_owned()]
        );
        // A listed symbol is a symbol request, not a slug.
        assert!(explicit_slug_requests("longcoin", &[named("LONGCOIN", "Longcoin")]).is_empty());
    }

    #[test]
    fn a_request_with_a_usable_quote_is_not_missing() {
        assert!(
            missing_usable_tokens(&[coin("FOOCOIN", 1.0)], &["FOOCOIN".to_owned()], "USD")
                .is_empty()
        );
    }

    #[test]
    fn merging_keeps_a_usable_price_and_other_ids_apart() {
        let mut rows = vec![coin("BTC", 1.0)];
        merge_assets(&mut rows, vec![coin("BTC", 2.0), coin("ETH", 3.0)]);
        assert_eq!(
            rows.iter()
                .map(|asset| (asset.symbol.as_str(), asset.quotes["USD"].price))
                .collect::<Vec<_>>(),
            vec![("BTC", 1.0), ("ETH", 3.0)]
        );
    }

    #[test]
    fn slug_quotes_keep_only_the_requested_slugs() {
        let slugged = |slug: &str| {
            let mut asset = coin("EXC", 1.0);
            asset.slug = slug.to_owned();
            asset
        };
        let mut rows = vec![slugged("examplecoin"), slugged("other")];
        retain_requested_slugs(&mut rows, &["EXAMPLECOIN".to_owned()]);
        assert_eq!(
            rows.iter()
                .map(|asset| asset.slug.as_str())
                .collect::<Vec<_>>(),
            vec!["examplecoin"]
        );
    }

    #[test]
    fn a_query_of_several_unknown_words_goes_to_stocks_as_typed() {
        let nothing = Selection {
            rows: Vec::new(),
            count: 0,
            requested: Vec::new(),
            explicit_requested: Vec::new(),
        };
        let words = ["APPLE".to_owned(), "INC".to_owned()];
        assert_eq!(
            stock_fallback_query("apple inc", &nothing, &words),
            "apple inc"
        );
        assert_eq!(
            stock_fallback_query("apple inc", &nothing, &words[..1]),
            "APPLE"
        );
    }

    #[test]
    fn top_list_counts_include_unrequested_coins_within_the_count() {
        assert_eq!(select_assets("foo,5", &[coin("BTC", 1.0)]).rows.len(), 1);
        assert_eq!(requested_count("inf"), 0);
        assert_eq!(requested_count("-3"), 0);
    }

    #[test]
    fn invalid_market_metrics_rank_after_valid_ones() {
        assert_eq!(
            compare_market_metric(Some(f64::NAN), Some(1.0)),
            Ordering::Greater
        );
        assert_eq!(
            compare_market_metric(Some(1.0), Some(f64::INFINITY)),
            Ordering::Less
        );
    }

    #[test]
    fn conversions_with_unusable_amounts_render_nothing() {
        for amount in ["inf", "-1"] {
            let conversion = MarketConversion {
                amount: amount.to_owned(),
                source_symbol: "BTC".to_owned(),
                target_symbol: "USD".to_owned(),
                reverse: false,
            };
            assert_eq!(
                format_selected_conversion(&coin("BTC", 1.0), "USD", &conversion),
                ""
            );
        }
    }

    #[test]
    fn stock_ranking_handles_dotted_symbols_without_a_base_and_blank_queries() {
        let dotted = listed_stock(".L", "Dot", "LSE", "GBP");
        let trailing = listed_stock("ABC.", "Trailing", "NYSE", "USD");
        assert_eq!(
            compare_stock_quotes("abc", &dotted, &trailing),
            Ordering::Greater
        );
        // A blank query ranks both the same, so the tie-breakers decide.
        assert_eq!(compare_stock_quotes("", &dotted, &trailing), Ordering::Less);
        let other_exchange = listed_stock("ABC.", "Trailing", "LSE", "USD");
        assert_eq!(unique_stock_quotes(vec![trailing, other_exchange]).len(), 2);
    }

    #[test]
    fn stock_candidates_without_a_currency_show_the_target_currency() {
        let selection = MarketSelection {
            query: "meli".to_owned(),
            timeframe: None,
            target_symbol: "ARS".to_owned(),
            target_parameter: "ARS".to_owned(),
            conversion: None,
            candidates: vec![candidate("stock:MELI", "MELI", "MercadoLibre")],
        };
        assert!(format_market_selection(&selection, Locale::En).contains(": 1 ARS ("));
    }

    #[test]
    fn conversion_candidates_match_names_when_no_symbol_matches() {
        let mut named = coin("EXC", 1.0);
        named.name = "Example Coin".to_owned();
        named.slug = "exc-slug".to_owned();
        let candidates = conversion_candidates(
            vec![coin("BTC", 1.0), named],
            "examplecoin",
            "USD",
            &mut Scripted::default(),
            &mut Vec::new(),
        );
        assert_eq!(
            candidates
                .iter()
                .map(|asset| asset.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["EXC"]
        );
    }

    #[test]
    fn a_list_of_missing_tokens_never_triggers_a_single_slug_lookup() {
        for query in ["firstcoin,secondcoin", "firstcoin secondcoin"] {
            let mut crypto = Scripted::ok(vec![Vec::new()], Vec::new());
            let result = run(
                query,
                MarketPriceCommand::CryptoOnly,
                Locale::En,
                &mut crypto,
                &mut Stocks::default(),
            );
            assert!(result.no_assets_found, "{query}");
            assert_eq!(
                crypto.calls,
                ["listings USD", "quotes FIRSTCOIN,SECONDCOIN USD false"],
                "{query}"
            );
        }
    }

    #[test]
    fn short_or_canonical_missing_tickers_are_not_looked_up_as_slugs() {
        for query in ["zzz", "bitcoin"] {
            let mut crypto = Scripted::ok(vec![vec![coin("ETH", 1.0)]], Vec::new());
            let result = run(
                query,
                MarketPriceCommand::CryptoOnly,
                Locale::En,
                &mut crypto,
                &mut Stocks::default(),
            );
            assert!(result.no_assets_found, "{query}");
            assert!(!crypto.calls.iter().any(|call| call.ends_with(" true")));
        }
    }

    #[test]
    fn stock_scope_lists_comma_queries_and_skips_charts_for_merged_duplicates() {
        let result = run(
            "stock: aapl, msft",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![
                ("aapl".to_owned(), Some(stock("AAPL"))),
                ("msft".to_owned(), Some(stock("MSFT"))),
            ]),
        );
        assert!(result.selection.is_none());
        assert!(result.text.contains("AAPL"), "{}", result.text);
        assert!(result.text.contains("MSFT"), "{}", result.text);
        let result = run(
            "stock: aapl",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::default(),
            &mut stocks(vec![
                ("aapl".to_owned(), Some(stock("AAPL"))),
                ("AAPL".to_owned(), Some(stock("AAPL"))),
            ]),
        );
        assert!(result.chart.is_none());
        assert!(result.text.starts_with("AAPL"), "{}", result.text);
    }

    #[test]
    fn unambiguous_crypto_names_are_not_shadowed_by_a_matching_company() {
        let mut bitcoin = coin("BTC", 79_000.0);
        bitcoin.name = "Bitcoin".to_owned();
        bitcoin.slug = "bitcoin".to_owned();
        let mut company = stock("SATS");
        company.name = "EchoStar Corporation".to_owned();
        let result = run(
            "sats",
            MarketPriceCommand::Unified,
            Locale::En,
            &mut Scripted::ok(vec![vec![bitcoin.clone()]], vec![vec![bitcoin]]),
            &mut stocks(vec![("sats".to_owned(), Some(company))]),
        );
        assert!(result.text.starts_with("BTC: 79000 USD"), "{}", result.text);
        assert!(result.selection.is_none());
    }

    #[test]
    fn slug_requests_skip_short_and_dollar_prefixed_names() {
        let named = |name: &str| {
            let mut asset = coin("XYZ", 1.0);
            asset.name = name.to_owned();
            asset
        };
        assert!(explicit_slug_requests("abc", &[named("Abc")]).is_empty());
        assert!(explicit_slug_requests("$examplecoin", &[named("Examplecoin")]).is_empty());
    }

    #[test]
    fn a_listing_with_a_dot_only_ranks_first_when_its_base_is_the_query() {
        let quote = |symbol: &str, name: &str| listed_stock(symbol, name, "X", "USD");
        let order = |quotes: &mut [StockQuote]| {
            quotes.sort_by(|left, right| compare_stock_quotes("rock", left, right));
            quotes
                .iter()
                .map(|quote| quote.symbol.clone())
                .collect::<Vec<_>>()
        };
        // XYZ.L has nothing to do with "rock", so the real company comes first.
        let mut unrelated_dotted = [quote("XYZ.L", "Unrelated"), quote("ZZZ", "Rock Inc")];
        assert_eq!(order(&mut unrelated_dotted), vec!["ZZZ", "XYZ.L"]);
        // A name that merely contains the query still beats a name that does not.
        let mut contains = [quote("AAA", "Unrelated"), quote("ZZZ", "The rock")];
        assert_eq!(order(&mut contains), vec!["ZZZ", "AAA"]);
    }
}
