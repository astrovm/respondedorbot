//! Concrete adapter composition for the native Telegram runtime.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bot_adapters::bcra::{
    BcraTransport, ReqwestBcraTransport, TransportFailureKind as BcraTransportFailureKind,
    load_bcra, load_dollar_baselines, load_dollar_references,
};
use bot_adapters::billing_read::{BillingRepository, ChargeHistoryRow};
use bot_adapters::chat_bans::ChatBanRepository;
use bot_adapters::chat_config::{ChatConfigRepository, ChatConfigRepositoryError};
use bot_adapters::chat_limits::ChatLimitRepository;
use bot_adapters::coinmarketcap::{
    BitcoinPriceOutcome, CoinMarketCapMarketTransport, CoinMarketCapTransport, MarketRequest,
    MarketRequestKind, ReqwestCoinMarketCapTransport,
    TransportFailureKind as CoinMarketCapTransportFailureKind, fetch_bitcoin_price,
    load_market_assets,
};
use bot_adapters::criptoya::{
    CriptoYaRequest, CriptoYaTransport, DollarQuotesOutcome, ExchangeQuotesOutcome, ExchangeSide,
    HttpResponse as CriptoYaHttpResponse, ReqwestCriptoYaTransport, RuloMarketOutcome,
    TransportFailureKind as CriptoYaTransportFailureKind, cached_get_all, exchange_request,
    parse_dollar_quotes, parse_exchange_quotes, parse_rulo_market,
};
use bot_adapters::dollar::{
    DollarCache, DollarTransport, ReqwestDollarTransport,
    TransportFailureKind as DollarTransportFailureKind, load_dollar_market_with_history,
};
use bot_adapters::finviz::{
    FinvizTransport, ReqwestFinvizTransport, TransportFailureKind as FinvizTransportFailureKind,
};
use bot_adapters::firecrawl::ReqwestFirecrawlTransport;
use bot_adapters::giphy::{
    GiphyTransport, ReqwestGiphyTransport, TransportFailureKind as GiphyTransportFailureKind,
};
use bot_adapters::giphy_pool::{GiphyPoolCache, load_giphy_pool};
use bot_adapters::hacker_news::ReqwestHackerNewsTransport;
use bot_adapters::link_preview::{
    LinkPreviewTransport, PreviewFailure, PreviewInspection, PreviewRequest, PreviewResponse,
    ReqwestLinkPreviewTransport, download_oversized_video, inspect_with as inspect_link_preview,
};
use bot_adapters::openrouter_chat::{
    DEFAULT_OPENROUTER_BASE_URL, OpenRouterChatError, OpenRouterPricingCache,
    ReqwestOpenRouterTransport,
};
use bot_adapters::polymarket::{
    PolymarketTransport, ReqwestPolymarketTransport,
    TransportFailureKind as PolymarketTransportFailureKind, load_elections,
};
use bot_adapters::redis_chat_admin::{cache_chat_admin, get_cached_chat_admin};
use bot_adapters::redis_compaction_queue::RedisCompactionQueue;
use bot_adapters::redis_connection::RedisEndpoint;
use bot_adapters::redis_creditless_cap::RedisCreditlessCap;
use bot_adapters::redis_json_cache::{RedisJsonCache, RedisJsonCacheError};
use bot_adapters::redis_message_state::{RedisMessageState, RedisMessageStateError};
use bot_adapters::redis_task_store::{RedisTaskStore, RedisTaskStoreError};
use bot_adapters::redis_update_queue::RedisUpdateQueue;
use bot_adapters::request_cache::RequestCache;
use bot_adapters::stock_pool::{StockPoolCache, load_stock_pool};
use bot_adapters::telegram_actions::{ActionError, ActionOutcome, execute_with};
use bot_adapters::telegram_chat_admin::lookup_chat_admin_with;
use bot_adapters::telegram_http::{
    ReqwestTelegramTransport, TelegramTransport, TransportFailureKind,
};
use bot_adapters::telegram_polling::{PollOutcome, PollingError, poll_once_with};
use bot_adapters::token_signal::{
    ReqwestTokenSignalTransport, TokenSignalAdapter, TokenSignalCache, TokenSignalTransport,
};
use bot_adapters::weather::{
    ReqwestWeatherTransport, TransportFailureKind as WeatherTransportFailureKind, WeatherTransport,
    load_weather,
};
use bot_adapters::web_fetch::{
    FETCH_MAX_REDIRECTS, HostResolver, ReqwestWebFetchTransport, SystemHostResolver, TweetContent,
    WebFetchResponse, WebFetchTransport, WebFetchTransportError, fetch_public_image, fetch_tweet,
    is_public_http_url, is_tweet_link,
};
use bot_adapters::yahoo_finance::{
    ReqwestYahooFinanceTransport, TransportFailureKind as YahooTransportFailureKind,
    YahooFinanceTransport, load_quote as load_yahoo_quote, load_symbol as load_yahoo_symbol,
};
use bot_adapters::youtube_transcript::ReqwestYoutubeTranscriptTransport;
use bot_core::ai_reserve::VISION_OUTPUT_TOKEN_LIMIT;
use bot_core::charge_history::{ChargeHistoryEntry, ChargeHistoryGroup, ChargeHistoryPage};
use bot_core::chat_config::ChatConfig;
use bot_core::chat_model::ChatModel;
use bot_core::command_state::{
    BOT_MESSAGE_METADATA_TTL_SECONDS, CHAT_HISTORY_WRITE_LIMIT, CHAT_STATE_TTL_SECONDS,
    IncomingCommandWritePlan, OutgoingCommandWritePlan,
};
use bot_core::image_model::{ChatModels, ResolvedImageModel, SelectedImageModels};
use bot_core::links::replace_social_links;
use bot_core::market_prices::{
    CryptoAsset, CryptoMarketProvider, MarketCandidate, MarketConversion, MarketPriceCommand,
    UnifiedStockProvider, execute_market_price_candidate, execute_market_price_command,
    execute_stock_candidate,
};
use bot_core::stocks::{
    StockQuery, StockQuote, StockSearchCandidate, exchange_qualifier_readings, listed_on_exchange,
    plan_stock_query, rank_stock_quotes, yahoo_candidate_name_matches_query,
};
use bot_core::telegram_actions::TelegramAction;
use bot_core::telegram_commands::command_publication_actions;
use bot_core::telegram_input::{ChatId, MessageId};
use bot_core::telegram_payments::StarPaymentRecord;
use num_bigint::{BigInt, BigUint};
use serde_json::Value;
use thiserror::Error;

use crate::ai_dispatch::LinkImage;
use crate::chat_members_tool::{ChatMemberSource, ChatMembersTool};
use crate::chat_provider::OpenRouterChatStreamer;
use crate::chat_tool_loop::DEFAULT_MAX_TOOL_ROUNDS;
use crate::compaction_scheduler::production_compaction_scheduler;
use crate::conversation::ConversationToolFactory;
use crate::conversation::NativeConversation;
use crate::conversation::{CreditHold, ReplyCredits};
use crate::conversation_adapters::{PostgresConversationBilling, RedisConversationState};
use crate::dispatcher::{
    ActionReceipt, ActionSink, AdminCreditLogSource, AdminCreditSink, BcraLoad, BcraSource,
    BillingBalanceSource, BillingBalances, BillingTransferSink, BitcoinPriceSource,
    ChargeHistorySource, ChatBanStore, ChatConfigSource, ChatLimitStore, DiagnosticLog,
    DollarMarketLoad, DollarMarketSource, DollarQuotesSource, ElectionLoad, ElectionSource,
    GreetingPoolLoad, GreetingPoolSource, GroupAuthorizationDecision, GroupAuthorizer,
    GroupSpendingSource, LinkContext, LinkContextRequest, LinkReplacementLoad,
    LinkReplacementSource, MarketPriceLoad, MarketPriceSource, MessageStateSink, NativeDispatcher,
    OilPriceSource, OilQuoteLoad, RandomSource, RuloInputLoad, RuloSource, RuntimeValues,
    ScheduledTaskSource, StarPaymentReceipt, StarPaymentSink, StockPriceSource, StockQuotesLoad,
    TokenSignalLoad, TokenSignalSource, WeatherObservationLoad, WeatherSource,
};
use crate::error_text;
use crate::firecrawl_tool::FirecrawlTool;
use crate::hacker_news_tool::HackerNewsTool;
use crate::image_tool::{ImageTool, ProviderImageGenerator};
use crate::lightning_payments::{OpenNodeOptions, ProviderCheckout, opennode_provider};
use crate::market_tools::{CryptoPricesTool, DollarRatesTool, StockPricesTool, WeatherTool};
use crate::media::NativeMedia;
use crate::media_adapters::{
    FfmpegMediaProcessor, OpenRouterTranscriptionProvider, OpenRouterVisionProvider,
    RedisMediaCache, TelegramMediaFiles,
};
use crate::media_tools::{
    MediaBudget, MediaTool, MediaToolContext, PublicMediaFetcher, SharedCapturer,
    TelegramMediaSender,
};
use crate::native_tools::{NativeTool, NativeToolRegistry, StandardNativeToolBackend};
use crate::poll_tools::{PollTool, PollToolContext, TelegramPollSender};
use crate::polymarket_tool::PolymarketTool;
use crate::random_tool::RandomChoiceTool;
use crate::read_only_tool::read_only_tool;
use crate::reconciliation::ActiveOperationRegistry;
use crate::runtime::{DurableParallelUpdateHandler, PollingRuntime, UpdateSource};
use crate::task_tools::{
    BillingTaskFunds, RandomTaskIdSource, TaskCancelTool, TaskListTool, TaskSetTool,
    TaskToolContext,
};
use crate::tool_requests::{ExternalToolExecutor, ExternalToolbox, ValidatedNativeToolPorts};
use crate::venice::VeniceOptions;
use crate::web_fetch_tool::{SharedRenderer, WebFetchTool};
use crate::youtube::{NativeYoutubeContext, YoutubeContextRuntime};
use bot_adapters::redis_poll_store::RedisPollStore;

impl AdminCreditSink for BillingRepository {
    fn mint(&mut self, user_id: i64, amount: i64, operation_id: &str) -> Result<i64, String> {
        let amount = i32::try_from(amount)
            .map_err(|_| "admin credit amount exceeds the persistent range".to_owned())?;
        self.mint_user_credits(user_id, amount, Some(user_id), operation_id)
            .map_err(error_text)
    }
}

impl ChatLimitStore for ChatLimitRepository {
    fn hourly_limit(&mut self, chat_id: i64, user_id: i64) -> Result<Option<i64>, String> {
        ChatLimitRepository::hourly_limit(self, chat_id, user_id).map_err(error_text)
    }

    fn set(
        &mut self,
        chat_id: i64,
        user_id: i64,
        name: &str,
        hourly_limit: i64,
        set_by: i64,
    ) -> Result<(), String> {
        ChatLimitRepository::set(self, chat_id, user_id, name, hourly_limit, set_by)
            .map_err(error_text)
    }

    fn clear(&mut self, chat_id: i64, user_id: i64) -> Result<bool, String> {
        ChatLimitRepository::clear(self, chat_id, user_id).map_err(error_text)
    }

    fn list(&mut self, chat_id: i64) -> Result<Vec<bot_core::chat_limits::LimitedUser>, String> {
        ChatLimitRepository::list(self, chat_id).map_err(error_text)
    }
}

/// The members the bot has seen write in a chat, read from Redis on each
/// lookup so ban and limit commands can name someone by @username.
struct KnownMembers {
    redis_endpoint: RedisEndpoint,
}

impl ChatMemberSource for KnownMembers {
    fn members(&mut self, chat_id: &str) -> Result<Vec<(String, String)>, String> {
        RedisMessageState::new(&self.redis_endpoint)
            .map_err(error_text)?
            .members(chat_id)
    }
}

/// Spending comes from the billing ledger and names from the members the
/// bot has seen in the chat.
struct GroupSpending {
    billing: BillingRepository,
    redis_endpoint: RedisEndpoint,
    ledger_retention_days: i64,
}

impl GroupSpendingSource for GroupSpending {
    fn load(
        &mut self,
        chat_id: i64,
        days: i64,
        limit: usize,
    ) -> Result<Vec<bot_core::group_charges::GroupSpender>, String> {
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut spenders = self
            .billing
            .list_chat_ai_spenders(chat_id, days, limit)
            .map_err(error_text)?;
        // Names are best effort: without them the list shows ids.
        let members = RedisMessageState::new(&self.redis_endpoint)
            .map_err(error_text)
            .and_then(|mut state| state.members(&chat_id.to_string()))
            .map(|entries| bot_core::chat_members::decode_chat_members(&entries))
            .unwrap_or_default();
        for spender in &mut spenders {
            let user_id = spender.user_id.to_string();
            if let Some(member) = members.iter().find(|member| member.user_id == user_id) {
                spender.name =
                    bot_core::group_charges::spender_name(&member.first_name, &member.username);
            }
        }
        Ok(spenders)
    }

    fn max_days(&self) -> i64 {
        bot_core::group_charges::group_charges_max_days(self.ledger_retention_days)
    }
}

impl ChatBanStore for ChatBanRepository {
    fn is_banned(&mut self, chat_id: i64, user_id: i64) -> Result<bool, String> {
        ChatBanRepository::is_banned(self, chat_id, user_id).map_err(error_text)
    }

    fn ban(
        &mut self,
        chat_id: i64,
        user_id: i64,
        name: &str,
        banned_by: i64,
    ) -> Result<bool, String> {
        ChatBanRepository::ban(self, chat_id, user_id, name, banned_by).map_err(error_text)
    }

    fn unban(&mut self, chat_id: i64, user_id: i64) -> Result<bool, String> {
        ChatBanRepository::unban(self, chat_id, user_id).map_err(error_text)
    }

    fn list(&mut self, chat_id: i64) -> Result<Vec<bot_core::chat_bans::BannedUser>, String> {
        ChatBanRepository::list(self, chat_id).map_err(error_text)
    }
}

impl AdminCreditLogSource for BillingRepository {
    fn load(
        &mut self,
        limit: usize,
    ) -> Result<Vec<bot_core::admin_commands::CreditLogEntry>, String> {
        let limit = i64::try_from(limit).map_err(|_| "creditlog limit is too large".to_owned())?;
        self.list_recent_ai_settlement_results(limit)
            .map(|entries| {
                entries
                    .into_iter()
                    .map(|entry| bot_core::admin_commands::CreditLogEntry {
                        user_id: entry.user_id,
                        chat_id: entry.chat_id,
                        metadata: entry.metadata,
                        created_at: entry.created_at,
                    })
                    .collect()
            })
            .map_err(error_text)
    }
}

struct CoinMarketCapBitcoinPriceSource<T> {
    transport: T,
    api_key: String,
}

impl<T: CoinMarketCapTransport> BitcoinPriceSource for CoinMarketCapBitcoinPriceSource<T> {
    fn price(&mut self, currency: &str) -> Result<Option<f64>, String> {
        match fetch_bitcoin_price(&self.transport, &self.api_key, currency) {
            BitcoinPriceOutcome::Price(price) => Ok(Some(price)),
            BitcoinPriceOutcome::Missing => Ok(None),
            BitcoinPriceOutcome::HttpError { status_code } => {
                Err(format!("CoinMarketCap returned HTTP {status_code}"))
            }
            BitcoinPriceOutcome::InvalidJson => {
                Err("CoinMarketCap returned invalid JSON".to_owned())
            }
            BitcoinPriceOutcome::TransportError(kind) => {
                Err(format!("CoinMarketCap transport failed: {kind:?}"))
            }
        }
    }
}

struct CachedCoinMarketCap<'a, T, C> {
    transport: &'a T,
    cache: &'a mut C,
    api_key: &'a str,
    now_unix: i64,
    diagnostics: Vec<String>,
}

impl<T: CoinMarketCapMarketTransport, C: RequestCache> CryptoMarketProvider
    for CachedCoinMarketCap<'_, T, C>
{
    fn listings(&mut self, currency: &str) -> Result<Vec<CryptoAsset>, String> {
        self.load(currency, MarketRequestKind::Listings)
    }

    fn quotes(
        &mut self,
        identifiers: &[String],
        currency: &str,
        by_slug: bool,
    ) -> Result<Vec<CryptoAsset>, String> {
        self.load(
            currency,
            MarketRequestKind::Quotes {
                identifiers: identifiers.to_vec(),
                by_slug,
            },
        )
    }

    fn quotes_by_id(
        &mut self,
        identifiers: &[String],
        currency: &str,
    ) -> Result<Vec<CryptoAsset>, String> {
        self.load(
            currency,
            MarketRequestKind::QuotesById {
                identifiers: identifiers.to_vec(),
            },
        )
    }
}

impl<T: CoinMarketCapMarketTransport, C: RequestCache> CachedCoinMarketCap<'_, T, C> {
    fn load(
        &mut self,
        currency: &str,
        kind: MarketRequestKind,
    ) -> Result<Vec<CryptoAsset>, String> {
        let load = load_market_assets(
            self.transport,
            self.cache,
            &MarketRequest {
                api_key: self.api_key.to_owned(),
                currency: currency.to_owned(),
                kind,
            },
            self.now_unix,
        );
        self.diagnostics.extend(load.diagnostics);
        load.assets
            .ok_or_else(|| "provider returned no usable market data".to_owned())
    }
}

struct UnifiedStocks<'a, T, F, C> {
    source: &'a mut YahooStockPriceSource<T, F, C>,
    now_unix: i64,
    diagnostics: Vec<String>,
}

impl<T, F, C> UnifiedStockProvider for UnifiedStocks<'_, T, F, C>
where
    T: YahooFinanceTransport,
    F: FinvizTransport,
    C: RequestCache + StockPoolCache,
{
    fn lookup(&mut self, query: &str) -> Result<Option<Vec<(String, Option<StockQuote>)>>, String> {
        let load = self.source.load(query, self.now_unix);
        self.diagnostics.extend(load.diagnostics);
        Ok(load.quotes)
    }

    fn lookup_with_timeframe(
        &mut self,
        query: &str,
        timeframe: Option<&str>,
    ) -> Result<Option<Vec<(String, Option<StockQuote>)>>, String> {
        let load = self
            .source
            .load_with_timeframe(query, timeframe, self.now_unix);
        self.diagnostics.extend(load.diagnostics);
        Ok(load.quotes)
    }

    fn lookup_exact_with_timeframe(
        &mut self,
        query: &str,
        timeframe: Option<&str>,
    ) -> Result<Option<Vec<(String, Option<StockQuote>)>>, String> {
        let load = self
            .source
            .load_exact_with_timeframe(query, timeframe, self.now_unix);
        self.diagnostics.extend(load.diagnostics);
        Ok(load.quotes)
    }
}

struct NativeMarketPriceSource<T, C, Y, F, S> {
    transport: T,
    cache: C,
    api_key: String,
    stocks: YahooStockPriceSource<Y, F, S>,
}

struct NativeLinkReplacementSource<T, R, W> {
    transport: T,
    /// Short-timeout transport for optional AI link context.
    context_transport: T,
    /// Keeps AI link context off private and loopback addresses.
    context_resolver: R,
    /// Short-timeout transport for reading tweets and link pictures.
    context_fetch: W,
}

/// Runs the link reader the bot uses in production, for replaying real links.
pub fn read_live_link_context(request: LinkContextRequest<'_>) -> Result<LinkContext, String> {
    read_live_link_context_with(
        request,
        ReqwestLinkPreviewTransport::new,
        || ReqwestLinkPreviewTransport::with_timeout(AI_LINK_CONTEXT_REQUEST_TIMEOUT),
        || ReqwestWebFetchTransport::with_timeout(AI_LINK_CONTEXT_REQUEST_TIMEOUT),
    )
}

fn read_live_link_context_with(
    request: LinkContextRequest<'_>,
    preview: impl FnOnce() -> Result<ReqwestLinkPreviewTransport, PreviewFailure>,
    context_preview: impl FnOnce() -> Result<ReqwestLinkPreviewTransport, PreviewFailure>,
    context_fetch: impl FnOnce() -> Result<ReqwestWebFetchTransport, WebFetchTransportError>,
) -> Result<LinkContext, String> {
    Ok(NativeLinkReplacementSource {
        transport: preview().map_err(|error| format!("{error:?}"))?,
        context_transport: context_preview().map_err(|error| format!("{error:?}"))?,
        context_resolver: SystemHostResolver,
        context_fetch: context_fetch().map_err(|error| format!("{error:?}"))?,
    }
    .preview_context(request))
}

/// Links whose previews may feed one AI turn, and the wall-clock budget for
/// fetching them all.
const AI_LINK_CONTEXT_MAX_LINKS: usize = 3;
const AI_LINK_CONTEXT_DEADLINE: Duration = Duration::from_secs(4);
const AI_LINK_CONTEXT_REQUEST_TIMEOUT: Duration = Duration::from_secs(3);
/// Budget for the picture, on top of the text's, since a question about a
/// photo can't be answered without it.
const AI_LINK_IMAGE_DEADLINE: Duration = Duration::from_secs(4);

/// Fails requests once a shared deadline passes, so several optional
/// previews cannot stack their individual timeouts.
struct DeadlineLinkPreviewTransport<'a, T> {
    inner: &'a T,
    deadline: Instant,
}

impl<T: LinkPreviewTransport> LinkPreviewTransport for DeadlineLinkPreviewTransport<'_, T> {
    fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
        if Instant::now() >= self.deadline {
            return Err(PreviewFailure::Timeout);
        }
        self.inner.request(request)
    }
}

/// [`DeadlineLinkPreviewTransport`] for tweet and picture downloads.
struct DeadlineWebFetchTransport<'a, W> {
    inner: &'a W,
    deadline: Instant,
}

impl<W: WebFetchTransport> WebFetchTransport for DeadlineWebFetchTransport<'_, W> {
    fn get(&self, url: &str) -> Result<WebFetchResponse, WebFetchTransportError> {
        if Instant::now() >= self.deadline {
            return Err(WebFetchTransportError::Timeout);
        }
        self.inner.get(url)
    }
}

/// Requests only public hosts and follows redirects one hop at a time so every
/// hop is checked, since AI link context fetches any link a user sends.
struct PublicLinkPreviewTransport<'a, T, R> {
    inner: &'a T,
    resolver: &'a R,
}

impl<T: LinkPreviewTransport, R: HostResolver> LinkPreviewTransport
    for PublicLinkPreviewTransport<'_, T, R>
{
    fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
        let mut url = request.url.clone();
        for _ in 0..=FETCH_MAX_REDIRECTS {
            if !is_public_http_url(&url, self.resolver) {
                return Err(PreviewFailure::Request);
            }
            let response = self.inner.request(&PreviewRequest {
                url: url.clone(),
                method: request.method,
                follow_redirects: false,
            })?;
            let redirect = request.follow_redirects && (300..400).contains(&response.status_code);
            let Some(location) = response.location.as_deref().filter(|_| redirect) else {
                return Ok(response);
            };
            url = url::Url::parse(&url)
                .and_then(|base| base.join(location))
                .map_err(|_| PreviewFailure::Request)?
                .to_string();
        }
        Err(PreviewFailure::Request)
    }
}

fn is_youtube_link(url: &str) -> bool {
    url::Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| {
            let host = host.trim_start_matches("www.").trim_start_matches("m.");
            host == "youtu.be" || host == "youtube.com" || host.ends_with(".youtube.com")
        })
}

const MESSAGE_LINKS_HEADER: &str = "LINKS DEL MENSAJE:";
const REPLIED_LINKS_HEADER: &str = "LINKS DEL MENSAJE RESPONDIDO:";
const AI_TWEET_TEXT_MAX_CHARS: usize = 1_000;

/// One numbered entry per link, its address on the first line.
fn format_link_section(header: &str, links: &[Vec<String>]) -> Option<String> {
    let mut lines = vec![header.to_owned()];
    for (index, link) in links.iter().enumerate() {
        for (position, line) in link.iter().enumerate() {
            lines.push(if position == 0 {
                format!("{}. {line}", index + 1)
            } else {
                line.clone()
            });
        }
    }
    (!links.is_empty()).then(|| lines.join("\n"))
}

fn preview_lines(preview: &PreviewInspection) -> Vec<String> {
    let mut lines = vec![preview.final_url.clone()];
    if let Some(title) = bounded_link_text(preview.metadata.title.as_deref(), 160) {
        lines.push(format!("titulo: {title}"));
    }
    if let Some(description) = bounded_link_text(preview.metadata.description.as_deref(), 280) {
        lines.push(format!("descripcion: {description}"));
    }
    lines
}

fn tweet_lines(tweet: &TweetContent) -> Vec<String> {
    let text = |value: &str| bounded_link_text(Some(value), AI_TWEET_TEXT_MAX_CHARS);
    let mut lines = vec![tweet.url.clone()];
    if let Some(author) = text(&tweet.author) {
        lines.push(format!("autor: {author}"));
    }
    if let Some(date) = text(&tweet.date) {
        lines.push(format!("fecha: {date}"));
    }
    if let Some(body) = text(&tweet.text) {
        lines.push(format!("texto: {body}"));
    }
    if let Some(quote) = &tweet.quote {
        lines.push(format!(
            "cita a {}: {}",
            text(&quote.author).unwrap_or_default(),
            text(&quote.text).unwrap_or_default()
        ));
    }
    if !tweet.photos.is_empty() {
        lines.push(format!("fotos: {}", tweet.photos.len()));
    }
    if tweet.video_count > 0 {
        lines.push(format!("videos que no podés ver: {}", tweet.video_count));
    }
    lines
}

fn format_link_context(previews: &[PreviewInspection]) -> Option<String> {
    let links = previews.iter().map(preview_lines).collect::<Vec<_>>();
    format_link_section(MESSAGE_LINKS_HEADER, &links)
}

/// Links in `text` the AI context reads. YouTube has its own transcript path.
fn context_links(text: &str) -> Vec<&str> {
    let mut urls = Vec::new();
    let pattern = bot_core::regex_cache::cached_regex(r"https?://[^\s<>]+");
    let found = pattern.iter().flat_map(|pattern| pattern.find_iter(text));
    for url in found.map(|found| found.as_str()) {
        if !is_youtube_link(url) && !urls.contains(&url) {
            urls.push(url);
        }
    }
    urls
}

/// A picture a link leads to, and the link it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LinkPicture {
    image_url: Option<String>,
    source_url: String,
    /// The picture is the post's content, not a page's decoration, so the
    /// model should hear about it even when it can't see it.
    is_content: bool,
}

/// What reading one link gave: lines for the prompt, and its picture.
#[derive(Debug, Default)]
struct LinkRead {
    lines: Option<Vec<String>>,
    picture: Option<LinkPicture>,
}

fn read_tweet_link(tweet: &TweetContent) -> LinkRead {
    let picture = tweet
        .photos
        .first()
        .cloned()
        .map(Some)
        .or_else(|| tweet.media_unavailable.then_some(None))
        .map(|image_url| LinkPicture {
            image_url,
            source_url: tweet.url.clone(),
            is_content: true,
        });
    LinkRead {
        lines: Some(tweet_lines(tweet)),
        picture,
    }
}

fn read_preview_link(preview: &PreviewInspection) -> LinkRead {
    let has_text = preview.metadata.title.is_some() || preview.metadata.description.is_some();
    LinkRead {
        lines: has_text.then(|| preview_lines(preview)),
        picture: preview.metadata.image_url.clone().map(|url| LinkPicture {
            image_url: Some(url),
            source_url: preview.final_url.clone(),
            is_content: false,
        }),
    }
}

fn bounded_link_text(value: Option<&str>, limit: usize) -> Option<String> {
    let normalized = value?.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }
    if normalized.chars().count() <= limit {
        return Some(normalized);
    }
    let mut truncated = normalized
        .chars()
        .take(limit.saturating_sub(3))
        .collect::<String>();
    truncated.push_str("...");
    Some(truncated)
}

impl<T: LinkPreviewTransport, R: HostResolver, W: WebFetchTransport>
    NativeLinkReplacementSource<T, R, W>
{
    /// Downloads the first picture that works. Pictures that can't reach the
    /// model only matter if they're the post's content.
    fn link_image(
        &self,
        pictures: &[LinkPicture],
        wants_image: bool,
        diagnostics: &mut Vec<String>,
    ) -> LinkImage {
        let deadline = Instant::now() + AI_LINK_IMAGE_DEADLINE;
        let transport = DeadlineWebFetchTransport {
            inner: &self.context_fetch,
            deadline,
        };
        for picture in pictures.iter().filter(|_| wants_image) {
            let Some(image_url) = picture.image_url.as_deref() else {
                continue;
            };
            match fetch_public_image(&transport, &self.context_resolver, image_url) {
                Ok(bytes) => {
                    return LinkImage::Attached {
                        bytes: Arc::from(bytes),
                        source_url: picture.source_url.clone(),
                    };
                }
                Err(error) => diagnostics.push(format!("AI link image: {error:?}")),
            }
        }
        pictures
            .iter()
            .find(|picture| picture.is_content || wants_image)
            .map_or(LinkImage::None, |picture| LinkImage::Unavailable {
                source_url: picture.source_url.clone(),
            })
    }
}

impl<T: LinkPreviewTransport, R: HostResolver, W: WebFetchTransport> LinkReplacementSource
    for NativeLinkReplacementSource<T, R, W>
{
    fn load(&mut self, text: &str, now_unix: i64) -> LinkReplacementLoad {
        let mut previews = Vec::new();
        let replacement = replace_social_links(text, now_unix, |candidate| {
            let preview = inspect_link_preview(&self.transport, candidate);
            if preview.embeddable {
                previews.push(preview);
                true
            } else {
                false
            }
        });
        let context = format_link_context(&previews);
        let oversized_video = previews
            .iter()
            .find_map(|preview| download_oversized_video(&self.transport, preview));
        let image_url = previews
            .iter()
            .find_map(|preview| preview.metadata.image_url.clone());
        LinkReplacementLoad {
            replacement,
            context,
            oversized_video,
            image_url,
            diagnostics: Vec::new(),
        }
    }

    fn preview_context(&mut self, request: LinkContextRequest<'_>) -> LinkContext {
        let own_links = context_links(request.text);
        let replied_links = request
            .replied_text
            .map(context_links)
            .unwrap_or_default()
            .into_iter()
            .filter(|url| !own_links.contains(url));
        let deadline = Instant::now() + AI_LINK_CONTEXT_DEADLINE;
        let preview_deadline = DeadlineLinkPreviewTransport {
            inner: &self.context_transport,
            deadline,
        };
        let previews = PublicLinkPreviewTransport {
            inner: &preview_deadline,
            resolver: &self.context_resolver,
        };
        let tweets = DeadlineWebFetchTransport {
            inner: &self.context_fetch,
            deadline,
        };
        let read = |url: &str| match fetch_tweet(&tweets, &self.context_resolver, url) {
            Some(tweet) => read_tweet_link(&tweet),
            None => read_preview_link(&inspect_link_preview(&previews, url)),
        };
        let mut own_lines = Vec::new();
        let mut replied_lines = Vec::new();
        let mut pictures = Vec::new();
        let links = own_links
            .iter()
            .map(|url| (*url, true))
            .chain(replied_links.map(|url| (url, false)))
            .take(AI_LINK_CONTEXT_MAX_LINKS);
        for (url, is_own) in links {
            // The link fix already previewed these, so a page needs no second
            // look. Only a tweet has more to give: its photo.
            if is_own && request.own_links_known && !is_tweet_link(url) {
                continue;
            }
            let link = read(url);
            pictures.extend(link.picture);
            if is_own && request.own_links_known {
                continue;
            }
            if let Some(lines) = link.lines {
                if is_own {
                    own_lines.push(lines);
                } else {
                    replied_lines.push(lines);
                }
            }
        }
        if let Some(image_url) = request.own_image_url {
            pictures.push(LinkPicture {
                image_url: Some(image_url.to_owned()),
                source_url: own_links.first().copied().unwrap_or(image_url).to_owned(),
                is_content: false,
            });
        }
        let text = [
            format_link_section(MESSAGE_LINKS_HEADER, &own_lines),
            format_link_section(REPLIED_LINKS_HEADER, &replied_lines),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        let mut diagnostics = Vec::new();
        let image = self.link_image(&pictures, request.wants_image, &mut diagnostics);
        LinkContext {
            text: (!text.is_empty()).then(|| text.join("\n\n")),
            image,
            diagnostics,
        }
    }
}

impl<T, C, Y, F, S> MarketPriceSource for NativeMarketPriceSource<T, C, Y, F, S>
where
    T: CoinMarketCapMarketTransport,
    C: RequestCache,
    Y: YahooFinanceTransport,
    F: FinvizTransport,
    S: RequestCache + StockPoolCache,
{
    fn load(
        &mut self,
        query: &str,
        command: MarketPriceCommand,
        locale: bot_core::locale::Locale,
        now_unix: i64,
    ) -> MarketPriceLoad {
        let mut crypto = CachedCoinMarketCap {
            transport: &self.transport,
            cache: &mut self.cache,
            api_key: &self.api_key,
            now_unix,
            diagnostics: Vec::new(),
        };
        let mut stocks = UnifiedStocks {
            source: &mut self.stocks,
            now_unix,
            diagnostics: Vec::new(),
        };
        let mut execution =
            execute_market_price_command(query, command, locale, &mut crypto, &mut stocks);
        execution.diagnostics.extend(crypto.diagnostics);
        execution.diagnostics.extend(stocks.diagnostics);
        MarketPriceLoad {
            chart: execution.chart,
            selection: execution.selection,
            no_assets_found: execution.no_assets_found,
            text: execution.text,
            diagnostics: execution.diagnostics,
        }
    }

    fn load_candidate(
        &mut self,
        candidate: &MarketCandidate,
        timeframe: Option<&str>,
        target_symbol: &str,
        target_parameter: &str,
        conversion: Option<&MarketConversion>,
        _command: MarketPriceCommand,
        locale: bot_core::locale::Locale,
        now_unix: i64,
    ) -> MarketPriceLoad {
        if candidate.id.starts_with("stock:") {
            let mut stocks = UnifiedStocks {
                source: &mut self.stocks,
                now_unix,
                diagnostics: Vec::new(),
            };
            let execution = execute_stock_candidate(candidate, timeframe, locale, &mut stocks);
            let mut diagnostics = execution.diagnostics;
            diagnostics.extend(stocks.diagnostics);
            return MarketPriceLoad {
                chart: execution.chart,
                selection: execution.selection,
                no_assets_found: execution.no_assets_found,
                text: execution.text,
                diagnostics,
            };
        }
        let mut crypto = CachedCoinMarketCap {
            transport: &self.transport,
            cache: &mut self.cache,
            api_key: &self.api_key,
            now_unix,
            diagnostics: Vec::new(),
        };
        let execution = execute_market_price_candidate(
            candidate,
            timeframe,
            target_symbol,
            target_parameter,
            conversion,
            locale,
            &mut crypto,
        );
        let mut diagnostics = execution.diagnostics;
        diagnostics.extend(crypto.diagnostics);
        MarketPriceLoad {
            chart: execution.chart,
            selection: execution.selection,
            no_assets_found: execution.no_assets_found,
            text: execution.text,
            diagnostics,
        }
    }

    fn save_selection(&mut self, key: &str, value: &str, ttl_seconds: i64) -> Result<(), String> {
        self.cache.set(key, value, ttl_seconds).map_err(error_text)
    }

    fn load_selection(&mut self, key: &str) -> Result<Option<String>, String> {
        self.cache.get(key).map_err(error_text)
    }

    fn take_selection(&mut self, key: &str) -> Result<Option<String>, String> {
        self.cache.take(key).map_err(error_text)
    }

    fn claim(&mut self, key: &str, value: &str, ttl_seconds: i64) -> Result<bool, String> {
        self.cache
            .claim(key, value, ttl_seconds)
            .map_err(error_text)
    }

    fn release(&mut self, key: &str, value: &str) -> Result<bool, String> {
        self.cache.release(key, value).map_err(error_text)
    }

    fn clear_selection(&mut self, key: &str) -> Result<(), String> {
        self.cache
            .set(key, &Value::Null.to_string(), 1)
            .map_err(error_text)
    }
    fn render_chart(
        &mut self,
        chart: &bot_core::market_prices::MarketChart,
        now_unix: i64,
        utc_offset_hours: i64,
    ) -> Result<crate::dispatcher::MarketChartRender, String> {
        if chart.yahoo_symbol.trim().is_empty() {
            return Err("no verified market chart target".to_owned());
        }
        let transport = &self.stocks.yahoo_transport;
        let cache = &mut self.stocks.cache;
        let symbol = &chart.yahoo_symbol;
        let load = match chart.timeframe.as_deref() {
            Some(period) => bot_adapters::yahoo_finance::load_chart(
                transport,
                cache,
                symbol,
                now_unix,
                Some(period),
            ),
            None => {
                bot_adapters::yahoo_finance::load_default_chart(transport, cache, symbol, now_unix)
            }
        };
        let mut quote = load.quote.ok_or("market chart quote unavailable")?;
        quote.symbol = chart.symbol.clone();
        quote.name = chart.name.clone();
        let Some(period) = chart.timeframe.as_deref() else {
            // The chart covers the quote text's own change window and uses the
            // same cached quote, so the text needs no caption.
            let photo = bot_adapters::token_signal::render_market_chart(
                &quote,
                &load.candles,
                utc_offset_hours,
            )?;
            return Ok(crate::dispatcher::MarketChartRender {
                photo,
                caption: None,
            });
        };
        let photo = bot_adapters::token_signal::render_market_chart_for_period(
            &quote,
            &load.candles,
            period,
            utc_offset_hours,
        )?;
        let caption =
            bot_adapters::token_signal::market_chart_caption(&quote, &load.candles, period);
        Ok(crate::dispatcher::MarketChartRender {
            photo,
            caption: Some(caption),
        })
    }
}

struct CriptoYaDollarQuotesSource<T, C> {
    transport: T,
    cache: C,
}

struct CriptoYaDollarMarketSource<T, B, C> {
    transport: T,
    bcra_transport: B,
    cache: C,
}

struct NativeBcraSource<T, C> {
    transport: T,
    cache: C,
}

impl<T: BcraTransport, C: RequestCache> BcraSource for NativeBcraSource<T, C> {
    fn load(&mut self, locale: bot_core::locale::Locale, now_unix: i64) -> BcraLoad {
        let load = load_bcra(&self.transport, &mut self.cache, locale, now_unix);
        BcraLoad {
            text: load.text,
            diagnostics: load.diagnostics,
        }
    }
}

impl<T: DollarTransport, B: BcraTransport, C: DollarCache> DollarMarketSource
    for CriptoYaDollarMarketSource<T, B, C>
{
    fn load(
        &mut self,
        hours_ago: i64,
        locale: bot_core::locale::Locale,
        now_unix: i64,
    ) -> DollarMarketLoad {
        let references = load_dollar_references(&self.bcra_transport, &mut self.cache, now_unix);
        // Past a day, BCRA gives the wholesale rate, the TCRM 100 and the
        // band limits of the period's first day. The hourly snapshots still
        // come first for the rates they cover.
        let baselines = bot_core::dollar::uses_daily_baselines(hours_ago).then(|| {
            load_dollar_baselines(
                &self.bcra_transport,
                &mut self.cache,
                now_unix.saturating_sub(hours_ago.saturating_mul(3_600)),
                now_unix,
            )
        });
        let mut load = load_dollar_market_with_history(
            &self.transport,
            &mut self.cache,
            hours_ago,
            locale,
            now_unix,
            Some(&references),
            baselines.as_ref(),
        );
        load.diagnostics.extend(references.diagnostics);
        load.diagnostics.extend(references.itcrm_diagnostics);
        if let Some(baselines) = baselines {
            load.diagnostics.extend(baselines.diagnostics);
        }
        DollarMarketLoad {
            text: load.text,
            diagnostics: load.diagnostics,
        }
    }
}

impl<T: CriptoYaTransport + Sync, C: RequestCache> DollarQuotesSource
    for CriptoYaDollarQuotesSource<T, C>
{
    fn devo_quotes(&mut self) -> Result<Option<bot_core::devo::DevoQuotes>, String> {
        let outcome = cached_get_all(
            &self.transport,
            &mut self.cache,
            &[CriptoYaRequest::Dollar],
            current_unix_timestamp(),
        )
        .results
        .pop()
        .unwrap_or(Err(CriptoYaTransportFailureKind::Request))
        .map_or_else(DollarQuotesOutcome::TransportError, parse_dollar_quotes);
        match outcome {
            DollarQuotesOutcome::Quotes(quotes) => Ok(Some(quotes)),
            DollarQuotesOutcome::Missing => Ok(None),
            DollarQuotesOutcome::HttpError { status_code } => {
                Err(format!("CriptoYa returned HTTP {status_code}"))
            }
            DollarQuotesOutcome::InvalidJson => Err("CriptoYa returned invalid JSON".to_owned()),
            DollarQuotesOutcome::TransportError(kind) => {
                Err(format!("CriptoYa transport failed: {kind:?}"))
            }
        }
    }
}

struct CriptoYaRuloSource<T, C> {
    transport: T,
    cache: C,
}

fn exchange_quotes(
    label: &str,
    outcome: ExchangeQuotesOutcome,
) -> Result<Vec<bot_core::rulo::ExchangeQuote>, String> {
    match outcome {
        ExchangeQuotesOutcome::Quotes(quotes) => Ok(quotes),
        ExchangeQuotesOutcome::InvalidJson => {
            Err(format!("CriptoYa {label} returned invalid JSON"))
        }
        ExchangeQuotesOutcome::HttpError { status_code } => {
            Err(format!("CriptoYa {label} returned HTTP {status_code}"))
        }
        ExchangeQuotesOutcome::TransportError(kind) => {
            Err(format!("CriptoYa {label} transport failed: {kind:?}"))
        }
    }
}

impl<T: CriptoYaTransport + Sync, C: RequestCache> RuloSource for CriptoYaRuloSource<T, C> {
    fn rulo_input(&mut self) -> Result<RuloInputLoad, String> {
        // The dollar market and both USDT books are independent: serve fresh
        // ones from cache and fetch the rest concurrently.
        let load = cached_get_all(
            &self.transport,
            &mut self.cache,
            &[
                CriptoYaRequest::Dollar,
                exchange_request("USD"),
                exchange_request("ARS"),
            ],
            current_unix_timestamp(),
        );
        let mut results = load.results.into_iter();
        let mut next = || -> Result<CriptoYaHttpResponse, CriptoYaTransportFailureKind> {
            results
                .next()
                .unwrap_or(Err(CriptoYaTransportFailureKind::Request))
        };
        let market = next().map_or_else(RuloMarketOutcome::TransportError, parse_rulo_market);
        let exchange = |result: Result<CriptoYaHttpResponse, CriptoYaTransportFailureKind>,
                        side| {
            result.map_or_else(ExchangeQuotesOutcome::TransportError, |response| {
                parse_exchange_quotes(response, side)
            })
        };
        let usd_to_usdt = exchange(next(), ExchangeSide::Ask);
        let usdt_to_ars = exchange(next(), ExchangeSide::Bid);
        let mut input = match market {
            RuloMarketOutcome::Input(input) => input,
            RuloMarketOutcome::InvalidJson => {
                return Err("CriptoYa dollar market returned invalid JSON".to_owned());
            }
            RuloMarketOutcome::HttpError { status_code } => {
                return Err(format!(
                    "CriptoYa dollar market returned HTTP {status_code}"
                ));
            }
            RuloMarketOutcome::TransportError(kind) => {
                return Err(format!("CriptoYa dollar market transport failed: {kind:?}"));
            }
        };
        let mut diagnostics = load.diagnostics;
        match exchange_quotes("USDT/USD", usd_to_usdt) {
            Ok(quotes) => input.usd_to_usdt = quotes,
            Err(failure) => diagnostics.push(failure),
        }
        match exchange_quotes("USDT/ARS", usdt_to_ars) {
            Ok(quotes) => input.usdt_to_ars = quotes,
            Err(failure) => diagnostics.push(failure),
        }
        Ok(RuloInputLoad { input, diagnostics })
    }
}

struct GiphyGreetingPoolSource<T, C> {
    transport: T,
    cache: C,
    api_key: Option<String>,
}

impl<T: GiphyTransport, C: GiphyPoolCache> GreetingPoolSource for GiphyGreetingPoolSource<T, C> {
    fn pool(
        &mut self,
        category: bot_core::greeting_commands::GreetingCategory,
    ) -> GreetingPoolLoad {
        let load = load_giphy_pool(
            &self.transport,
            &mut self.cache,
            self.api_key.as_deref(),
            category,
            || rand::random_range(0..=100_u16),
        );
        GreetingPoolLoad {
            urls: load.urls,
            diagnostics: load.diagnostics,
        }
    }
}

struct OpenMeteoWeatherSource<T, C> {
    transport: T,
    cache: C,
}

impl<T: WeatherTransport, C: RequestCache> WeatherSource for OpenMeteoWeatherSource<T, C> {
    fn load(&mut self, location: &str, now_unix: i64) -> WeatherObservationLoad {
        let load = load_weather(&self.transport, &mut self.cache, location, now_unix);
        WeatherObservationLoad {
            observation: load.observation,
            diagnostics: load.diagnostics,
        }
    }
}

struct YahooOilPriceSource<T, C> {
    transport: T,
    cache: C,
}

impl<T: YahooFinanceTransport, C: RequestCache> OilPriceSource for YahooOilPriceSource<T, C> {
    fn load(&mut self, now_unix: i64) -> OilQuoteLoad {
        let brent = load_yahoo_quote(&self.transport, &mut self.cache, "BZ=F", now_unix);
        let wti = load_yahoo_quote(&self.transport, &mut self.cache, "CL=F", now_unix);
        let mut diagnostics = brent.diagnostics;
        diagnostics.extend(wti.diagnostics);
        OilQuoteLoad {
            brent: brent.quote,
            wti: wti.quote,
            diagnostics,
        }
    }
}

struct YahooStockPriceSource<T, F, C> {
    yahoo_transport: T,
    finviz_transport: F,
    cache: C,
}

impl<T, F, C> YahooStockPriceSource<T, F, C>
where
    T: YahooFinanceTransport,
    F: FinvizTransport,
    C: RequestCache + StockPoolCache,
{
    fn quote_with_timeframe(
        &mut self,
        symbol: &str,
        timeframe: Option<&str>,
        now_unix: i64,
        diagnostics: &mut Vec<String>,
    ) -> Option<StockQuote> {
        let load = bot_adapters::yahoo_finance::load_chart(
            &self.yahoo_transport,
            &mut self.cache,
            symbol,
            now_unix,
            timeframe,
        );
        diagnostics.extend(load.diagnostics);
        load.quote
    }

    fn quote_with_candidate(
        &mut self,
        candidate: &StockSearchCandidate,
        timeframe: Option<&str>,
        now_unix: i64,
        diagnostics: &mut Vec<String>,
    ) -> Option<StockQuote> {
        let mut quote =
            self.quote_with_timeframe(&candidate.symbol, timeframe, now_unix, diagnostics)?;
        if !quote.symbol.eq_ignore_ascii_case(&candidate.symbol) {
            diagnostics.push(format!(
                "Yahoo chart symbol mismatch requested={} returned={}",
                candidate.symbol, quote.symbol
            ));
            return None;
        }
        if !candidate.name.is_empty() {
            quote.name.clone_from(&candidate.name);
        }
        if !candidate.exchange.is_empty() {
            quote.exchange.clone_from(&candidate.exchange);
        }
        quote.asset_type.clone_from(&candidate.asset_type);
        Some(quote)
    }

    fn load_exact_with_timeframe(
        &mut self,
        query: &str,
        timeframe: Option<&str>,
        now_unix: i64,
    ) -> StockQuotesLoad {
        let symbol = query.trim().trim_start_matches('$');
        let mut diagnostics = Vec::new();
        let quote = if symbol.is_empty() {
            None
        } else {
            self.quote_with_timeframe(symbol, timeframe, now_unix, &mut diagnostics)
                .filter(|quote| {
                    if quote.symbol.eq_ignore_ascii_case(symbol) {
                        true
                    } else {
                        diagnostics.push(format!(
                            "Yahoo chart symbol mismatch requested={symbol} returned={}",
                            quote.symbol
                        ));
                        false
                    }
                })
        };
        StockQuotesLoad {
            quotes: Some(vec![(symbol.to_owned(), quote)]),
            diagnostics,
        }
    }

    fn resolve_candidates(
        &mut self,
        query: &str,
        now_unix: i64,
        diagnostics: &mut Vec<String>,
    ) -> Vec<StockSearchCandidate> {
        let load = load_yahoo_symbol(&self.yahoo_transport, &mut self.cache, query, now_unix);
        diagnostics.extend(load.diagnostics);
        load.candidates
    }

    fn candidates_for_query(
        candidates: Vec<StockSearchCandidate>,
        query: &str,
    ) -> Vec<StockSearchCandidate> {
        let normalized = query.trim().trim_start_matches('$');
        let qualified = is_qualified_symbol_query(normalized);
        let punctuation = has_provider_punctuation(normalized);
        let exact = candidates
            .iter()
            .find(|candidate| candidate.symbol.eq_ignore_ascii_case(normalized))
            .cloned();
        if let Some(exact) = exact
            && (qualified || punctuation)
        {
            return vec![exact];
        }
        if punctuation
            && candidates
                .iter()
                .any(|candidate| yahoo_candidate_name_matches_query(normalized, candidate))
        {
            return candidates;
        }
        if qualified || punctuation {
            return Vec::new();
        }
        candidates
    }

    /// Yahoo's search knows `TTWO`, not `TTWO:NASDAQ` or `NASDAQ:TTWO`, so
    /// an exchange-qualified query searches its ticker and keeps the
    /// listings on that exchange. Returns the searched text and candidates.
    fn discover_candidates<'q>(
        &mut self,
        query: &'q str,
        now_unix: i64,
        diagnostics: &mut Vec<String>,
    ) -> (&'q str, Vec<StockSearchCandidate>) {
        let readings = exchange_qualifier_readings(query);
        let mut searched = Vec::with_capacity(readings.len());
        for &(ticker, exchange) in &readings {
            let candidates = Self::candidates_for_query(
                self.resolve_candidates(ticker, now_unix, diagnostics),
                ticker,
            );
            let on_exchange = candidates
                .iter()
                .filter(|candidate| listed_on_exchange(exchange, &candidate.exchange))
                .cloned()
                .collect::<Vec<_>>();
            if !on_exchange.is_empty() {
                return (ticker, on_exchange);
            }
            searched.push((ticker, candidates));
        }
        // No listing on the named exchange. With a known code the ticker is
        // certain, so all its listings stay. With two unknown sides nothing
        // is shown: a guess finds the wrong company (`PSX:OGDC` would show
        // Phillips 66).
        if readings.len() == 1 {
            return searched.swap_remove(0);
        }
        match searched.first() {
            Some((ticker, _)) => (ticker, Vec::new()),
            None => (
                query,
                Self::candidates_for_query(
                    self.resolve_candidates(query, now_unix, diagnostics),
                    query,
                ),
            ),
        }
    }

    fn resolve_missing(
        &mut self,
        quotes: Vec<(String, Option<StockQuote>)>,
        timeframe: Option<&str>,
        now_unix: i64,
        discover_bare_tickers: bool,
        diagnostics: &mut Vec<String>,
    ) -> Vec<(String, Option<StockQuote>)> {
        let mut resolved = Vec::new();
        for (query, quote) in quotes {
            let discover = quote.is_none()
                || (discover_bare_tickers
                    && (is_bare_ticker_query(&query) || is_ambiguous_punctuation_query(&query)));
            if !discover {
                resolved.push((query, quote));
                continue;
            }
            let (search, candidates) = self.discover_candidates(&query, now_unix, diagnostics);
            let candidate_quotes = candidates
                .iter()
                .filter_map(|candidate| {
                    self.quote_with_candidate(candidate, timeframe, now_unix, diagnostics)
                })
                .collect::<Vec<_>>();
            let mut merged = unique_discovered_quotes(candidate_quotes);
            if let Some(direct_quote) = quote
                && !merged
                    .iter()
                    .any(|candidate| candidate.symbol.eq_ignore_ascii_case(&direct_quote.symbol))
            {
                merged.push(direct_quote);
            }
            if merged.is_empty() {
                resolved.push((query, None));
                continue;
            }
            rank_stock_quotes(search, &mut merged);
            merged.truncate(10);
            resolved.extend(merged.into_iter().map(|quote| (query.clone(), Some(quote))));
        }
        resolved
    }
}

fn is_bare_ticker_query(query: &str) -> bool {
    let normalized = query.trim().trim_start_matches('$');
    !normalized.is_empty()
        && normalized
            .chars()
            .all(|character| character.is_ascii_alphanumeric())
}

fn is_ascii_symbol_component(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric())
}

fn is_qualified_symbol_query(query: &str) -> bool {
    let normalized = query.trim().trim_start_matches('$');
    if normalized.is_empty() || normalized.chars().any(char::is_whitespace) {
        return false;
    }
    if let Some(index) = normalized.strip_prefix('^') {
        return is_ascii_symbol_component(index);
    }
    if let Some((base, suffix)) = normalized.split_once('=') {
        return !suffix.contains('=')
            && is_ascii_symbol_component(base)
            && is_ascii_symbol_component(suffix);
    }
    if let Some((base, suffix)) = normalized.split_once('.') {
        return !suffix.contains('.')
            && is_ascii_symbol_component(base)
            && is_ascii_symbol_component(suffix);
    }
    let Some((base, suffix)) = normalized.split_once('-') else {
        return false;
    };
    !suffix.contains('-')
        && base.chars().count() <= 4
        && suffix.chars().count() <= 4
        && is_ascii_symbol_component(base)
        && is_ascii_symbol_component(suffix)
}

fn has_provider_punctuation(query: &str) -> bool {
    let normalized = query.trim().trim_start_matches('$');
    !normalized.is_empty()
        && !normalized.chars().any(char::is_whitespace)
        && normalized
            .chars()
            .any(|character| matches!(character, '.' | '=' | '^' | '-'))
}

fn is_ambiguous_punctuation_query(query: &str) -> bool {
    has_provider_punctuation(query) && !is_qualified_symbol_query(query)
}

fn requires_symbol_identity_match(query: &str) -> bool {
    is_qualified_symbol_query(query) || is_ambiguous_punctuation_query(query)
}

fn unique_discovered_quotes(quotes: Vec<StockQuote>) -> Vec<StockQuote> {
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

impl<T, F, C> StockPriceSource for YahooStockPriceSource<T, F, C>
where
    T: YahooFinanceTransport,
    F: FinvizTransport,
    C: RequestCache + StockPoolCache,
{
    fn load(&mut self, query: &str, now_unix: i64) -> StockQuotesLoad {
        self.load_with_timeframe(query, None, now_unix)
    }

    fn load_with_timeframe(
        &mut self,
        query: &str,
        timeframe: Option<&str>,
        now_unix: i64,
    ) -> StockQuotesLoad {
        let plan = plan_stock_query(query);
        let mut diagnostics = Vec::new();
        let queries = if plan.needs_top_stocks {
            let pool = load_stock_pool(&self.finviz_transport, &mut self.cache);
            diagnostics.extend(pool.diagnostics);
            if pool.symbols.is_empty() {
                return StockQuotesLoad {
                    quotes: None,
                    diagnostics,
                };
            }
            pool.symbols
                .into_iter()
                .take(20)
                .map(|symbol| StockQuery {
                    original: symbol.clone(),
                    normalized: symbol.to_uppercase().trim_start_matches('$').to_owned(),
                    is_symbol: true,
                })
                .collect::<Vec<_>>()
        } else {
            plan.queries
        };

        let mut quotes = Vec::with_capacity(queries.len());
        for item in queries {
            let quote = item
                .is_symbol
                .then(|| {
                    self.quote_with_timeframe(
                        &item.normalized,
                        timeframe,
                        now_unix,
                        &mut diagnostics,
                    )
                })
                .flatten();
            let quote = if requires_symbol_identity_match(&item.normalized) {
                quote.filter(|quote| {
                    if quote.symbol.eq_ignore_ascii_case(&item.normalized) {
                        true
                    } else {
                        diagnostics.push(format!(
                            "Yahoo chart symbol mismatch requested={} returned={}",
                            item.normalized, quote.symbol
                        ));
                        false
                    }
                })
            } else {
                quote
            };
            quotes.push((item.original, quote));
        }
        let direct_quotes = quotes
            .iter()
            .filter_map(|(_, quote)| quote.clone())
            .collect::<Vec<_>>();
        if !plan.full_query_fallback || direct_quotes.len() == quotes.len() {
            return StockQuotesLoad {
                quotes: Some(self.resolve_missing(
                    quotes,
                    timeframe,
                    now_unix,
                    !plan.needs_top_stocks,
                    &mut diagnostics,
                )),
                diagnostics,
            };
        }

        let candidates = Self::candidates_for_query(
            self.resolve_candidates(&plan.raw_query, now_unix, &mut diagnostics),
            &plan.raw_query,
        );
        let full_quotes = candidates
            .iter()
            .filter_map(|candidate| {
                self.quote_with_candidate(candidate, timeframe, now_unix, &mut diagnostics)
            })
            .collect::<Vec<_>>();
        if !full_quotes.is_empty() {
            let mut resolved = quotes
                .iter()
                .filter_map(|(query, quote)| {
                    quote.clone().map(|quote| (query.clone(), Some(quote)))
                })
                .collect::<Vec<_>>();
            for quote in full_quotes {
                if !direct_quotes
                    .iter()
                    .any(|direct| direct.symbol.eq_ignore_ascii_case(&quote.symbol))
                {
                    resolved.push((plan.raw_query.clone(), Some(quote)));
                }
            }
            return StockQuotesLoad {
                quotes: Some(resolved),
                diagnostics,
            };
        }
        if direct_quotes.is_empty() {
            return StockQuotesLoad {
                quotes: Some(vec![(plan.raw_query, None)]),
                diagnostics,
            };
        }
        StockQuotesLoad {
            quotes: Some(self.resolve_missing(
                quotes,
                timeframe,
                now_unix,
                !plan.needs_top_stocks,
                &mut diagnostics,
            )),
            diagnostics,
        }
    }
    fn render_chart(
        &mut self,
        quote: &StockQuote,
        now_unix: i64,
        utc_offset_hours: i64,
    ) -> Result<Vec<u8>, String> {
        // The same cached quote as the text, with the candles of its change.
        let load = bot_adapters::yahoo_finance::load_default_chart(
            &self.yahoo_transport,
            &mut self.cache,
            &quote.symbol,
            now_unix,
        );
        let mut quote = quote.clone();
        if let Some(loaded) = &load.quote {
            quote.price = loaded.price;
            quote.variation = loaded.variation;
            quote.change_window = loaded.change_window;
        }
        bot_adapters::token_signal::render_market_chart(&quote, &load.candles, utc_offset_hours)
    }
}

struct PolymarketElectionSource<T, C> {
    transport: T,
    cache: C,
}

impl<T: PolymarketTransport, C: RequestCache> ElectionSource for PolymarketElectionSource<T, C> {
    fn load(&mut self, now_unix: i64) -> ElectionLoad {
        let load = load_elections(&self.transport, &mut self.cache, now_unix);
        ElectionLoad {
            events: load.events,
            live_prices: load.live_prices,
            diagnostics: load.diagnostics,
        }
    }
}

impl ChatConfigSource for ChatConfigRepository {
    type Error = ChatConfigRepositoryError;

    fn get(&mut self, chat_id: &str) -> Result<ChatConfig, Self::Error> {
        ChatConfigRepository::get(self, chat_id).map(|config| config.unwrap_or_default())
    }

    fn set(&mut self, chat_id: &str, config: &ChatConfig) -> Result<ChatConfig, Self::Error> {
        ChatConfigRepository::set(self, chat_id, config)
    }

    fn set_changed(
        &mut self,
        chat_id: &str,
        previous: &ChatConfig,
        config: &ChatConfig,
    ) -> Result<ChatConfig, Self::Error> {
        ChatConfigRepository::set_changed(self, chat_id, previous, config)
    }
}

impl StarPaymentSink for BillingRepository {
    fn record(&mut self, payment: &StarPaymentRecord) -> Result<StarPaymentReceipt, String> {
        let xtr_amount = i32::try_from(payment.xtr_amount)
            .map_err(|_| "Stars amount exceeds the PostgreSQL integer range".to_owned())?;
        let credits_awarded = i32::try_from(payment.credits_awarded)
            .map_err(|_| "credit amount exceeds the PostgreSQL integer range".to_owned())?;
        BillingRepository::record_star_payment(
            self,
            &payment.charge_id,
            payment.user_id,
            &payment.pack_id,
            xtr_amount,
            credits_awarded,
            Some(&payment.payload),
        )
        .map(|result| StarPaymentReceipt {
            inserted: result.inserted,
            user_balance: result.user_balance,
        })
        .map_err(error_text)
    }
}

impl BillingBalanceSource for BillingRepository {
    fn load(&mut self, user_id: i64, chat_id: Option<i64>) -> Result<BillingBalances, String> {
        let mut diagnostics = Vec::new();
        if let Err(error) = self.grant_onboarding_if_needed(user_id, 300) {
            diagnostics.push(format!(
                "billing onboarding grant user_id={user_id}: {error}"
            ));
        }
        let user_balance = self.get_balance("user", user_id).map_err(error_text)?;
        let chat_balance = chat_id
            .map(|chat_id| self.get_balance("chat", chat_id))
            .transpose()
            .map_err(error_text)?;
        Ok(BillingBalances {
            user_balance,
            chat_balance,
            diagnostics,
        })
    }
}

impl BillingTransferSink for BillingRepository {
    fn transfer(
        &mut self,
        user_id: i64,
        chat_id: i64,
        amount: i64,
        operation_id: &str,
    ) -> Result<bot_core::billing_commands::TransferResult, String> {
        let amount = i32::try_from(amount)
            .map_err(|_| "credit transfer amount exceeds the persistent range".to_owned())?;
        let result = self
            .transfer_user_to_chat(user_id, chat_id, amount, operation_id)
            .map_err(error_text)?;
        Ok(bot_core::billing_commands::TransferResult {
            transferred: result.transferred,
            user_balance: result.user_balance,
            chat_balance: result.chat_balance,
        })
    }

    fn transfer_to_user(
        &mut self,
        user_id: i64,
        recipient_id: i64,
        amount: i64,
        operation_id: &str,
    ) -> Result<bot_core::billing_commands::TransferResult, String> {
        let amount = i32::try_from(amount)
            .map_err(|_| "credit transfer amount exceeds the persistent range".to_owned())?;
        let result = self
            .transfer_user_to_user(user_id, recipient_id, amount, operation_id)
            .map_err(error_text)?;
        Ok(bot_core::billing_commands::TransferResult {
            transferred: result.transferred,
            user_balance: result.user_balance,
            chat_balance: result.chat_balance,
        })
    }
}

fn build_charge_history_page(
    rows: Vec<ChargeHistoryRow>,
    limit: usize,
    cursor_id: Option<i64>,
    direction: &str,
) -> ChargeHistoryPage {
    let mut groups = Vec::<ChargeHistoryGroup>::new();
    for row in rows {
        let entry = ChargeHistoryEntry {
            id: row.id,
            event_type: row.event_type,
            metadata: row.metadata,
        };
        if let Some(group) = groups
            .last_mut()
            .filter(|group| group.cursor_id == row.group_cursor)
        {
            group.entries.push(entry);
        } else {
            groups.push(ChargeHistoryGroup {
                cursor_id: row.group_cursor,
                created_at: row.group_created_at,
                entries: vec![entry],
            });
        }
    }
    let has_extra = groups.len() > limit;
    groups.truncate(limit);
    if direction == "newer" {
        groups.reverse();
    }
    ChargeHistoryPage {
        has_newer: if direction == "newer" {
            has_extra
        } else {
            cursor_id.is_some()
        },
        has_older: if direction == "newer" {
            cursor_id.is_some()
        } else {
            has_extra
        },
        newer_cursor: groups.first().map(|group| group.cursor_id),
        older_cursor: groups.last().map(|group| group.cursor_id),
        groups,
    }
}

impl ChargeHistorySource for BillingRepository {
    fn load(
        &mut self,
        user_id: i64,
        limit: usize,
        cursor_id: Option<i64>,
        direction: &str,
    ) -> Result<ChargeHistoryPage, String> {
        let query_limit = i64::try_from(limit.saturating_add(1))
            .map_err(|_| "charge history limit exceeds the query range".to_owned())?;
        let rows = self
            .list_user_ai_charge_rows(user_id, cursor_id, direction, query_limit)
            .map_err(error_text)?;
        Ok(build_charge_history_page(rows, limit, cursor_id, direction))
    }
}

pub struct TelegramUpdateSource<Transport> {
    transport: Transport,
    token: String,
    long_poll_seconds: u64,
}

impl<Transport> TelegramUpdateSource<Transport> {
    #[must_use]
    pub fn new(transport: Transport, token: &str, long_poll_timeout: Duration) -> Self {
        Self {
            transport,
            token: token.to_owned(),
            long_poll_seconds: long_poll_timeout.as_secs(),
        }
    }
}

impl<Transport: TelegramTransport> UpdateSource for TelegramUpdateSource<Transport> {
    fn poll(&mut self, offset: Option<i64>) -> Result<PollOutcome, PollingError> {
        poll_once_with(&self.transport, &self.token, offset, self.long_poll_seconds)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TelegramActionSinkError {
    #[error(transparent)]
    Adapter(#[from] ActionError),
    #[error("Telegram action was rate limited")]
    RateLimited { retry_after_seconds: Option<u64> },
    #[error("Telegram action failed with status {status_code:?}: {description}")]
    Failed {
        status_code: Option<u16>,
        description: String,
    },
    #[error("Telegram action transport failed: {0:?}")]
    Transport(TransportFailureKind),
}

pub struct TelegramActionSink<Transport> {
    transport: Transport,
    token: String,
    wait: Box<dyn FnMut(Duration) + Send>,
    delivery: TelegramDeliveryCoordinator,
    stream_delivery: Option<TelegramStreamDelivery>,
}

const TELEGRAM_ACTION_MAX_ATTEMPTS: usize = 3;
const TELEGRAM_ACTION_MAX_RETRY_SECONDS: u64 = 60;
const TELEGRAM_ACTION_DEFAULT_RETRY_SECONDS: u64 = 1;
const TELEGRAM_DELIVERY_LOCK_CLEANUP_THRESHOLD: usize = 1_024;

#[derive(Clone, Default)]
pub struct TelegramDeliveryCoordinator {
    locks: Arc<Mutex<HashMap<i64, Weak<Mutex<()>>>>>,
}

impl TelegramDeliveryCoordinator {
    fn delivery_lock(&self, chat_id: i64) -> Arc<Mutex<()>> {
        let mut locks = lock_unpoisoned(&self.locks);
        if let Some(lock) = locks.get(&chat_id).and_then(Weak::upgrade) {
            return lock;
        }
        if locks.len() >= TELEGRAM_DELIVERY_LOCK_CLEANUP_THRESHOLD {
            locks.retain(|_, lock| lock.strong_count() > 0);
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(chat_id, Arc::downgrade(&lock));
        lock
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn telegram_action_chat_id(action: &TelegramAction) -> Option<i64> {
    match action {
        TelegramAction::Ephemeral { action, .. } => telegram_action_chat_id(action),
        TelegramAction::SendMessage(message) => Some(message.chat_id.0),
        TelegramAction::SendDocument { chat_id, .. }
        | TelegramAction::SendAnimation { chat_id, .. }
        | TelegramAction::SendVideo { chat_id, .. }
        | TelegramAction::SendMedia { chat_id, .. }
        | TelegramAction::SendPhoto { chat_id, .. }
        | TelegramAction::EditMessagePhoto { chat_id, .. }
        | TelegramAction::SendInvoice { chat_id, .. }
        | TelegramAction::SendTyping { chat_id }
        | TelegramAction::EditMessage { chat_id, .. }
        | TelegramAction::EditMessageNoPreview { chat_id, .. }
        | TelegramAction::EditMessageReplyMarkup { chat_id, .. }
        | TelegramAction::DeleteMessage { chat_id, .. } => Some(chat_id.0),
        TelegramAction::SetCommands { .. }
        | TelegramAction::AnswerCallback { .. }
        | TelegramAction::AnswerPreCheckout { .. } => None,
    }
}

pub struct SystemRuntimeValues {
    instance_name: Option<String>,
}

const TELEGRAM_STREAM_MIN_DELIVERY_INTERVAL: Duration = Duration::from_secs(1);
// Leave room under Telegram's group limit for replies and final answers.
const TELEGRAM_STREAM_GROUP_DELIVERY_INTERVAL: Duration = Duration::from_secs(4);
const TELEGRAM_STREAM_MAX_RATE_LIMIT_PAUSE: Duration = Duration::from_secs(300);
const TELEGRAM_STREAM_THINKING_DOT_FRAMES: [&str; 3] = [".", "..", "..."];
// Each chat always maps to the same delivery thread, which keeps its edits in
// order, while a slow or rate-limited chat only shares its thread with the
// chats hashed next to it instead of every chat of the bot.
const TELEGRAM_STREAM_DELIVERY_SHARDS: usize = 4;

fn telegram_stream_delivery_interval(chat_id: i64) -> Duration {
    if chat_id < 0 {
        TELEGRAM_STREAM_GROUP_DELIVERY_INTERVAL
    } else {
        TELEGRAM_STREAM_MIN_DELIVERY_INTERVAL
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TelegramStreamKey {
    chat_id: i64,
    message_id: i64,
}

struct PendingTelegramStreamEdit {
    key: TelegramStreamKey,
    action: TelegramAction,
    final_response: Option<mpsc::Sender<Result<bool, TelegramActionSinkError>>>,
}

struct TelegramStreamThinkingAnimation {
    text: String,
    frame: usize,
    next_frame_at: std::time::Instant,
}

struct TelegramStreamFinalRetry {
    attempts: usize,
    retry_at: std::time::Instant,
}

#[derive(Default)]
struct TelegramStreamDeliveryState {
    pending: HashMap<TelegramStreamKey, PendingTelegramStreamEdit>,
    order: VecDeque<TelegramStreamKey>,
    last_intermediate_edit: HashMap<i64, std::time::Instant>,
    // Telegram's retry_after for a chat applies to every edit there, so
    // intermediate snapshots pause until it passes instead of retrying into it.
    rate_limited_until: HashMap<i64, std::time::Instant>,
    thinking: HashMap<TelegramStreamKey, TelegramStreamThinkingAnimation>,
    // Final answers rejected with retry_after wait here instead of sleeping on
    // the delivery thread, so the other chats of the shard keep flowing.
    final_retries: HashMap<TelegramStreamKey, TelegramStreamFinalRetry>,
}

enum TelegramStreamDeliveryDecision {
    Idle,
    Wait(Duration),
    Ready(PendingTelegramStreamEdit),
}

impl TelegramStreamDeliveryState {
    fn take_next(&mut self) -> TelegramStreamDeliveryDecision {
        self.enqueue_due_thinking_edits();
        let now = std::time::Instant::now();
        let final_key = self
            .order
            .iter()
            .copied()
            .find(|key| self.has_final(*key) && self.final_retry_wait(*key, now).is_zero());
        if let Some(key) = final_key
            && let Some(pending) = self.pending.remove(&key)
        {
            return TelegramStreamDeliveryDecision::Ready(pending);
        }

        let mut next_wait = self.next_thinking_wait(now);
        if let Some(wait) = self.next_final_retry_wait(now) {
            next_wait = Some(next_wait.map_or(wait, |current: Duration| current.min(wait)));
        }
        let keys = self.order.iter().copied().collect::<Vec<_>>();
        for key in keys {
            self.order.pop_front();
            if !self.pending.contains_key(&key) {
                continue;
            }
            if self.has_final(key) {
                // A final waiting out its retry_after keeps its place.
                self.order.push_back(key);
                continue;
            }
            let wait = self.intermediate_edit_wait(key.chat_id, now);
            if wait.is_zero()
                && let Some(pending) = self.pending.remove(&key)
            {
                return TelegramStreamDeliveryDecision::Ready(pending);
            }
            self.order.push_back(key);
            next_wait = Some(next_wait.map_or(wait, |current: Duration| current.min(wait)));
        }

        if self.pending.is_empty() {
            next_wait.map_or(
                TelegramStreamDeliveryDecision::Idle,
                TelegramStreamDeliveryDecision::Wait,
            )
        } else {
            TelegramStreamDeliveryDecision::Wait(
                next_wait.unwrap_or(TELEGRAM_STREAM_MIN_DELIVERY_INTERVAL),
            )
        }
    }

    fn enqueue_due_thinking_edits(&mut self) {
        let now = std::time::Instant::now();
        let due = self
            .thinking
            .iter_mut()
            .filter_map(|(key, animation)| {
                if animation.next_frame_at > now {
                    return None;
                }
                let text = format!(
                    "{}{}",
                    animation.text, TELEGRAM_STREAM_THINKING_DOT_FRAMES[animation.frame]
                );
                animation.frame = (animation.frame + 1) % TELEGRAM_STREAM_THINKING_DOT_FRAMES.len();
                animation.next_frame_at = now + telegram_stream_delivery_interval(key.chat_id);
                Some((*key, text))
            })
            .collect::<Vec<_>>();

        for (key, text) in due {
            if self
                .pending
                .get(&key)
                .is_some_and(|pending| pending.final_response.is_some())
            {
                continue;
            }
            if !self.pending.contains_key(&key) {
                self.order.push_back(key);
            }
            self.pending.insert(
                key,
                PendingTelegramStreamEdit {
                    key,
                    action: TelegramAction::EditMessageNoPreview {
                        chat_id: ChatId(key.chat_id),
                        message_id: MessageId(key.message_id),
                        text,
                        reply_markup: None,
                    },
                    final_response: None,
                },
            );
        }
    }

    fn has_final(&self, key: TelegramStreamKey) -> bool {
        self.pending
            .get(&key)
            .is_some_and(|pending| pending.final_response.is_some())
    }

    fn final_retry_wait(&self, key: TelegramStreamKey, now: std::time::Instant) -> Duration {
        self.final_retries
            .get(&key)
            .map_or(Duration::ZERO, |retry| {
                retry.retry_at.saturating_duration_since(now)
            })
    }

    fn next_final_retry_wait(&self, now: std::time::Instant) -> Option<Duration> {
        self.final_retries
            .iter()
            .filter(|(key, _)| self.has_final(**key))
            .map(|(_, retry)| retry.retry_at.saturating_duration_since(now))
            .min()
    }

    fn retry_final(
        &mut self,
        pending: PendingTelegramStreamEdit,
        attempts: usize,
        delay: Duration,
    ) {
        let key = pending.key;
        if self.has_final(key) {
            // A newer final answer arrived while this one was in flight.
            respond_to_stream_edit(pending.final_response, Ok(false));
            return;
        }
        if !self.pending.contains_key(&key) {
            self.order.push_back(key);
        }
        self.final_retries.insert(
            key,
            TelegramStreamFinalRetry {
                attempts,
                retry_at: std::time::Instant::now() + delay,
            },
        );
        self.pending.insert(key, pending);
    }

    fn next_thinking_wait(&self, now: std::time::Instant) -> Option<Duration> {
        self.thinking
            .values()
            .map(|animation| animation.next_frame_at.saturating_duration_since(now))
            .min()
    }

    fn intermediate_edit_wait(&self, chat_id: i64, now: std::time::Instant) -> Duration {
        let interval = self
            .last_intermediate_edit
            .get(&chat_id)
            .map_or(Duration::ZERO, |last| {
                telegram_stream_delivery_interval(chat_id)
                    .saturating_sub(now.saturating_duration_since(*last))
            });
        let rate_limit = self
            .rate_limited_until
            .get(&chat_id)
            .map_or(Duration::ZERO, |until| until.saturating_duration_since(now));
        interval.max(rate_limit)
    }

    fn pause_intermediate_edits(&mut self, chat_id: i64, duration: Duration) {
        let now = std::time::Instant::now();
        self.rate_limited_until.retain(|_, until| *until > now);
        // retry_after comes from the network; cap it so a hostile or broken
        // value can neither overflow Instant nor silence a chat indefinitely.
        self.rate_limited_until.insert(
            chat_id,
            now + duration.min(TELEGRAM_STREAM_MAX_RATE_LIMIT_PAUSE),
        );
    }

    fn mark_intermediate_edit_started(&mut self, chat_id: i64) {
        let now = std::time::Instant::now();
        self.last_intermediate_edit.retain(|chat_id, last| {
            now.saturating_duration_since(*last) < telegram_stream_delivery_interval(*chat_id)
        });
        self.last_intermediate_edit.insert(chat_id, now);
    }

    fn prune_inactive_intermediate_edit(&mut self, chat_id: i64) {
        let chat_is_active = self.pending.keys().any(|key| key.chat_id == chat_id)
            || self.thinking.keys().any(|key| key.chat_id == chat_id);
        if !chat_is_active {
            let now = std::time::Instant::now();
            if self
                .last_intermediate_edit
                .get(&chat_id)
                .is_some_and(|last| {
                    now.saturating_duration_since(*last)
                        >= telegram_stream_delivery_interval(chat_id)
                })
            {
                self.last_intermediate_edit.remove(&chat_id);
            }
            self.rate_limited_until.retain(|_, until| *until > now);
        }
    }
}

/// Asynchronous, latest-snapshot Telegram delivery for AI streams.
///
/// The provider callback only updates these queues. Dedicated workers perform
/// Telegram I/O, coalesce stale intermediate snapshots, and prioritize final
/// answers so provider streaming cannot be held behind Telegram edits. Chats
/// are sharded across the workers by id, so edits within a chat stay ordered
/// while one slow chat cannot hold back every other chat's answer.
#[derive(Clone)]
pub struct TelegramStreamDelivery {
    shards: Arc<[TelegramStreamDeliveryShard]>,
}

impl TelegramStreamDelivery {
    fn new<Transport>(
        transports: Vec<Transport>,
        token: &str,
        delivery: &TelegramDeliveryCoordinator,
    ) -> Self
    where
        Transport: TelegramTransport + Send + 'static,
    {
        let shards = transports
            .into_iter()
            .map(|transport| {
                let state = Arc::new(Mutex::new(TelegramStreamDeliveryState::default()));
                let (wake, receiver) = mpsc::sync_channel(1);
                let worker_state = Arc::clone(&state);
                let worker_token = token.to_owned();
                let worker_delivery = delivery.clone();
                thread::spawn(move || {
                    run_telegram_stream_delivery_worker(
                        transport,
                        worker_token,
                        worker_delivery,
                        receiver,
                        worker_state,
                    );
                });
                TelegramStreamDeliveryShard { state, wake }
            })
            .collect::<Vec<_>>();
        Self {
            shards: Arc::from(shards),
        }
    }

    fn shard(&self, chat_id: i64) -> Option<&TelegramStreamDeliveryShard> {
        let count = i64::try_from(self.shards.len()).ok()?;
        let index = usize::try_from(chat_id.checked_rem_euclid(count)?).ok()?;
        self.shards.get(index)
    }

    fn enqueue(&self, action: TelegramAction) -> bool {
        telegram_stream_key(&action).is_some_and(|key| {
            self.shard(key.chat_id)
                .is_some_and(|shard| shard.enqueue(key, action))
        })
    }

    fn start_thinking(&self, chat_id: ChatId, message_id: MessageId, text: &str) {
        if let Some(shard) = self.shard(chat_id.0) {
            shard.start_thinking(chat_id, message_id, text);
        }
    }

    fn stop_thinking(&self, chat_id: ChatId, message_id: MessageId) {
        if let Some(shard) = self.shard(chat_id.0) {
            shard.stop_thinking(chat_id, message_id);
        }
    }

    fn finalize(&self, action: TelegramAction) -> Result<bool, TelegramActionSinkError> {
        let Some(key) = telegram_stream_key(&action) else {
            return Err(TelegramActionSinkError::Adapter(ActionError::InvalidAction));
        };
        self.shard(key.chat_id)
            .ok_or_else(telegram_stream_delivery_unavailable)
            .and_then(|shard| shard.finalize(key, action))
    }

    fn cancel(&self, chat_id: ChatId, message_id: MessageId) {
        if let Some(shard) = self.shard(chat_id.0) {
            shard.cancel(chat_id, message_id);
        }
    }
}

/// One delivery worker's queue: every edit of the chats it owns.
#[derive(Clone)]
struct TelegramStreamDeliveryShard {
    state: Arc<Mutex<TelegramStreamDeliveryState>>,
    wake: SyncSender<()>,
}

impl TelegramStreamDeliveryShard {
    fn enqueue(&self, key: TelegramStreamKey, action: TelegramAction) -> bool {
        {
            let mut state = lock_unpoisoned(&self.state);
            if state
                .pending
                .get(&key)
                .is_some_and(|pending| pending.final_response.is_some())
            {
                return true;
            }
            if !state.pending.contains_key(&key) {
                state.order.push_back(key);
            }
            state.pending.insert(
                key,
                PendingTelegramStreamEdit {
                    key,
                    action,
                    final_response: None,
                },
            );
        }
        self.notify(key)
    }

    fn start_thinking(&self, chat_id: ChatId, message_id: MessageId, text: &str) {
        let key = TelegramStreamKey {
            chat_id: chat_id.0,
            message_id: message_id.0,
        };
        {
            let mut state = lock_unpoisoned(&self.state);
            state.thinking.insert(
                key,
                TelegramStreamThinkingAnimation {
                    text: text.to_owned(),
                    frame: 1,
                    next_frame_at: std::time::Instant::now()
                        + telegram_stream_delivery_interval(chat_id.0),
                },
            );
        }
        let _ = self.wake.try_send(());
    }

    fn stop_thinking(&self, chat_id: ChatId, message_id: MessageId) {
        let key = TelegramStreamKey {
            chat_id: chat_id.0,
            message_id: message_id.0,
        };
        let mut state = lock_unpoisoned(&self.state);
        if state.thinking.remove(&key).is_some()
            && state
                .pending
                .get(&key)
                .is_some_and(|pending| pending.final_response.is_none())
        {
            state.pending.remove(&key);
        }
        state.prune_inactive_intermediate_edit(key.chat_id);
        let _ = self.wake.try_send(());
    }

    fn finalize(
        &self,
        key: TelegramStreamKey,
        action: TelegramAction,
    ) -> Result<bool, TelegramActionSinkError> {
        let (response_sender, response_receiver) = mpsc::channel();
        let superseded_response = {
            let mut state = lock_unpoisoned(&self.state);
            state.final_retries.remove(&key);
            if !state.pending.contains_key(&key) {
                state.order.push_back(key);
            }
            state
                .pending
                .insert(
                    key,
                    PendingTelegramStreamEdit {
                        key,
                        action,
                        final_response: Some(response_sender),
                    },
                )
                .and_then(|pending| pending.final_response)
        };
        if let Some(response) = superseded_response {
            let _ = response.send(Ok(false));
        }
        if !self.notify(key) {
            self.remove_pending(key);
            return Err(telegram_stream_delivery_unavailable());
        }
        response_receiver
            .recv()
            .unwrap_or_else(|_| Err(telegram_stream_delivery_unavailable()))
    }

    fn cancel(&self, chat_id: ChatId, message_id: MessageId) {
        let key = TelegramStreamKey {
            chat_id: chat_id.0,
            message_id: message_id.0,
        };
        let response = {
            let mut state = lock_unpoisoned(&self.state);
            let response = state
                .pending
                .remove(&key)
                .and_then(|pending| pending.final_response);
            state.thinking.remove(&key);
            state.final_retries.remove(&key);
            state.prune_inactive_intermediate_edit(key.chat_id);
            response
        };
        respond_to_stream_edit(response, Ok(false));
        let _ = self.wake.try_send(());
    }

    fn notify(&self, key: TelegramStreamKey) -> bool {
        match self.wake.try_send(()) {
            Ok(()) | Err(TrySendError::Full(())) => true,
            Err(TrySendError::Disconnected(())) => {
                self.remove_pending(key);
                false
            }
        }
    }

    fn remove_pending(&self, key: TelegramStreamKey) {
        let mut state = lock_unpoisoned(&self.state);
        let _ = state.pending.remove(&key);
        state.final_retries.remove(&key);
        state.prune_inactive_intermediate_edit(key.chat_id);
    }
}

fn telegram_stream_key(action: &TelegramAction) -> Option<TelegramStreamKey> {
    match action {
        TelegramAction::EditMessage {
            chat_id,
            message_id,
            ..
        }
        | TelegramAction::EditMessageNoPreview {
            chat_id,
            message_id,
            ..
        } => Some(TelegramStreamKey {
            chat_id: chat_id.0,
            message_id: message_id.0,
        }),
        _ => None,
    }
}

fn telegram_stream_delivery_unavailable() -> TelegramActionSinkError {
    TelegramActionSinkError::Transport(TransportFailureKind::Request)
}

fn fail_pending_telegram_stream_edits(state: &Arc<Mutex<TelegramStreamDeliveryState>>) {
    let pending = {
        let mut state = lock_unpoisoned(state);
        state.order.clear();
        state.thinking.clear();
        state.last_intermediate_edit.clear();
        state.rate_limited_until.clear();
        state.final_retries.clear();
        state
            .pending
            .drain()
            .filter_map(|(_, pending)| pending.final_response)
            .collect::<Vec<_>>()
    };
    for response in pending {
        let _ = response.send(Err(telegram_stream_delivery_unavailable()));
    }
}

fn run_telegram_stream_delivery_worker<Transport>(
    transport: Transport,
    token: String,
    delivery: TelegramDeliveryCoordinator,
    receiver: mpsc::Receiver<()>,
    state: Arc<Mutex<TelegramStreamDeliveryState>>,
) where
    Transport: TelegramTransport + Send + 'static,
{
    let sink = TelegramActionSink::new(transport, &token).with_delivery_coordinator(delivery);
    loop {
        if receiver.recv().is_err() {
            fail_pending_telegram_stream_edits(&state);
            return;
        }
        loop {
            let decision = lock_unpoisoned(&state).take_next();
            match decision {
                TelegramStreamDeliveryDecision::Idle => break,
                TelegramStreamDeliveryDecision::Wait(wait) => match receiver.recv_timeout(wait) {
                    Ok(()) | Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        fail_pending_telegram_stream_edits(&state);
                        return;
                    }
                },
                TelegramStreamDeliveryDecision::Ready(pending) => {
                    let key = pending.key;
                    if pending.final_response.is_some() {
                        deliver_telegram_stream_final(&sink, &state, pending);
                    } else {
                        deliver_telegram_stream_intermediate(&sink, &state, pending);
                    }
                    lock_unpoisoned(&state).prune_inactive_intermediate_edit(key.chat_id);
                }
            }
        }
    }
}

fn telegram_stream_rate_limit_delay(retry_after_seconds: Option<u64>) -> Duration {
    Duration::from_secs(
        retry_after_seconds
            .unwrap_or(TELEGRAM_ACTION_DEFAULT_RETRY_SECONDS)
            .clamp(1, TELEGRAM_STREAM_MAX_RATE_LIMIT_PAUSE.as_secs()),
    )
}

/// Delivers a final edit; transient failures park it in the shard queue
/// until its retry time rather than sleeping on the delivery thread.
fn deliver_telegram_stream_final<Transport: TelegramTransport>(
    sink: &TelegramActionSink<Transport>,
    state: &Mutex<TelegramStreamDeliveryState>,
    pending: PendingTelegramStreamEdit,
) {
    let key = pending.key;
    let attempts = lock_unpoisoned(state)
        .final_retries
        .remove(&key)
        .map_or(1, |retry| retry.attempts + 1);
    let result = match sink.execute_once(pending.action.clone()) {
        Ok(ActionOutcome::Completed { .. }) => Ok(true),
        Ok(outcome) => {
            if attempts < TELEGRAM_ACTION_MAX_ATTEMPTS
                && let Some(delay) = telegram_stream_final_retry_delay(&outcome)
            {
                let mut state = lock_unpoisoned(state);
                state.pause_intermediate_edits(key.chat_id, delay);
                state.retry_final(pending, attempts, delay);
                return;
            }
            Ok(false)
        }
        Err(error) => Err(TelegramActionSinkError::from(error)),
    };
    respond_to_stream_edit(pending.final_response, result);
}

fn respond_to_stream_edit(
    response: Option<mpsc::Sender<Result<bool, TelegramActionSinkError>>>,
    result: Result<bool, TelegramActionSinkError>,
) {
    if let Some(response) = response {
        let _ = response.send(result);
    }
}

fn telegram_stream_final_retry_delay(outcome: &ActionOutcome) -> Option<Duration> {
    match outcome {
        ActionOutcome::RateLimited {
            retry_after_seconds,
        } => Some(telegram_stream_rate_limit_delay(*retry_after_seconds)),
        ActionOutcome::TransportFailed(
            TransportFailureKind::Timeout | TransportFailureKind::Connection,
        )
        | ActionOutcome::Failed {
            status_code: Some(500..=599),
            ..
        } => Some(Duration::from_secs(1)),
        _ => None,
    }
}

fn deliver_telegram_stream_intermediate<Transport: TelegramTransport>(
    sink: &TelegramActionSink<Transport>,
    state: &Mutex<TelegramStreamDeliveryState>,
    pending: PendingTelegramStreamEdit,
) {
    let chat_id = pending.key.chat_id;
    lock_unpoisoned(state).mark_intermediate_edit_started(chat_id);
    let started = std::time::Instant::now();
    match sink.execute_once(pending.action) {
        Ok(ActionOutcome::Completed { .. }) => {}
        Ok(ActionOutcome::RateLimited {
            retry_after_seconds,
        }) => {
            let delay = telegram_stream_rate_limit_delay(retry_after_seconds);
            lock_unpoisoned(state).pause_intermediate_edits(chat_id, delay);
            eprintln!(
                "Telegram intermediate AI edits paused for {}s after a rate limit: chat_id={chat_id}",
                delay.as_secs(),
            );
        }
        Ok(outcome) => {
            eprintln!(
                "Telegram intermediate AI edit was not delivered: elapsed_ms={} outcome={outcome:?}",
                started.elapsed().as_millis(),
            );
        }
        Err(error) => {
            eprintln!(
                "Telegram intermediate AI edit failed: elapsed_ms={} error={error}",
                started.elapsed().as_millis(),
            );
        }
    }
}

impl SystemRuntimeValues {
    #[must_use]
    pub const fn new(instance_name: Option<String>) -> Self {
        Self { instance_name }
    }
}

impl RuntimeValues for SystemRuntimeValues {
    fn unix_timestamp(&mut self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs().min(i64::MAX as u64) as i64)
    }

    fn instance_name(&self) -> Option<&str> {
        self.instance_name.as_deref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SystemRandomError {
    #[error("random range must contain at least one value")]
    EmptyRange,
    #[error("random range is too large for this platform")]
    RangeTooLarge,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemRandomSource;

fn random_biguint_below(upper_exclusive: &BigUint) -> Result<BigUint, SystemRandomError> {
    if upper_exclusive == &BigUint::from(0_u8) {
        return Err(SystemRandomError::EmptyRange);
    }
    let bit_count = upper_exclusive.bits();
    let byte_count =
        usize::try_from(bit_count.div_ceil(8)).map_err(|_| SystemRandomError::RangeTooLarge)?;
    let retained_bits = bit_count % 8;
    loop {
        let mut bytes = vec![0_u8; byte_count];
        rand::fill(&mut bytes);
        if retained_bits != 0 {
            let mask = (1_u8 << retained_bits) - 1;
            bytes[byte_count - 1] &= mask;
        }
        let candidate = BigUint::from_bytes_le(&bytes);
        if &candidate < upper_exclusive {
            return Ok(candidate);
        }
    }
}

impl RandomSource for SystemRandomSource {
    type Error = SystemRandomError;

    fn choice_index(&mut self, upper_exclusive: usize) -> Result<usize, Self::Error> {
        if upper_exclusive == 0 {
            return Err(SystemRandomError::EmptyRange);
        }
        Ok(rand::random_range(0..upper_exclusive))
    }

    fn inclusive_integer(&mut self, start: &BigInt, end: &BigInt) -> Result<BigInt, Self::Error> {
        let width = end - start + BigInt::from(1_u8);
        let Some(upper_exclusive) = width.to_biguint() else {
            return Err(SystemRandomError::EmptyRange);
        };
        let offset = random_biguint_below(&upper_exclusive)?;
        Ok(start + BigInt::from(offset))
    }
}

pub struct RedisCommandState {
    state: RedisMessageState,
}

struct RedisScheduledTaskSource {
    store: RedisTaskStore,
}

impl ScheduledTaskSource for RedisScheduledTaskSource {
    fn list(
        &mut self,
        chat_id: &str,
    ) -> Result<Vec<bot_core::scheduled_tasks::ScheduledTask>, String> {
        self.store
            .list_chat_tasks(chat_id)
            .map(|documents| {
                documents
                    .into_iter()
                    .map(|document| document.task)
                    .collect()
            })
            .map_err(error_text)
    }

    fn cancel(
        &mut self,
        task_id: &bot_core::scheduled_tasks::TaskId,
        chat_id: &str,
    ) -> Result<bool, String> {
        self.store
            .cancel_task(task_id.as_str(), chat_id)
            .map_err(error_text)
    }

    fn run_now(
        &mut self,
        task_id: &bot_core::scheduled_tasks::TaskId,
        chat_id: &str,
    ) -> Result<bool, String> {
        self.store
            .request_run_now(
                task_id.as_str(),
                chat_id,
                current_unix_timestamp(),
                crate::task_tools::TASK_RECORD_TTL_SECONDS,
            )
            .map(|document| document.is_some())
            .map_err(error_text)
    }
}

fn task_admin_transport(
    transport: Result<ReqwestTelegramTransport, TransportFailureKind>,
) -> Result<ReqwestTelegramTransport, String> {
    transport.map_err(|kind| format!("{kind:?}"))
}

pub struct TelegramGroupAuthorizer<Transport> {
    transport: Transport,
    token: String,
    redis_endpoint: RedisEndpoint,
}

impl<Transport> TelegramGroupAuthorizer<Transport> {
    #[must_use]
    pub fn new(transport: Transport, token: &str, redis_endpoint: &RedisEndpoint) -> Self {
        Self {
            transport,
            token: token.to_owned(),
            redis_endpoint: redis_endpoint.clone(),
        }
    }
}

impl<Transport: TelegramTransport> GroupAuthorizer for TelegramGroupAuthorizer<Transport> {
    fn authorize(&mut self, chat_id: &str, user_id: &str) -> GroupAuthorizationDecision {
        let mut diagnostics = Vec::new();
        match get_cached_chat_admin(&self.redis_endpoint, chat_id, user_id) {
            Ok(Some(is_admin)) => {
                return GroupAuthorizationDecision {
                    is_admin,
                    diagnostics,
                };
            }
            Ok(None) => {}
            Err(error) => diagnostics.push(format!("chat-admin cache read: {error}")),
        }
        let lookup = lookup_chat_admin_with(&self.transport, &self.token, chat_id, user_id);
        diagnostics.extend(labeled_error("chat-admin lookup", lookup.as_ref().err()));
        let lookup = lookup.ok();
        let is_admin = lookup.as_ref().is_some_and(|lookup| lookup.is_admin);
        diagnostics.extend(lookup.and_then(|lookup| lookup.diagnostic));
        let cached = cache_chat_admin(&self.redis_endpoint, chat_id, user_id, is_admin, 300);
        diagnostics.extend(labeled_error("chat-admin cache write", cached.err()));
        GroupAuthorizationDecision {
            is_admin,
            diagnostics,
        }
    }
}

impl RedisCommandState {
    pub fn new(endpoint: &RedisEndpoint) -> Result<Self, RedisMessageStateError> {
        RedisMessageState::new(endpoint).map(|state| Self { state })
    }
}

impl MessageStateSink for RedisCommandState {
    type Error = RedisMessageStateError;

    fn record_incoming(&mut self, plan: &IncomingCommandWritePlan) -> Result<(), Self::Error> {
        let _stored = self.state.save_message(
            &plan.message,
            CHAT_STATE_TTL_SECONDS,
            CHAT_HISTORY_WRITE_LIMIT,
        )?;
        if let Some(member) = &plan.member {
            self.state.save_chat_member(
                &member.key,
                &member.user_id,
                &member.payload,
                CHAT_STATE_TTL_SECONDS,
            )?;
        }
        Ok(())
    }

    fn record_outgoing(&mut self, plan: &OutgoingCommandWritePlan) -> Result<(), Self::Error> {
        let _stored = self.state.save_message(
            &plan.message,
            CHAT_STATE_TTL_SECONDS,
            CHAT_HISTORY_WRITE_LIMIT,
        )?;
        if let Some(metadata) = &plan.metadata {
            self.state.set_value(
                &metadata.key,
                &metadata.payload,
                BOT_MESSAGE_METADATA_TTL_SECONDS,
            )?;
        }
        Ok(())
    }
}

impl<Transport> TelegramActionSink<Transport> {
    #[must_use]
    pub fn new(transport: Transport, token: &str) -> Self {
        Self {
            transport,
            token: token.to_owned(),
            wait: Box::new(std::thread::sleep),
            delivery: TelegramDeliveryCoordinator::default(),
            stream_delivery: None,
        }
    }

    #[must_use]
    pub fn with_delivery_coordinator(mut self, delivery: TelegramDeliveryCoordinator) -> Self {
        self.delivery = delivery;
        self
    }

    #[must_use]
    pub fn with_stream_delivery(mut self, delivery: TelegramStreamDelivery) -> Self {
        self.stream_delivery = Some(delivery);
        self
    }

    #[cfg(test)]
    fn with_wait<Wait>(mut self, wait: Wait) -> Self
    where
        Wait: FnMut(Duration) + Send + 'static,
    {
        self.wait = Box::new(wait);
        self
    }
}

impl<Transport: TelegramTransport> TelegramActionSink<Transport> {
    fn execute_once(&self, action: TelegramAction) -> Result<ActionOutcome, ActionError> {
        let delivery_lock =
            telegram_action_chat_id(&action).map(|chat_id| self.delivery.delivery_lock(chat_id));
        let _delivery_guard = delivery_lock.as_deref().map(lock_unpoisoned);
        execute_with(&self.transport, &self.token, action)
    }

    fn execute_with_retry(&mut self, action: TelegramAction) -> Result<ActionOutcome, ActionError> {
        let delivery_lock =
            telegram_action_chat_id(&action).map(|chat_id| self.delivery.delivery_lock(chat_id));
        let _delivery_guard = delivery_lock.as_deref().map(lock_unpoisoned);
        let mut attempts = 0;
        loop {
            attempts += 1;
            let outcome = execute_with(&self.transport, &self.token, action.clone())?;
            match outcome {
                ActionOutcome::RateLimited {
                    retry_after_seconds,
                } if attempts < TELEGRAM_ACTION_MAX_ATTEMPTS
                    && retry_after_seconds
                        .is_none_or(|seconds| seconds <= TELEGRAM_ACTION_MAX_RETRY_SECONDS) =>
                {
                    // Waiting holds this worker and the chat's delivery lock,
                    // so only short flood waits are waited out here.
                    let seconds = retry_after_seconds
                        .unwrap_or(TELEGRAM_ACTION_DEFAULT_RETRY_SECONDS)
                        .max(1);
                    (self.wait)(Duration::from_secs(seconds));
                }
                // A refused or dropped connect never reached Telegram, so
                // sending again cannot deliver the action twice. Timeouts
                // might have been delivered and are not retried here.
                ActionOutcome::TransportFailed(TransportFailureKind::Connection)
                    if attempts < TELEGRAM_ACTION_MAX_ATTEMPTS =>
                {
                    let seconds = TELEGRAM_ACTION_DEFAULT_RETRY_SECONDS
                        .saturating_mul(u64::try_from(attempts).unwrap_or(u64::MAX));
                    (self.wait)(Duration::from_secs(seconds));
                }
                outcome => return Ok(outcome),
            }
        }
    }
}

impl<Transport: TelegramTransport> ActionSink for TelegramActionSink<Transport> {
    type Error = TelegramActionSinkError;

    /// Telegram rejects the request itself with 400 (for example a message
    /// that no longer exists) or 403 (the bot was blocked or removed), so
    /// sending it again would fail the same way.
    fn is_permanent_failure(&self, error: &Self::Error) -> bool {
        matches!(
            error,
            TelegramActionSinkError::Failed {
                status_code: Some(400 | 403),
                ..
            }
        )
    }

    fn is_private_message_refusal(&self, error: &Self::Error) -> bool {
        matches!(
            error,
            TelegramActionSinkError::Failed {
                status_code: Some(400),
                description,
            } if description.contains("BOT_NOT_ADMIN")
        )
    }

    fn execute(&mut self, action: TelegramAction) -> Result<ActionReceipt, Self::Error> {
        match self.execute_with_retry(action)? {
            ActionOutcome::Completed { message_id } => Ok(ActionReceipt {
                message_id: message_id.map(bot_core::telegram_input::MessageId),
            }),
            ActionOutcome::RateLimited {
                retry_after_seconds,
            } => Err(TelegramActionSinkError::RateLimited {
                retry_after_seconds,
            }),
            ActionOutcome::Failed {
                status_code,
                description,
            } => Err(TelegramActionSinkError::Failed {
                status_code,
                description,
            }),
            ActionOutcome::TransportFailed(failure) => {
                Err(TelegramActionSinkError::Transport(failure))
            }
        }
    }

    fn try_edit(&mut self, action: TelegramAction) -> Result<bool, Self::Error> {
        Ok(matches!(
            self.execute_with_retry(action)?,
            ActionOutcome::Completed { .. }
        ))
    }

    fn invoice_link(&mut self, action: TelegramAction) -> Result<Option<String>, Self::Error> {
        bot_adapters::telegram_actions::create_invoice_link_with(
            &self.transport,
            &self.token,
            action,
        )
        .map_err(Into::into)
    }

    fn try_invoice(&mut self, action: TelegramAction) -> Result<bool, Self::Error> {
        Ok(matches!(
            self.execute_with_retry(action)?,
            ActionOutcome::Completed { .. }
        ))
    }

    fn try_animation(&mut self, action: TelegramAction) -> Result<bool, Self::Error> {
        Ok(matches!(
            self.execute_with_retry(action)?,
            ActionOutcome::Completed { .. }
        ))
    }

    fn try_video(&mut self, action: TelegramAction) -> Result<Option<ActionReceipt>, Self::Error> {
        Ok(match self.execute_with_retry(action)? {
            ActionOutcome::Completed { message_id } => Some(ActionReceipt {
                message_id: message_id.map(bot_core::telegram_input::MessageId),
            }),
            ActionOutcome::RateLimited { .. }
            | ActionOutcome::Failed { .. }
            | ActionOutcome::TransportFailed(_) => None,
        })
    }

    fn try_photo(&mut self, action: TelegramAction) -> Result<Option<ActionReceipt>, Self::Error> {
        Ok(match self.execute_with_retry(action)? {
            ActionOutcome::Completed { message_id } => Some(ActionReceipt {
                message_id: message_id.map(bot_core::telegram_input::MessageId),
            }),
            ActionOutcome::RateLimited { .. }
            | ActionOutcome::Failed { .. }
            | ActionOutcome::TransportFailed(_) => None,
        })
    }

    fn enqueue_stream_edit(&mut self, action: TelegramAction) -> Result<bool, Self::Error> {
        if let Some(delivery) = self.stream_delivery.as_ref() {
            Ok(delivery.enqueue(action))
        } else {
            self.try_edit(action)
        }
    }

    fn finalize_stream_edit(&mut self, action: TelegramAction) -> Result<bool, Self::Error> {
        if let Some(delivery) = self.stream_delivery.as_ref() {
            delivery.finalize(action)
        } else {
            self.try_edit(action)
        }
    }

    fn cancel_stream_edits(&mut self, chat_id: ChatId, message_id: MessageId) {
        if let Some(delivery) = self.stream_delivery.as_ref() {
            delivery.cancel(chat_id, message_id);
        }
    }

    fn start_stream_thinking(&mut self, chat_id: ChatId, message_id: MessageId, text: &str) {
        if let Some(delivery) = self.stream_delivery.as_ref() {
            delivery.start_thinking(chat_id, message_id, text);
        }
    }

    fn stop_stream_thinking(&mut self, chat_id: ChatId, message_id: MessageId) {
        if let Some(delivery) = self.stream_delivery.as_ref() {
            delivery.stop_thinking(chat_id, message_id);
        }
    }
}

impl<Transport, Cache> TokenSignalSource for TokenSignalAdapter<Transport, Cache>
where
    Transport: TokenSignalTransport,
    Cache: TokenSignalCache,
{
    fn load(&mut self, query: &bot_core::token_signals::SignalQuery) -> TokenSignalLoad {
        let load = self.load_query(query);
        TokenSignalLoad {
            signal: load.signal,
            diagnostics: load.diagnostics,
        }
    }

    fn load_token(&mut self, token: &bot_core::token_signals::TokenAddress) -> TokenSignalLoad {
        let load = TokenSignalAdapter::load_token(self, token);
        TokenSignalLoad {
            signal: load.signal,
            diagnostics: load.diagnostics,
        }
    }

    fn load_candidates(
        &mut self,
        query: &bot_core::token_signals::SignalQuery,
    ) -> bot_core::token_signals::TokenSignalCandidates {
        TokenSignalAdapter::load_candidates(self, query)
    }

    fn render_period_photo(
        &mut self,
        signal: &bot_core::token_signals::TokenSignal,
        period: &str,
        now: i64,
        utc_offset_hours: i64,
    ) -> Result<Vec<u8>, String> {
        TokenSignalAdapter::render_period_photo(self, signal, period, now, utc_offset_hours)
    }

    fn period_candles(
        &mut self,
        signal: &bot_core::token_signals::TokenSignal,
        period: &str,
        now: i64,
    ) -> Result<Vec<Vec<f64>>, String> {
        TokenSignalAdapter::period_candles(self, signal, period, now)
    }

    fn load_state(
        &mut self,
        signal_id: &str,
    ) -> Result<Option<bot_core::token_signals::SignalState>, String> {
        TokenSignalAdapter::load_state(self, signal_id)
    }

    fn save_state(
        &mut self,
        signal_id: &str,
        state: &bot_core::token_signals::SignalState,
    ) -> Result<(), String> {
        TokenSignalAdapter::save_state(self, signal_id, state)
    }

    fn clear_state(&mut self, signal_id: &str) -> Result<(), String> {
        TokenSignalAdapter::clear_state(self, signal_id)
    }
}

/// Try every menu, since they are independent, and report the first failure.
pub fn publish_telegram_commands<Actions: ActionSink>(
    actions: &mut Actions,
) -> Result<(), Actions::Error> {
    let mut first_error = None;
    for action in command_publication_actions() {
        if let Err(error) = actions.execute(action) {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

pub const UPDATE_WORKER_COUNT: usize = 8;
pub const UPDATE_QUEUE_CAPACITY: usize = 100;

pub type ConcreteNativeDispatcher = NativeDispatcher<
    ChatConfigRepository,
    TelegramActionSink<ReqwestTelegramTransport>,
    RedisCommandState,
    SystemRuntimeValues,
    SystemRandomSource,
    TelegramGroupAuthorizer<ReqwestTelegramTransport>,
>;

pub type ConcreteNativeRuntime = PollingRuntime<
    TelegramUpdateSource<ReqwestTelegramTransport>,
    DurableParallelUpdateHandler<ConcreteNativeDispatcher, RedisUpdateQueue>,
>;

#[derive(Debug, Error)]
pub enum CompositionError {
    #[error("could not construct Telegram polling transport: {0:?}")]
    PollingTransport(TransportFailureKind),
    #[error("could not construct Telegram action transport: {0:?}")]
    ActionTransport(TransportFailureKind),
    #[error("could not construct Telegram chat-admin transport: {0:?}")]
    AdminTransport(TransportFailureKind),
    #[error("could not construct Telegram media transport: {0:?}")]
    MediaTransport(TransportFailureKind),
    #[error("could not construct CoinMarketCap transport: {0:?}")]
    CoinMarketCapTransport(CoinMarketCapTransportFailureKind),
    #[error("could not construct CoinMarketCap Redis cache: {0}")]
    CoinMarketCapCache(RedisJsonCacheError),
    #[error("could not construct CriptoYa transport: {0:?}")]
    CriptoYaTransport(CriptoYaTransportFailureKind),
    #[error("could not construct dollar-market transport: {0:?}")]
    DollarTransport(DollarTransportFailureKind),
    #[error("could not construct dollar-market Redis cache: {0}")]
    DollarCache(RedisJsonCacheError),
    #[error("could not construct BCRA transport: {0:?}")]
    BcraTransport(BcraTransportFailureKind),
    #[error("could not construct BCRA Redis cache: {0}")]
    BcraCache(RedisJsonCacheError),
    #[error("could not construct Giphy transport: {0:?}")]
    GiphyTransport(GiphyTransportFailureKind),
    #[error("could not construct Giphy Redis cache: {0}")]
    GiphyCache(RedisJsonCacheError),
    #[error("could not construct social-link preview transport: {0:?}")]
    LinkPreviewTransport(bot_adapters::link_preview::PreviewFailure),
    #[error("could not construct link context fetch transport: {0}")]
    LinkContextFetch(WebFetchTransportError),
    #[error("could not construct Open-Meteo transport: {0:?}")]
    WeatherTransport(WeatherTransportFailureKind),
    #[error("could not construct weather Redis cache: {0}")]
    WeatherCache(RedisJsonCacheError),
    #[error("could not construct Yahoo Finance transport: {0:?}")]
    YahooTransport(YahooTransportFailureKind),
    #[error("could not construct Yahoo Finance Redis cache: {0}")]
    YahooCache(RedisJsonCacheError),
    #[error("could not construct stock Yahoo Finance transport: {0:?}")]
    StockYahooTransport(YahooTransportFailureKind),
    #[error("could not construct Finviz transport: {0:?}")]
    FinvizTransport(FinvizTransportFailureKind),
    #[error("could not construct stock Redis cache: {0}")]
    StockCache(RedisJsonCacheError),
    #[error("could not construct Polymarket transport: {0:?}")]
    PolymarketTransport(PolymarketTransportFailureKind),
    #[error("could not construct Polymarket Redis cache: {0}")]
    PolymarketCache(RedisJsonCacheError),
    #[error("could not construct token-signal transport: {0}")]
    TokenSignalTransport(String),
    #[error("could not construct token-signal Redis cache: {0}")]
    TokenSignalCache(RedisJsonCacheError),
    #[error("could not construct Redis poll store: {0}")]
    PollStore(bot_adapters::redis_poll_store::RedisPollStoreError),
    #[error("could not construct Redis command state: {0}")]
    RedisState(#[from] RedisMessageStateError),
    #[error("could not construct Redis scheduled-task state: {0}")]
    RedisTasks(#[from] RedisTaskStoreError),
    #[error("could not construct OpenRouter chat transport: {0}")]
    OpenRouterChatTransport(OpenRouterChatError),
    #[error("could not construct media provider transport: {0}")]
    MediaProviderTransport(String),
    #[error("could not construct Redis AI conversation state: {0}")]
    ConversationState(String),
    #[error("could not construct Redis AI credit policy: {0}")]
    ConversationBillingPolicy(String),
    #[error("could not construct Lightning provider: {0}")]
    LightningProvider(String),
    #[error("could not start parallel update workers: {0}")]
    UpdateWorkers(String),
}

#[derive(Clone)]
pub struct NativeRuntimeOptions<'a> {
    pub token: &'a str,
    pub database_url: &'a str,
    pub bot_name: &'a str,
    pub instance_name: Option<String>,
    pub redis_endpoint: &'a RedisEndpoint,
    pub long_poll_timeout: Duration,
    pub admin_user_id: Option<i64>,
    pub coinmarketcap_key: Option<String>,
    pub giphy_api_key: Option<String>,
    pub openrouter_api_key: Option<String>,
    pub openrouter_base_url: Option<String>,
    pub openrouter_pricing: Option<Arc<OpenRouterPricingCache>>,
    pub venice: Option<VeniceOptions>,
    pub firecrawl_api_key: Option<String>,
    pub supadata_api_key: Option<String>,
    pub apify_api_key: Option<String>,
    pub opennode: Option<OpenNodeOptions>,
    pub system_prompt: Option<String>,
    pub trigger_words: Option<Vec<String>>,
    pub active_operations: ActiveOperationRegistry,
    pub telegram_delivery: TelegramDeliveryCoordinator,
    pub ai_ledger_retention_days: i64,
    /// Where each update's diagnostics are written, with secrets removed.
    pub diagnostic_log: Option<DiagnosticLog>,
}

#[derive(Clone)]
struct OwnedNativeRuntimeOptions {
    token: String,
    database_url: String,
    bot_name: String,
    instance_name: Option<String>,
    redis_endpoint: RedisEndpoint,
    long_poll_timeout: Duration,
    admin_user_id: Option<i64>,
    coinmarketcap_key: Option<String>,
    giphy_api_key: Option<String>,
    openrouter_api_key: Option<String>,
    openrouter_base_url: Option<String>,
    openrouter_pricing: Option<Arc<OpenRouterPricingCache>>,
    venice: Option<VeniceOptions>,
    firecrawl_api_key: Option<String>,
    supadata_api_key: Option<String>,
    apify_api_key: Option<String>,
    opennode: Option<OpenNodeOptions>,
    system_prompt: Option<String>,
    trigger_words: Option<Vec<String>>,
    active_operations: ActiveOperationRegistry,
    telegram_delivery: TelegramDeliveryCoordinator,
    ai_ledger_retention_days: i64,
    diagnostic_log: Option<DiagnosticLog>,
}

impl OwnedNativeRuntimeOptions {
    fn new(options: NativeRuntimeOptions<'_>) -> Self {
        Self {
            token: options.token.to_owned(),
            database_url: options.database_url.to_owned(),
            bot_name: options.bot_name.to_owned(),
            instance_name: options.instance_name,
            redis_endpoint: options.redis_endpoint.clone(),
            long_poll_timeout: options.long_poll_timeout,
            admin_user_id: options.admin_user_id,
            coinmarketcap_key: options.coinmarketcap_key,
            giphy_api_key: options.giphy_api_key,
            openrouter_api_key: options.openrouter_api_key,
            openrouter_base_url: options.openrouter_base_url,
            openrouter_pricing: options.openrouter_pricing,
            venice: options.venice,
            firecrawl_api_key: options.firecrawl_api_key,
            supadata_api_key: options.supadata_api_key,
            apify_api_key: options.apify_api_key,
            opennode: options.opennode,
            system_prompt: options.system_prompt,
            trigger_words: options.trigger_words,
            active_operations: options.active_operations,
            telegram_delivery: options.telegram_delivery,
            ai_ledger_retention_days: options.ai_ledger_retention_days,
            diagnostic_log: options.diagnostic_log,
        }
    }

    fn borrowed(&self) -> NativeRuntimeOptions<'_> {
        NativeRuntimeOptions {
            token: &self.token,
            database_url: &self.database_url,
            bot_name: &self.bot_name,
            instance_name: self.instance_name.clone(),
            redis_endpoint: &self.redis_endpoint,
            long_poll_timeout: self.long_poll_timeout,
            admin_user_id: self.admin_user_id,
            coinmarketcap_key: self.coinmarketcap_key.clone(),
            giphy_api_key: self.giphy_api_key.clone(),
            openrouter_api_key: self.openrouter_api_key.clone(),
            openrouter_base_url: self.openrouter_base_url.clone(),
            openrouter_pricing: self.openrouter_pricing.clone(),
            venice: self.venice.clone(),
            firecrawl_api_key: self.firecrawl_api_key.clone(),
            supadata_api_key: self.supadata_api_key.clone(),
            apify_api_key: self.apify_api_key.clone(),
            opennode: self.opennode.clone(),
            system_prompt: self.system_prompt.clone(),
            trigger_words: self.trigger_words.clone(),
            active_operations: self.active_operations.clone(),
            telegram_delivery: self.telegram_delivery.clone(),
            ai_ledger_retention_days: self.ai_ledger_retention_days,
            diagnostic_log: self.diagnostic_log.clone(),
        }
    }
}

pub type ProductionConversationTools =
    NativeToolRegistry<StandardNativeToolBackend<ValidatedNativeToolPorts<ExternalToolbox>>>;

pub struct ProductionToolFactory {
    redis_endpoint: RedisEndpoint,
    database_url: String,
    coinmarketcap_key: Option<String>,
    firecrawl_key: Option<String>,
    openrouter_pricing: Option<Arc<OpenRouterPricingCache>>,
    telegram_token: Option<String>,
    images: Option<ImageGeneration>,
    task_images: Option<ImageGeneration<ProductionTaskBilling>>,
}

/// The billing a reply and its tools share, so a tool's credit hold joins
/// the reply's operation and payer.
pub type SharedBilling = Arc<std::sync::Mutex<PostgresConversationBilling>>;

/// The billing scheduled-task runs and their tools share.
pub type ProductionTaskBilling = crate::native_ai::SharedTaskBilling<PostgresConversationBilling>;

/// What `generate_image` needs besides the Telegram token. `Billing` holds
/// the picture's credits: a reply's or a task run's.
pub struct ImageGeneration<Billing = SharedBilling> {
    pub api_key: String,
    pub base_url: String,
    /// Where the chats that pick the uncensored model get their pictures.
    pub venice: Option<VeniceOptions>,
    pub billing: Billing,
}

/// Who a reply's or task run's tools work for.
struct ToolCaller {
    chat_id: String,
    /// The Telegram chat that the tools post to. Without one, no tool posts.
    telegram_chat: Option<i64>,
    reply_to_message_id: Option<i64>,
    user_name: String,
    user_id: Option<i64>,
    timezone_offset: i32,
    locale: bot_core::locale::Locale,
    photo_file_id: Option<String>,
    chat_model: ChatModel,
    image_models: SelectedImageModels,
}

/// Where a run records that it used a tool that acts.
fn task_acted_key(execution_id: &str) -> String {
    format!(
        "{}:acted",
        bot_adapters::redis_task_store::task_execution_key(execution_id)
    )
}

impl ProductionToolFactory {
    #[must_use]
    pub fn new(
        redis_endpoint: &RedisEndpoint,
        database_url: &str,
        coinmarketcap_key: Option<String>,
        firecrawl_key: Option<String>,
    ) -> Self {
        Self {
            redis_endpoint: redis_endpoint.clone(),
            database_url: database_url.to_owned(),
            coinmarketcap_key,
            firecrawl_key,
            openrouter_pricing: None,
            telegram_token: None,
            images: None,
            task_images: None,
        }
    }

    /// Enables `generate_image`. It also needs the Telegram token, to send
    /// the picture and to download a photo to edit.
    #[must_use]
    pub fn with_image_generation(mut self, images: ImageGeneration) -> Self {
        self.images = Some(images);
        self
    }

    /// Enables `generate_image` in scheduled tasks, billed to the run.
    #[must_use]
    pub fn with_task_image_generation(
        mut self,
        images: ImageGeneration<ProductionTaskBilling>,
    ) -> Self {
        self.task_images = Some(images);
        self
    }

    /// Enables `create_poll`, which posts through the Bot API directly.
    #[must_use]
    pub fn with_telegram_token(mut self, token: &str) -> Self {
        self.telegram_token = Some(token.to_owned()).filter(|token| !token.is_empty());
        self
    }

    #[must_use]
    pub fn with_openrouter_pricing(mut self, pricing: Arc<OpenRouterPricingCache>) -> Self {
        self.openrouter_pricing = Some(pricing);
        self
    }
}

impl ProductionToolFactory {
    /// The tools that only read data, shared by chat replies and scheduled
    /// tasks. Anything that writes (tasks, polls) or bills (web search) is
    /// added per caller.
    fn read_toolbox(
        &self,
        locale: bot_core::locale::Locale,
        chat_id: &str,
    ) -> Result<ExternalToolbox, String> {
        let mut toolbox = ExternalToolbox::new(locale);

        if let Some(api_key) = self.coinmarketcap_key.clone().filter(|key| !key.is_empty()) {
            let endpoint = self.redis_endpoint.clone();
            toolbox = toolbox.with_executor(
                NativeTool::CryptoPrices,
                read_only_tool(NativeTool::CryptoPrices, locale, move || {
                    let transport = ReqwestCoinMarketCapTransport::new();
                    let market = NativeMarketPriceSource {
                        transport: tool_transport("CoinMarketCap", transport)?,
                        cache: RedisJsonCache::new(&endpoint).map_err(error_text)?,
                        api_key: api_key.clone(),
                        stocks: yahoo_stock_source(&endpoint)?,
                    };
                    Ok(CryptoPricesTool::new(
                        market,
                        current_unix_timestamp,
                        locale,
                    ))
                })?,
            );
        }

        let endpoint = self.redis_endpoint.clone();
        let stocks = read_only_tool(NativeTool::StockPrices, locale, move || {
            Ok(StockPricesTool::new(
                yahoo_stock_source(&endpoint)?,
                current_unix_timestamp,
                locale,
            ))
        })?;
        let endpoint = self.redis_endpoint.clone();
        let dollar = read_only_tool(NativeTool::DollarRates, locale, move || {
            Ok(DollarRatesTool::new(
                CriptoYaDollarMarketSource {
                    transport: tool_transport("dollar", ReqwestDollarTransport::new())?,
                    bcra_transport: tool_transport("BCRA", ReqwestBcraTransport::new())?,
                    cache: RedisJsonCache::new(&endpoint).map_err(error_text)?,
                },
                current_unix_timestamp,
                locale,
            ))
        })?;
        let endpoint = self.redis_endpoint.clone();
        let weather = read_only_tool(NativeTool::Weather, locale, move || {
            Ok(WeatherTool::new(
                OpenMeteoWeatherSource {
                    transport: tool_transport("weather", ReqwestWeatherTransport::new())?,
                    cache: RedisJsonCache::new(&endpoint).map_err(error_text)?,
                },
                current_unix_timestamp,
                locale,
            ))
        })?;
        let endpoint = self.redis_endpoint.clone();
        let hacker_news = read_only_tool(NativeTool::HackerNews, locale, move || {
            Ok(HackerNewsTool::new(
                ReqwestHackerNewsTransport::new().map_err(error_text)?,
                RedisJsonCache::new(&endpoint).map_err(error_text)?,
                locale,
            ))
        })?;
        let endpoint = self.redis_endpoint.clone();
        let polymarket = read_only_tool(NativeTool::Polymarket, locale, move || {
            Ok(PolymarketTool::new(
                tool_transport("Polymarket", ReqwestPolymarketTransport::new())?,
                RedisJsonCache::new(&endpoint).map_err(error_text)?,
                current_unix_timestamp,
                locale,
            ))
        })?;
        toolbox = toolbox
            .with_executor(NativeTool::StockPrices, stocks)
            .with_executor(NativeTool::DollarRates, dollar)
            .with_executor(NativeTool::Weather, weather)
            .with_executor(NativeTool::HackerNews, hacker_news)
            .with_executor(NativeTool::Polymarket, polymarket)
            .with_executor(
                NativeTool::WebFetch,
                Box::new(WebFetchTool::new(
                    ReqwestWebFetchTransport::new().map_err(error_text)?,
                    SystemHostResolver,
                    bot_adapters::browser::shared_renderer()
                        .map(|renderer| renderer as SharedRenderer),
                    locale,
                )),
            )
            .with_executor(
                NativeTool::RandomChoice,
                Box::new(RandomChoiceTool::new(SystemRandomSource, locale)),
            )
            .with_executor(
                NativeTool::TaskList,
                Box::new(TaskListTool::new(
                    RedisTaskStore::new(&self.redis_endpoint).map_err(error_text)?,
                    chat_id,
                    locale,
                )),
            )
            .with_executor(
                NativeTool::GetChatMembers,
                Box::new(ChatMembersTool::new(
                    RedisMessageState::new(&self.redis_endpoint).map_err(error_text)?,
                    current_unix_timestamp,
                    chat_id,
                    locale,
                )),
            );
        Ok(toolbox)
    }
}

impl ProductionToolFactory {
    /// The tools a reply and a task run share: the read tools, the task
    /// tools, `polls`, and the tools that post files and pictures.
    fn acting_toolbox<Billing, Credits: CreditHold + Send + 'static>(
        &self,
        caller: &ToolCaller,
        images: Option<(&ImageGeneration<Billing>, Credits)>,
        polls: &[NativeTool],
    ) -> Result<(ExternalToolbox, Option<ResolvedImageModel>), String> {
        let locale = caller.locale;
        let chat_id = caller.chat_id.as_str();
        let mut toolbox = self
            .read_toolbox(locale, chat_id)?
            .with_executor(
                NativeTool::TaskSet,
                Box::new({
                    let tool = TaskSetTool::new(
                        RedisTaskStore::new(&self.redis_endpoint).map_err(error_text)?,
                        {
                            let funds = BillingTaskFunds::new(
                                &self.database_url,
                                RedisCreditlessCap::new(&self.redis_endpoint)
                                    .map_err(error_text)?,
                            );
                            match &self.telegram_token {
                                Some(token) => {
                                    funds.with_admin_check(Box::new(TelegramGroupAuthorizer::new(
                                        task_admin_transport(ReqwestTelegramTransport::new())?,
                                        token,
                                        &self.redis_endpoint,
                                    )))
                                }
                                None => funds,
                            }
                        },
                        RandomTaskIdSource,
                        current_unix_timestamp,
                        TaskToolContext {
                            chat_id: chat_id.to_owned(),
                            user_name: caller.user_name.clone(),
                            user_id: caller.user_id,
                            timezone_offset: caller.timezone_offset,
                            locale,
                            chat_model: caller.chat_model,
                        },
                    );
                    if let Some(pricing) = self.openrouter_pricing.clone() {
                        tool.with_openrouter_pricing(pricing)
                    } else {
                        tool
                    }
                }),
            )
            .with_executor(
                NativeTool::TaskCancel,
                Box::new(TaskCancelTool::new(
                    RedisTaskStore::new(&self.redis_endpoint).map_err(error_text)?,
                    chat_id,
                    locale,
                )),
            );

        let (Some(token), Some(telegram_chat)) =
            (self.telegram_token.as_deref(), caller.telegram_chat)
        else {
            return Ok((toolbox, None));
        };
        let context = PollToolContext {
            chat_id: telegram_chat,
            reply_to_message_id: caller.reply_to_message_id,
            locale,
        };
        for tool in polls {
            toolbox = toolbox.with_executor(
                *tool,
                Box::new(PollTool::new(
                    tool_transport("Telegram poll", TelegramPollSender::new(token))?,
                    RedisPollStore::new(&self.redis_endpoint).map_err(error_text)?,
                    current_unix_timestamp,
                    context,
                )),
            );
        }
        let context = MediaToolContext {
            chat_id: telegram_chat,
            reply_to_message_id: caller.reply_to_message_id,
            locale,
        };
        let budget = MediaBudget::default();
        toolbox = media_executors(
            toolbox,
            token,
            (context, &budget),
            bot_adapters::browser::shared_renderer(),
        )?;
        let mut image_model = None;
        if let Some((images, credits)) = images {
            // Without a Venice key, these chats use the standard models.
            let venice = images
                .venice
                .as_ref()
                .filter(|_| caller.chat_model == ChatModel::Uncensored);
            let effective_chat = if venice.is_some() {
                ChatModel::Uncensored
            } else {
                ChatModel::Standard
            };
            let image_selection = caller.image_models.resolve(effective_chat);
            image_model = Some(image_selection);
            toolbox = toolbox.with_executor(
                NativeTool::GenerateImage,
                Box::new(
                    ImageTool::new(
                        ProviderImageGenerator::new(
                            tool_transport("image", ReqwestOpenRouterTransport::for_images())?,
                            &images.api_key,
                            &images.base_url,
                            venice,
                        ),
                        (
                            TelegramMediaFiles::new(
                                tool_transport("Telegram file", ReqwestTelegramTransport::new())?,
                                token,
                            ),
                            caller.photo_file_id.clone(),
                        ),
                        credits,
                        tool_transport("Telegram media", TelegramMediaSender::new(token))?,
                        context,
                        budget,
                    )
                    .with_selection(image_selection),
                ),
            );
        }
        Ok((toolbox, image_model))
    }
}

fn tool_registry(
    toolbox: ExternalToolbox,
    locale: bot_core::locale::Locale,
    image_model: Option<ResolvedImageModel>,
) -> ProductionConversationTools {
    NativeToolRegistry::new(
        StandardNativeToolBackend::new(ValidatedNativeToolPorts::new(toolbox, locale), locale),
        locale,
    )
    .with_image_model(image_model)
}

impl ConversationToolFactory for ProductionToolFactory {
    type Tools = ProductionConversationTools;

    fn create(
        &mut self,
        input: &crate::ai_dispatch::AiConversationInput,
    ) -> Result<Self::Tools, String> {
        let locale = input.locale;
        let caller = ToolCaller {
            chat_id: input.chat_id.0.to_string(),
            telegram_chat: Some(input.chat_id.0),
            reply_to_message_id: Some(input.message_id.0),
            user_name: if input.sender_username.is_empty() {
                input.sender_first_name.clone()
            } else {
                input.sender_username.clone()
            },
            user_id: Some(input.sender_id.0),
            timezone_offset: i32::try_from(input.timezone_offset_hours).unwrap_or_default(),
            locale,
            photo_file_id: input.photo_file_id.clone(),
            chat_model: input.chat_model,
            image_models: input.image_models,
        };
        let images = self.images.as_ref().map(|images| {
            (
                images,
                ReplyCredits::new(Arc::clone(&images.billing), input),
            )
        });
        let (mut toolbox, image_model) = self.acting_toolbox(
            &caller,
            images,
            &[NativeTool::CreatePoll, NativeTool::GetPolls],
        )?;

        if let Some(api_key) = self.firecrawl_key.clone().filter(|key| !key.is_empty()) {
            toolbox = toolbox.with_executor(
                NativeTool::WebSearch,
                read_only_tool(NativeTool::WebSearch, locale, move || {
                    Ok(FirecrawlTool::new(
                        ReqwestFirecrawlTransport::new().map_err(error_text)?,
                        std::thread::sleep,
                        &api_key,
                        locale,
                    ))
                })?,
            );
        }

        Ok(tool_registry(toolbox, locale, image_model))
    }
}

impl crate::native_ai::TaskToolFactory for ProductionToolFactory {
    fn create(
        &mut self,
        task: &bot_core::scheduled_tasks::ScheduledTask,
        models: ChatModels,
        execution_id: &str,
    ) -> Result<Box<dyn crate::chat_tool_loop::NativeToolRuntime>, String> {
        let locale = if task.locale == "en" {
            bot_core::locale::Locale::En
        } else {
            bot_core::locale::Locale::Es
        };
        let caller = ToolCaller {
            chat_id: task.chat_id.clone(),
            telegram_chat: task.chat_id.parse().ok(),
            reply_to_message_id: None,
            user_name: task.user_name.clone(),
            user_id: task.user_id,
            timezone_offset: task.timezone_offset,
            locale,
            photo_file_id: None,
            chat_model: models.chat,
            image_models: models.images,
        };
        let images = self.task_images.as_ref().map(|images| {
            (
                images,
                crate::native_ai::TaskCredits::new(Arc::clone(&images.billing), task, execution_id),
            )
        });
        // The run creates its own poll, so it is delivered after billing.
        self.acting_toolbox(&caller, images, &[NativeTool::GetPolls])
            .map(|(toolbox, image_model)| {
                Box::new(tool_registry(toolbox, locale, image_model))
                    as Box<dyn crate::chat_tool_loop::NativeToolRuntime>
            })
    }

    fn acted(&mut self, execution_id: &str) -> Result<bool, String> {
        RedisTaskStore::new(&self.redis_endpoint)
            .map_err(error_text)?
            .get(&task_acted_key(execution_id))
            .map(|marker| marker.is_some())
            .map_err(error_text)
    }

    fn mark_acted(&mut self, execution_id: &str) -> Result<(), String> {
        RedisTaskStore::new(&self.redis_endpoint)
            .map_err(error_text)?
            .setex(
                &task_acted_key(execution_id),
                crate::task_service::TASK_EXECUTION_TTL_SECONDS,
                "1",
            )
            .map(|_saved| ())
            .map_err(error_text)
    }
}

/// Registers `send_media`, and `page_screenshot` when a browser is
/// available. Both send to the chat in `context` and count against the
/// reply's `budget`.
fn media_executors(
    toolbox: ExternalToolbox,
    token: &str,
    (context, budget): (MediaToolContext, &MediaBudget),
    capturer: Option<Arc<bot_adapters::browser::ChromiumRenderer>>,
) -> Result<ExternalToolbox, String> {
    let tool = |capturer: Option<SharedCapturer>| -> Result<Box<dyn ExternalToolExecutor>, String> {
        Ok(Box::new(MediaTool::new(
            PublicMediaFetcher::new(
                ReqwestWebFetchTransport::for_media().map_err(error_text)?,
                SystemHostResolver,
            ),
            capturer,
            tool_transport("Telegram media", TelegramMediaSender::new(token))?,
            context,
            budget.clone(),
        )))
    };
    let toolbox = toolbox.with_executor(NativeTool::SendMedia, tool(None)?);
    match capturer {
        Some(capturer) => Ok(toolbox.with_executor(
            NativeTool::PageScreenshot,
            tool(Some(capturer as SharedCapturer))?,
        )),
        None => Ok(toolbox),
    }
}

fn yahoo_stock_source(
    endpoint: &RedisEndpoint,
) -> Result<
    YahooStockPriceSource<ReqwestYahooFinanceTransport, ReqwestFinvizTransport, RedisJsonCache>,
    String,
> {
    Ok(YahooStockPriceSource {
        yahoo_transport: tool_transport("Yahoo", ReqwestYahooFinanceTransport::new())?,
        finviz_transport: tool_transport("Finviz", ReqwestFinvizTransport::new())?,
        cache: RedisJsonCache::new(endpoint).map_err(error_text)?,
    })
}

fn labeled_error(label: &str, error: Option<impl std::fmt::Display>) -> Option<String> {
    error.map(|error| format!("{label}: {error}"))
}

fn tool_transport<T, E: std::fmt::Debug>(
    label: &str,
    transport: Result<T, E>,
) -> Result<T, String> {
    transport.map_err(|error| format!("{label} tool transport: {error:?}"))
}

fn current_unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs().min(i64::MAX as u64) as i64)
}

#[cfg(test)]
fn build_native_dispatcher(
    options: NativeRuntimeOptions<'_>,
) -> Result<ConcreteNativeDispatcher, CompositionError> {
    build_native_dispatcher_with_stream_delivery(options, None)
}

fn build_native_dispatcher_with_stream_delivery(
    options: NativeRuntimeOptions<'_>,
    stream_delivery: Option<TelegramStreamDelivery>,
) -> Result<ConcreteNativeDispatcher, CompositionError> {
    let conversation_coinmarketcap_key = options.coinmarketcap_key.clone();
    let conversation_firecrawl_key = options.firecrawl_api_key.clone();
    let action_transport =
        ReqwestTelegramTransport::new().map_err(CompositionError::ActionTransport)?;
    let admin_transport =
        ReqwestTelegramTransport::new().map_err(CompositionError::AdminTransport)?;
    let criptoya_transport =
        ReqwestCriptoYaTransport::new().map_err(CompositionError::CriptoYaTransport)?;
    let criptoya_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::DollarCache)?;
    let dollar_transport =
        ReqwestDollarTransport::new().map_err(CompositionError::DollarTransport)?;
    let dollar_bcra_transport =
        ReqwestBcraTransport::new().map_err(CompositionError::BcraTransport)?;
    let dollar_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::DollarCache)?;
    let bcra_transport = ReqwestBcraTransport::new().map_err(CompositionError::BcraTransport)?;
    let bcra_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::BcraCache)?;
    let rulo_transport =
        ReqwestCriptoYaTransport::new().map_err(CompositionError::CriptoYaTransport)?;
    let rulo_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::DollarCache)?;
    let giphy_transport = ReqwestGiphyTransport::new().map_err(CompositionError::GiphyTransport)?;
    let giphy_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::GiphyCache)?;
    let link_preview_transport =
        ReqwestLinkPreviewTransport::new().map_err(CompositionError::LinkPreviewTransport)?;
    let link_context_transport =
        ReqwestLinkPreviewTransport::with_timeout(AI_LINK_CONTEXT_REQUEST_TIMEOUT)
            .map_err(CompositionError::LinkPreviewTransport)?;
    let link_context_fetch =
        ReqwestWebFetchTransport::with_timeout(AI_LINK_CONTEXT_REQUEST_TIMEOUT)
            .map_err(CompositionError::LinkContextFetch)?;
    let weather_transport =
        ReqwestWeatherTransport::new().map_err(CompositionError::WeatherTransport)?;
    let weather_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::WeatherCache)?;
    let yahoo_transport =
        ReqwestYahooFinanceTransport::new().map_err(CompositionError::YahooTransport)?;
    let yahoo_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::YahooCache)?;
    let stock_yahoo_transport =
        ReqwestYahooFinanceTransport::new().map_err(CompositionError::StockYahooTransport)?;
    let finviz_transport =
        ReqwestFinvizTransport::new().map_err(CompositionError::FinvizTransport)?;
    let stock_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::StockCache)?;
    let polymarket_transport =
        ReqwestPolymarketTransport::new().map_err(CompositionError::PolymarketTransport)?;
    let polymarket_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::PolymarketCache)?;
    let token_signal_transport =
        ReqwestTokenSignalTransport::new().map_err(CompositionError::TokenSignalTransport)?;
    let token_signal_cache =
        RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::TokenSignalCache)?;
    let config = ChatConfigRepository::new(options.database_url);
    let actions = TelegramActionSink::new(action_transport, options.token)
        .with_delivery_coordinator(options.telegram_delivery);
    let actions = if let Some(delivery) = stream_delivery {
        actions.with_stream_delivery(delivery)
    } else {
        actions
    };
    let state = RedisCommandState::new(options.redis_endpoint)?;
    let task_source = RedisScheduledTaskSource {
        store: RedisTaskStore::new(options.redis_endpoint)?,
    };
    let authorization =
        TelegramGroupAuthorizer::new(admin_transport, options.token, options.redis_endpoint);
    let dispatcher = NativeDispatcher::new(
        config,
        actions,
        state,
        SystemRuntimeValues::new(options.instance_name),
        SystemRandomSource,
        authorization,
        options.bot_name,
    )
    .with_payment_sink(Box::new(BillingRepository::new(options.database_url)))
    .with_balance_source(Box::new(BillingRepository::new(options.database_url)))
    .with_transfer_sink(Box::new(BillingRepository::new(options.database_url)))
    .with_charge_history_source(Box::new(BillingRepository::new(options.database_url)))
    .with_admin_user_id(options.admin_user_id)
    .with_diagnostic_log(options.diagnostic_log.clone())
    .with_admin_credit_sink(Box::new(BillingRepository::new(options.database_url)))
    .with_admin_creditlog_source(Box::new(BillingRepository::new(options.database_url)))
    .with_ban_store(Box::new(ChatBanRepository::new(options.database_url)))
    .with_member_source(Box::new(KnownMembers {
        redis_endpoint: options.redis_endpoint.clone(),
    }))
    .with_limit_store(Box::new(ChatLimitRepository::new(options.database_url)))
    .with_group_spending_source(Box::new(GroupSpending {
        billing: BillingRepository::new(options.database_url),
        redis_endpoint: options.redis_endpoint.clone(),
        ledger_retention_days: options.ai_ledger_retention_days,
    }))
    .with_dollar_quotes_source(Box::new(CriptoYaDollarQuotesSource {
        transport: criptoya_transport,
        cache: criptoya_cache,
    }))
    .with_dollar_market_source(Box::new(CriptoYaDollarMarketSource {
        transport: dollar_transport,
        bcra_transport: dollar_bcra_transport,
        cache: dollar_cache,
    }))
    .with_bcra_source(Box::new(NativeBcraSource {
        transport: bcra_transport,
        cache: bcra_cache,
    }))
    .with_rulo_source(Box::new(CriptoYaRuloSource {
        transport: rulo_transport,
        cache: rulo_cache,
    }))
    .with_greeting_pool_source(Box::new(GiphyGreetingPoolSource {
        transport: giphy_transport,
        cache: giphy_cache,
        api_key: options.giphy_api_key,
    }))
    .with_weather_source(Box::new(OpenMeteoWeatherSource {
        transport: weather_transport,
        cache: weather_cache,
    }))
    .with_oil_price_source(Box::new(YahooOilPriceSource {
        transport: yahoo_transport,
        cache: yahoo_cache,
    }))
    .with_stock_price_source(Box::new(YahooStockPriceSource {
        yahoo_transport: stock_yahoo_transport,
        finviz_transport,
        cache: stock_cache,
    }))
    .with_election_source(Box::new(PolymarketElectionSource {
        transport: polymarket_transport,
        cache: polymarket_cache,
    }))
    .with_link_replacement_source(Box::new(NativeLinkReplacementSource {
        transport: link_preview_transport,
        context_transport: link_context_transport,
        context_resolver: SystemHostResolver,
        context_fetch: link_context_fetch,
    }))
    .with_scheduled_task_source(Box::new(task_source))
    .with_token_signal_source(Box::new(TokenSignalAdapter::new(
        token_signal_transport,
        token_signal_cache,
    )))
    .with_poll_update_sink(Box::new(
        RedisPollStore::new(options.redis_endpoint).map_err(CompositionError::PollStore)?,
    ));
    let dispatcher = match &options.opennode {
        Some(opennode) => dispatcher.with_lightning_checkout(Box::new(ProviderCheckout::new(
            opennode_provider(&opennode.api_url, &opennode.api_key)
                .map_err(CompositionError::LightningProvider)?,
            BillingRepository::new(options.database_url),
        ))),
        None => dispatcher,
    };
    let dispatcher = if let Some(words) = options.trigger_words.filter(|words| !words.is_empty()) {
        dispatcher.with_trigger_words(words)
    } else {
        dispatcher
    };
    let dispatcher = match (
        options.openrouter_api_key.filter(|key| !key.is_empty()),
        options.system_prompt.filter(|prompt| !prompt.is_empty()),
    ) {
        (Some(api_key), Some(system_prompt)) => {
            let openrouter_base_url = options
                .openrouter_base_url
                .as_deref()
                .filter(|url| !url.is_empty())
                .unwrap_or(DEFAULT_OPENROUTER_BASE_URL)
                .to_owned();
            let openrouter_pricing = match options.openrouter_pricing {
                Some(pricing) => pricing,
                None => Arc::new(
                    OpenRouterPricingCache::new(&api_key, &openrouter_base_url)
                        .map_err(CompositionError::OpenRouterChatTransport)?,
                ),
            };
            let provider = OpenRouterChatStreamer::new(
                ReqwestOpenRouterTransport::new()
                    .map_err(CompositionError::OpenRouterChatTransport)?,
                &api_key,
                &openrouter_base_url,
                crate::native_ai::PRIMARY_CHAT_MODEL,
            )
            .with_openrouter_pricing(Arc::clone(&openrouter_pricing));
            let media = |telegram, transcription_transport, vision, vision_model| {
                NativeMedia::new(
                    TelegramMediaFiles::new(telegram, options.token),
                    RedisMediaCache::new(options.redis_endpoint.clone()),
                    FfmpegMediaProcessor::default(),
                    vision,
                    OpenRouterTranscriptionProvider::new(
                        transcription_transport,
                        &api_key,
                        &openrouter_base_url,
                        crate::native_ai::OPENROUTER_TRANSCRIPTION_MODEL,
                    ),
                    vision_model,
                )
                .with_openrouter_pricing(Arc::clone(&openrouter_pricing))
            };
            let vision_max_tokens = u64::try_from(VISION_OUTPUT_TOKEN_LIMIT).unwrap_or(512);
            let standard_media = media(
                ReqwestTelegramTransport::new().map_err(CompositionError::MediaTransport)?,
                ReqwestOpenRouterTransport::new()
                    .map_err(CompositionError::OpenRouterChatTransport)?,
                OpenRouterVisionProvider::new(
                    ReqwestOpenRouterTransport::new()
                        .map_err(CompositionError::OpenRouterChatTransport)?,
                    &api_key,
                    &openrouter_base_url,
                    crate::native_ai::VISION_MODEL,
                    vision_max_tokens,
                )
                .with_openrouter_pricing(Arc::clone(&openrouter_pricing)),
                crate::native_ai::VISION_MODEL,
            );
            let youtube: Box<dyn YoutubeContextRuntime> = Box::new(NativeYoutubeContext::new(
                ReqwestYoutubeTranscriptTransport::new()
                    .map_err(error_text)
                    .map_err(CompositionError::MediaProviderTransport)?,
                RedisMediaCache::new(options.redis_endpoint.clone()),
                options.supadata_api_key.clone(),
                options.apify_api_key.clone(),
            ));
            let compaction_scheduler = production_compaction_scheduler(
                RedisCompactionQueue::new(options.redis_endpoint)
                    .map_err(error_text)
                    .map_err(CompositionError::ConversationState)?,
                options.database_url,
                &system_prompt,
                Some(Arc::clone(&openrouter_pricing)),
            );
            let conversation_state = RedisConversationState::new(options.redis_endpoint)
                .map_err(CompositionError::ConversationState)?;
            let creditless_cap = RedisCreditlessCap::new(options.redis_endpoint)
                .map_err(error_text)
                .map_err(CompositionError::ConversationBillingPolicy)?;
            let billing: SharedBilling = Arc::new(std::sync::Mutex::new(
                PostgresConversationBilling::new(options.database_url)
                    .with_creditless_cap(creditless_cap)
                    .with_active_operations(options.active_operations.clone()),
            ));
            let mut conversation = NativeConversation::new(
                provider,
                ProductionToolFactory::new(
                    options.redis_endpoint,
                    options.database_url,
                    conversation_coinmarketcap_key,
                    conversation_firecrawl_key,
                )
                .with_openrouter_pricing(Arc::clone(&openrouter_pricing))
                .with_telegram_token(options.token)
                .with_image_generation(ImageGeneration {
                    api_key: api_key.clone(),
                    base_url: openrouter_base_url.clone(),
                    venice: options.venice.clone(),
                    billing: Arc::clone(&billing),
                }),
                conversation_state,
                billing,
                &system_prompt,
                crate::native_ai::PRIMARY_CHAT_MODEL,
                DEFAULT_MAX_TOOL_ROUNDS,
            )
            .with_openrouter_pricing(Arc::clone(&openrouter_pricing))
            .with_media(Box::new(standard_media))
            .with_compaction_scheduler(Box::new(compaction_scheduler));
            conversation = conversation.with_youtube(youtube);
            if let Some(venice) = &options.venice {
                let transport = || {
                    ReqwestOpenRouterTransport::new()
                        .map_err(CompositionError::OpenRouterChatTransport)
                };
                conversation = conversation
                    .with_uncensored_model(OpenRouterChatStreamer::venice(transport()?, venice))
                    .with_uncensored_media(Box::new(media(
                        ReqwestTelegramTransport::new()
                            .map_err(CompositionError::MediaTransport)?,
                        transport()?,
                        OpenRouterVisionProvider::venice(transport()?, venice, vision_max_tokens),
                        ChatModel::Uncensored.id(),
                    )));
            }
            dispatcher
                .with_uncensored_model(options.venice.is_some())
                .with_ai_conversation_source(Box::new(conversation))
        }
        _ => dispatcher,
    };
    let dispatcher = if let Some(api_key) = options.coinmarketcap_key.filter(|key| !key.is_empty())
    {
        let transport = ReqwestCoinMarketCapTransport::new()
            .map_err(CompositionError::CoinMarketCapTransport)?;
        let market_transport = ReqwestCoinMarketCapTransport::new()
            .map_err(CompositionError::CoinMarketCapTransport)?;
        let market_cache = RedisJsonCache::new(options.redis_endpoint)
            .map_err(CompositionError::CoinMarketCapCache)?;
        let market_yahoo_transport =
            ReqwestYahooFinanceTransport::new().map_err(CompositionError::StockYahooTransport)?;
        let market_finviz_transport =
            ReqwestFinvizTransport::new().map_err(CompositionError::FinvizTransport)?;
        let market_stock_cache =
            RedisJsonCache::new(options.redis_endpoint).map_err(CompositionError::StockCache)?;
        dispatcher
            .with_bitcoin_price_source(Box::new(CoinMarketCapBitcoinPriceSource {
                transport,
                api_key: api_key.clone(),
            }))
            .with_market_price_source(Box::new(NativeMarketPriceSource {
                transport: market_transport,
                cache: market_cache,
                api_key,
                stocks: YahooStockPriceSource {
                    yahoo_transport: market_yahoo_transport,
                    finviz_transport: market_finviz_transport,
                    cache: market_stock_cache,
                },
            }))
    } else {
        dispatcher
    };
    Ok(dispatcher)
}

pub fn build_native_runtime(
    options: NativeRuntimeOptions<'_>,
) -> Result<ConcreteNativeRuntime, CompositionError> {
    let options = OwnedNativeRuntimeOptions::new(options);
    let stream_delivery = if options
        .openrouter_api_key
        .as_deref()
        .is_some_and(|key| !key.is_empty())
        && options
            .system_prompt
            .as_deref()
            .is_some_and(|prompt| !prompt.is_empty())
    {
        let transports = (0..TELEGRAM_STREAM_DELIVERY_SHARDS)
            .map(|_| ReqwestTelegramTransport::new())
            .collect::<Result<Vec<_>, _>>()
            .map_err(CompositionError::ActionTransport)?;
        Some(TelegramStreamDelivery::new(
            transports,
            &options.token,
            &options.telegram_delivery,
        ))
    } else {
        None
    };
    let polling_transport =
        ReqwestTelegramTransport::new().map_err(CompositionError::PollingTransport)?;
    let source =
        TelegramUpdateSource::new(polling_transport, &options.token, options.long_poll_timeout);
    let worker_options = options.clone();
    let update_queue = RedisUpdateQueue::new(&options.redis_endpoint)
        .map_err(error_text)
        .map_err(CompositionError::UpdateWorkers)?;
    let handler = DurableParallelUpdateHandler::start(
        UPDATE_WORKER_COUNT,
        UPDATE_QUEUE_CAPACITY,
        update_queue,
        move || {
            build_native_dispatcher_with_stream_delivery(
                worker_options.borrowed(),
                stream_delivery.clone(),
            )
        },
    )
    .map_err(error_text)
    .map_err(CompositionError::UpdateWorkers)?;
    Ok(PollingRuntime::new(source, handler))
}

#[cfg(test)]
mod tests {
    use crate::lightning_payments::OpenNodeOptions;
    use crate::test_env::fresh_op;
    use crate::venice::VeniceOptions;
    use std::cell::RefCell;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use bot_adapters::bcra::{
        BcraRequest, BcraTransport, HttpResponse as BcraHttpResponse,
        TransportFailureKind as BcraFailure,
    };
    use bot_adapters::billing_read::{BillingRepository, ChargeHistoryRow};
    use bot_adapters::chat_config::ChatConfigRepository;
    use bot_adapters::coinmarketcap::{
        BitcoinPriceRequest, CoinMarketCapMarketTransport, CoinMarketCapTransport,
        HttpResponse as CoinMarketCapHttpResponse, MarketRequest, MarketRequestKind,
        TransportFailureKind as CoinMarketCapFailure,
    };
    use bot_adapters::criptoya::{
        CriptoYaRequest, CriptoYaTransport, HttpResponse as CriptoYaHttpResponse,
        TransportFailureKind as CriptoYaFailure,
    };
    use bot_adapters::finviz::{
        FinvizTransport, HttpResponse as FinvizHttpResponse, TransportFailureKind as FinvizFailure,
    };
    use bot_adapters::giphy::{
        GiphyTransport, HttpResponse as GiphyHttpResponse, SearchRequest,
        TransportFailureKind as GiphyFailure,
    };
    use bot_adapters::giphy_pool::GiphyPoolCache;
    use bot_adapters::link_preview::{
        LinkPreviewTransport, PreviewFailure, PreviewRequest, PreviewResponse,
    };
    use bot_adapters::openrouter_chat::OpenRouterPricingCache;
    use bot_adapters::polymarket::{
        HttpResponse as PolymarketHttpResponse, MidpointsRequest, PolymarketTransport,
        TransportFailureKind as PolymarketFailure,
    };
    use bot_adapters::redis_connection::RedisEndpoint;
    use bot_adapters::request_cache::RequestCache;
    use bot_adapters::stock_pool::StockPoolCache;
    use bot_adapters::telegram_http::{
        HttpResponse, TelegramMultipartRequest, TelegramRequest, TelegramTransport,
        TransportFailureKind,
    };
    use bot_adapters::telegram_polling::{PollFailure, PollOutcome};
    use bot_adapters::token_signal::{
        JsonResponse as TokenJsonResponse, TokenSignalAdapter, TokenSignalCache,
        TokenSignalTransport,
    };
    use bot_adapters::weather::{
        HttpResponse as WeatherHttpResponse, TransportFailureKind as WeatherFailure,
        WeatherRequest, WeatherTransport,
    };
    use bot_adapters::yahoo_finance::{
        HttpResponse as YahooHttpResponse, TransportFailureKind as YahooFailure, YahooChartRequest,
        YahooFinanceTransport, YahooSearchRequest,
    };
    use bot_core::chat_model::ChatModel;
    use bot_core::greeting_commands::GreetingCategory;
    use bot_core::image_model::{ChatModels, SelectedImageModels};
    use bot_core::locale::Locale;
    use bot_core::market_prices::CryptoMarketProvider;
    use bot_core::telegram_actions::{LabeledPrice, SendMessage, TelegramAction};
    use bot_core::telegram_input::ChatId;
    use bot_core::telegram_payments::StarPaymentRecord;
    use bot_core::token_signals::{
        PairToken, SignalQuery, SignalState, TokenAddress, TokenPair, TokenSignal,
    };
    use bot_core::{
        command_state::{
            IncomingCommandState, OutgoingCommandState, prepare_incoming_command_state,
            prepare_outgoing_command_state,
        },
        telegram_input::{MessageId, UserId},
    };
    use num_bigint::BigInt;

    use crate::dispatcher::{
        ActionReceipt, ActionSink, BcraSource, BillingTransferSink, ElectionSource,
        GroupAuthorizer, MarketPriceSource, MessageStateSink, OilPriceSource, RandomSource,
        RuntimeValues, ScheduledTaskSource, StarPaymentSink, StockPriceSource, TokenSignalSource,
        WeatherSource,
    };
    use crate::reconciliation::ActiveOperationRegistry;
    use crate::runtime::UpdateSource;

    use super::build_charge_history_page;

    use super::{
        CriptoYaRuloSource, NativeRuntimeOptions, OpenMeteoWeatherSource, PolymarketElectionSource,
        RedisCommandState, SystemRandomError, SystemRandomSource, SystemRuntimeValues,
        TelegramActionSink, TelegramActionSinkError, TelegramDeliveryCoordinator,
        TelegramGroupAuthorizer, TelegramUpdateSource, YahooOilPriceSource, YahooStockPriceSource,
        build_native_runtime, publish_telegram_commands,
    };
    use crate::ai_dispatch::{AiConversationInput, LinkImage};
    use crate::conversation::ConversationToolFactory;
    use crate::dispatcher::RuloSource;
    use crate::dispatcher::{LinkContext, LinkContextRequest};
    use bot_adapters::web_fetch::{WebFetchResponse, WebFetchTransport, WebFetchTransportError};

    fn ready_edit(
        decision: super::TelegramStreamDeliveryDecision,
    ) -> Option<super::PendingTelegramStreamEdit> {
        match decision {
            super::TelegramStreamDeliveryDecision::Ready(pending) => Some(pending),
            super::TelegramStreamDeliveryDecision::Idle
            | super::TelegramStreamDeliveryDecision::Wait(_) => None,
        }
    }

    fn db_env() -> Option<String> {
        std::env::var("TEST_DATABASE_URL").ok()
    }

    fn redis_env() -> Option<RedisEndpoint> {
        let port = std::env::var("TEST_REDIS_PORT").ok()?.parse().ok()?;
        let host = std::env::var("TEST_REDIS_HOST").unwrap_or(String::from("127.0.0.1"));
        let password = std::env::var("TEST_REDIS_PASSWORD").unwrap_or_default();
        Some(RedisEndpoint {
            host,
            port,
            password: (!password.is_empty()).then_some(password),
        })
    }

    /// Unwraps values a test has already established, without a separate
    /// failure branch.
    trait Must<T> {
        fn must(self) -> T;
    }

    impl<T, E> Must<T> for Result<T, E> {
        fn must(self) -> T {
            let Ok(value) = self else { unreachable!() };
            value
        }
    }

    impl<T> Must<T> for Option<T> {
        fn must(self) -> T {
            let Some(value) = self else { unreachable!() };
            value
        }
    }

    struct Transport {
        responses: RefCell<std::collections::VecDeque<Result<HttpResponse, TransportFailureKind>>>,
        requests: RefCell<Vec<TelegramRequest>>,
    }

    impl Transport {
        fn with(responses: Vec<Result<HttpResponse, TransportFailureKind>>) -> Self {
            Self {
                responses: RefCell::new(responses.into()),
                requests: RefCell::new(Vec::new()),
            }
        }

        fn next_response(&self) -> Result<HttpResponse, TransportFailureKind> {
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or(Err(TransportFailureKind::Request))
        }
    }

    #[derive(Clone)]
    struct BlockingTelegramTransport {
        active: Arc<AtomicUsize>,
        maximum: Arc<AtomicUsize>,
        entered: mpsc::Sender<()>,
        release: Arc<(Mutex<bool>, Condvar)>,
    }

    #[derive(Clone)]
    struct StreamDeliveryTransport {
        responses: Arc<Mutex<Vec<Result<HttpResponse, TransportFailureKind>>>>,
        requests: Arc<Mutex<Vec<TelegramRequest>>>,
        completed: mpsc::Sender<()>,
    }

    /// Answers by request (dollar market, USDT/USD, then USDT/ARS) so the
    /// concurrent CriptoYa fetches stay deterministic.
    struct CriptoTransport {
        results: Mutex<Vec<Result<CriptoYaHttpResponse, CriptoYaFailure>>>,
        requests: Mutex<Vec<CriptoYaRequest>>,
    }

    struct DollarTransportStub;

    impl bot_adapters::dollar::DollarTransport for DollarTransportStub {
        fn get(
            &self,
        ) -> Result<bot_adapters::dollar::HttpResponse, bot_adapters::dollar::TransportFailureKind>
        {
            Err(bot_adapters::dollar::TransportFailureKind::Request)
        }

        fn get_daily_history(
            &self,
        ) -> Result<bot_adapters::dollar::HttpResponse, bot_adapters::dollar::TransportFailureKind>
        {
            Err(bot_adapters::dollar::TransportFailureKind::Request)
        }
    }

    struct WeatherTransportStub {
        response: RefCell<Option<Result<WeatherHttpResponse, WeatherFailure>>>,
    }

    struct StockYahooTransportStub {
        chart_responses: RefCell<Vec<Result<YahooHttpResponse, YahooFailure>>>,
        search_responses: RefCell<Vec<Result<YahooHttpResponse, YahooFailure>>>,
        charts: RefCell<Vec<YahooChartRequest>>,
        searches: RefCell<Vec<YahooSearchRequest>>,
    }

    impl YahooFinanceTransport for StockYahooTransportStub {
        fn chart(&self, request: &YahooChartRequest) -> Result<YahooHttpResponse, YahooFailure> {
            self.charts.borrow_mut().push(request.clone());
            // Without intraday bars, quotes keep their daily change.
            if request.intraday {
                return Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[]}}"#.to_owned(),
                });
            }
            let mut responses = self.chart_responses.borrow_mut();
            let next = (!responses.is_empty()).then(|| responses.remove(0));
            next.unwrap_or(Err(YahooFailure::Request))
        }

        fn search(&self, request: &YahooSearchRequest) -> Result<YahooHttpResponse, YahooFailure> {
            self.searches.borrow_mut().push(request.clone());
            let mut responses = self.search_responses.borrow_mut();
            let next = (!responses.is_empty()).then(|| responses.remove(0));
            next.unwrap_or(Err(YahooFailure::Request))
        }
    }

    struct FinvizTransportStub {
        response: RefCell<Option<Result<FinvizHttpResponse, FinvizFailure>>>,
    }

    struct PolymarketTransportStub {
        events: RefCell<Option<Result<PolymarketHttpResponse, PolymarketFailure>>>,
        midpoints: RefCell<Option<Result<PolymarketHttpResponse, PolymarketFailure>>>,
        requests: RefCell<Vec<MidpointsRequest>>,
    }

    struct BitcoinTransportStub {
        response: RefCell<Option<Result<CoinMarketCapHttpResponse, CoinMarketCapFailure>>>,
    }

    struct BcraTransportStub;

    impl BcraTransport for BcraTransportStub {
        fn get(&self, _request: &BcraRequest) -> Result<BcraHttpResponse, BcraFailure> {
            Err(BcraFailure::Timeout)
        }
    }

    struct MarketTransportStub {
        responses: RefCell<Vec<Result<CoinMarketCapHttpResponse, CoinMarketCapFailure>>>,
        requests: RefCell<Vec<MarketRequest>>,
    }

    impl CoinMarketCapMarketTransport for MarketTransportStub {
        fn get_market(
            &self,
            request: &MarketRequest,
        ) -> Result<CoinMarketCapHttpResponse, CoinMarketCapFailure> {
            self.requests.borrow_mut().push(request.clone());
            let mut responses = self.responses.borrow_mut();
            let next = (!responses.is_empty()).then(|| responses.remove(0));
            next.unwrap_or(Err(CoinMarketCapFailure::Request))
        }
    }

    impl CoinMarketCapTransport for BitcoinTransportStub {
        fn get(
            &self,
            _: &BitcoinPriceRequest,
        ) -> Result<CoinMarketCapHttpResponse, CoinMarketCapFailure> {
            self.response
                .borrow_mut()
                .take()
                .unwrap_or(Err(CoinMarketCapFailure::Request))
        }
    }

    struct GiphyTransportStub;

    impl GiphyTransport for GiphyTransportStub {
        fn search(&self, request: &SearchRequest) -> Result<GiphyHttpResponse, GiphyFailure> {
            Ok(GiphyHttpResponse {
                status_code: 200,
                body: serde_json::json!({
                    "data":[{"images":{"original":{"url":format!("https://images.example.test/{}.gif", request.term)}}}]
                })
                .to_string(),
            })
        }
    }

    /// Reads no tweets and downloads no pictures, like a dead network.
    struct NoFetchStub;

    impl WebFetchTransport for NoFetchStub {
        fn get(&self, _url: &str) -> Result<WebFetchResponse, WebFetchTransportError> {
            Err(WebFetchTransportError::Connection)
        }
    }

    fn own_links(text: &str) -> LinkContextRequest<'_> {
        LinkContextRequest {
            text,
            replied_text: None,
            own_links_known: false,
            own_image_url: None,
            wants_image: true,
        }
    }

    /// Answers from a fixed address book and records what was asked for.
    struct RoutedFetchStub {
        routes: Vec<(&'static str, WebFetchResponse)>,
        requests: std::cell::RefCell<Vec<String>>,
    }

    impl WebFetchTransport for RoutedFetchStub {
        fn get(&self, url: &str) -> Result<WebFetchResponse, WebFetchTransportError> {
            self.requests.borrow_mut().push(url.to_owned());
            self.routes
                .iter()
                .find(|(prefix, _)| url.starts_with(prefix))
                .map(|(_, response)| response.clone())
                .ok_or(WebFetchTransportError::Connection)
        }
    }

    fn fetched(content_type: &str, body: &[u8]) -> WebFetchResponse {
        WebFetchResponse {
            status_code: 200,
            content_type: content_type.to_owned(),
            location: None,
            body: body.to_vec(),
            truncated: false,
        }
    }

    const SYNTHETIC_TWEET: &str = r#"{"code":200,"tweet":{"url":"https://x.com/a/status/1","text":"A synthetic status.","author":{"name":"Example"},"media":{"all":[{"type":"photo","url":"https://pbs.twimg.com/media/a.jpg?name=orig"}]}}}"#;

    fn tweet_routes(photo: Option<&[u8]>) -> RoutedFetchStub {
        let mut routes = vec![(
            "https://api.fxtwitter.com/status/1",
            fetched("application/json", SYNTHETIC_TWEET.as_bytes()),
        )];
        if let Some(photo) = photo {
            routes.push((
                "https://pbs.twimg.com/media/a.jpg",
                fetched("image/jpeg", photo),
            ));
        }
        RoutedFetchStub {
            routes,
            requests: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// A page with a title and, on `/pic/` addresses, a preview picture.
    struct PagePreviewStub;

    impl LinkPreviewTransport for PagePreviewStub {
        fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
            let image = if request.url.contains("/pic/") {
                "<meta property='og:image' content='https://cdn.example.test/page.png'>"
            } else {
                ""
            };
            Ok(PreviewResponse {
                status_code: 200,
                final_url: request.url.clone(),
                content_type: "text/html".to_owned(),
                content_length: None,
                location: None,
                body: format!("<meta property='og:title' content='page title'>{image}"),
            })
        }
    }

    fn link_source<W: WebFetchTransport>(
        fetch: W,
    ) -> super::NativeLinkReplacementSource<PagePreviewStub, PublicResolverStub, W> {
        super::NativeLinkReplacementSource {
            transport: PagePreviewStub,
            context_transport: PagePreviewStub,
            context_resolver: PublicResolverStub,
            context_fetch: fetch,
        }
    }

    fn replied_to(replied_text: &str) -> LinkContextRequest<'_> {
        LinkContextRequest {
            text: "real?",
            replied_text: Some(replied_text),
            own_links_known: false,
            own_image_url: None,
            wants_image: true,
        }
    }

    #[test]
    fn link_context_reports_setup_failures_at_every_transport_boundary() {
        use super::read_live_link_context_with;
        use bot_adapters::link_preview::ReqwestLinkPreviewTransport;

        assert!(
            super::read_live_link_context(replied_to(""))
                .is_ok_and(|context| context.text.is_none())
        );

        for stage in 0..3 {
            let result = read_live_link_context_with(
                replied_to(""),
                || {
                    if stage == 0 {
                        Err(PreviewFailure::Connection)
                    } else {
                        ReqwestLinkPreviewTransport::new()
                    }
                },
                || {
                    if stage == 1 {
                        Err(PreviewFailure::Timeout)
                    } else {
                        ReqwestLinkPreviewTransport::new()
                    }
                },
                || {
                    Err(WebFetchTransportError::Other(
                        "synthetic client failure".to_owned(),
                    ))
                },
            );
            assert_eq!(
                result.err().as_deref(),
                Some(
                    [
                        "Connection",
                        "Timeout",
                        r#"Other("synthetic client failure")"#
                    ][stage]
                )
            );
        }
    }

    #[test]
    fn incomplete_link_metadata_keeps_the_source_and_omits_empty_fields() {
        let url = "https://example.test/resource";
        let preview = bot_adapters::link_preview::PreviewInspection {
            final_url: url.to_owned(),
            metadata: bot_adapters::link_preview::PreviewMetadata {
                title: None,
                description: Some("Description".to_owned()),
                canonical_url: None,
                media_url: None,
                media_content_type: None,
                media_size: None,
                image_url: None,
            },
            embeddable: false,
            status_code: Some(200),
            failure: None,
        };
        assert_eq!(
            super::preview_lines(&preview),
            [url, "descripcion: Description"]
        );
        let tweet = bot_adapters::web_fetch::TweetContent {
            url: url.to_owned(),
            author: " ".to_owned(),
            date: "Nov 22".to_owned(),
            text: String::new(),
            quote: None,
            photos: Vec::new(),
            video_count: 0,
            media_unavailable: false,
        };
        assert_eq!(super::tweet_lines(&tweet), [url, "fecha: Nov 22"]);
    }

    #[test]
    fn task_admin_client_setup_errors_stay_diagnostic() {
        assert!(matches!(
            super::task_admin_transport(Err(TransportFailureKind::Request)),
            Err(error) if error == "Request"
        ));
    }

    #[test]
    fn invalid_preview_redirects_stop_before_the_second_request() {
        struct InvalidRedirect;
        impl LinkPreviewTransport for InvalidRedirect {
            fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
                assert_eq!(request.url, "https://example.test/resource");
                assert!(!request.follow_redirects);
                Ok(PreviewResponse {
                    status_code: 302,
                    final_url: request.url.clone(),
                    content_type: String::new(),
                    content_length: None,
                    location: Some("http://[".to_owned()),
                    body: String::new(),
                })
            }
        }
        let transport = super::PublicLinkPreviewTransport {
            inner: &InvalidRedirect,
            resolver: &PublicResolverStub,
        };
        let outcome = transport.request(&PreviewRequest {
            url: "https://example.test/resource".to_owned(),
            method: bot_adapters::link_preview::PreviewMethod::Get,
            follow_redirects: true,
        });
        assert!(matches!(outcome, Err(PreviewFailure::Request)));
    }

    #[test]
    fn a_replied_tweet_link_brings_its_text_and_photo_to_the_turn() {
        let mut source = link_source(tweet_routes(Some(b"pixels")));
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            replied_to("https://fixupx.com/a/status/1\n\ncompartido por @ana"),
        );
        assert_eq!(
            context.text.as_deref(),
            Some(
                "LINKS DEL MENSAJE RESPONDIDO:\n1. https://x.com/a/status/1\nautor: Example\ntexto: A synthetic status.\nfotos: 1"
            )
        );
        assert_eq!(
            context.image,
            LinkImage::Attached {
                bytes: std::sync::Arc::from(&b"pixels"[..]),
                source_url: "https://x.com/a/status/1".to_owned(),
            }
        );
        assert_eq!(
            source.context_fetch.requests.borrow()[1],
            "https://pbs.twimg.com/media/a.jpg?name=large"
        );
    }

    #[test]
    fn a_tweet_photo_is_announced_but_not_downloaded_when_nobody_asked() {
        let mut source = link_source(tweet_routes(Some(b"pixels")));
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                wants_image: false,
                ..replied_to("https://x.com/a/status/1")
            },
        );
        assert_eq!(
            context.image,
            LinkImage::Unavailable {
                source_url: "https://x.com/a/status/1".to_owned(),
            }
        );
        assert_eq!(source.context_fetch.requests.borrow().len(), 1);
    }

    #[test]
    fn a_tweet_photo_that_wont_download_is_announced_and_logged() {
        let mut source = link_source(tweet_routes(None));
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            replied_to("https://x.com/a/status/1"),
        );
        assert_eq!(
            context.image,
            LinkImage::Unavailable {
                source_url: "https://x.com/a/status/1".to_owned(),
            }
        );
        assert_eq!(context.diagnostics.len(), 1);
        assert!(context.diagnostics[0].starts_with("AI link image:"));
        assert!(context.text.is_some());
    }

    #[test]
    fn page_pictures_reach_the_turn_only_when_someone_asked() {
        let picture = RoutedFetchStub {
            routes: vec![(
                "https://cdn.example.test/page.png",
                fetched("image/png", b"page"),
            )],
            requests: std::cell::RefCell::new(Vec::new()),
        };
        let mut source = link_source(picture);
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            replied_to("https://example.com/pic/nota"),
        );
        assert_eq!(
            context.text.as_deref(),
            Some(
                "LINKS DEL MENSAJE RESPONDIDO:\n1. https://example.com/pic/nota\ntitulo: page title"
            )
        );
        assert_eq!(
            context.image,
            LinkImage::Attached {
                bytes: std::sync::Arc::from(&b"page"[..]),
                source_url: "https://example.com/pic/nota".to_owned(),
            }
        );
        let unasked = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                wants_image: false,
                ..replied_to("https://example.com/pic/nota")
            },
        );
        assert_eq!(unasked.image, LinkImage::None);
    }

    #[test]
    fn links_are_read_once_with_the_messages_own_first_and_a_cap_on_the_total() {
        let mut source = link_source(NoFetchStub);
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                text: "https://example.com/a",
                ..replied_to(
                    "https://example.com/a https://example.com/b https://example.com/c https://example.com/d https://youtu.be/e",
                )
            },
        );
        assert_eq!(
            context.text.as_deref(),
            Some(
                "LINKS DEL MENSAJE:\n1. https://example.com/a\ntitulo: page title\n\nLINKS DEL MENSAJE RESPONDIDO:\n1. https://example.com/b\ntitulo: page title\n2. https://example.com/c\ntitulo: page title"
            )
        );
        assert_eq!(context.image, LinkImage::None);
    }

    #[test]
    fn links_the_fix_already_previewed_only_add_the_photo() {
        let mut source = link_source(tweet_routes(Some(b"pixels")));
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                own_links_known: true,
                own_image_url: Some("https://pbs.fxtwitter.com/media/a.jpg"),
                ..own_links("https://x.com/a/status/1 https://example.com/nota")
            },
        );
        assert_eq!(context.text, None);
        assert_eq!(
            context.image,
            LinkImage::Attached {
                bytes: std::sync::Arc::from(&b"pixels"[..]),
                source_url: "https://x.com/a/status/1".to_owned(),
            }
        );

        // Nothing but the fix's own picture to go on.
        let picture = RoutedFetchStub {
            routes: vec![(
                "https://cdn.example.test/page.png",
                fetched("image/png", b"page"),
            )],
            requests: std::cell::RefCell::new(Vec::new()),
        };
        let mut source = link_source(picture);
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                own_links_known: true,
                own_image_url: Some("https://cdn.example.test/page.png"),
                ..own_links("https://example.com/nota")
            },
        );
        assert_eq!(context.text, None);
        assert_eq!(
            context.image,
            LinkImage::Attached {
                bytes: std::sync::Arc::from(&b"page"[..]),
                source_url: "https://example.com/nota".to_owned(),
            }
        );
        assert_eq!(source.context_fetch.requests.borrow().len(), 1);
    }

    #[test]
    fn link_pictures_stay_off_private_addresses() {
        let private = RoutedFetchStub {
            routes: vec![(
                "https://internal.example.test/",
                fetched("image/png", b"secret"),
            )],
            requests: std::cell::RefCell::new(Vec::new()),
        };
        let mut source = link_source(private);
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            LinkContextRequest {
                own_links_known: true,
                own_image_url: Some("https://internal.example.test/a.png"),
                ..own_links("https://example.com/nota")
            },
        );
        assert!(matches!(context.image, LinkImage::Unavailable { .. }));
        assert_eq!(source.context_fetch.requests.borrow().len(), 0);
    }

    #[test]
    fn tweets_list_all_they_have_and_a_dead_media_link_reads_as_a_missing_picture() {
        let full = r#"{"code":200,"tweet":{"url":"https://x.com/a/status/1","text":"Mirá.","created_at":"Thu Nov 05 2026","author":{"name":"Example"},"media":{"all":[{"type":"video","url":"https://video.twimg.com/a.mp4"}]},"quote":{"text":"El original.","author":{"name":"Otro"}}}}"#;
        let mut source = link_source(RoutedFetchStub {
            routes: vec![(
                "https://api.fxtwitter.com/status/1",
                fetched("application/json", full.as_bytes()),
            )],
            requests: std::cell::RefCell::new(Vec::new()),
        });
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            own_links("https://x.com/a/status/1"),
        );
        assert_eq!(
            context.text.as_deref(),
            Some(
                "LINKS DEL MENSAJE:\n1. https://x.com/a/status/1\nautor: Example\nfecha: Thu Nov 05 2026\ntexto: Mirá.\ncita a Otro: El original.\nvideos que no podés ver: 1"
            )
        );
        assert_eq!(context.image, LinkImage::None);

        let oembed = r#"{"author_name":"Example","html":"<blockquote><p>Mirá. pic.twitter.com/abc</p></blockquote>"}"#;
        let mut source = link_source(RoutedFetchStub {
            routes: vec![(
                "https://publish.twitter.com/oembed",
                fetched("application/json", oembed.as_bytes()),
            )],
            requests: std::cell::RefCell::new(Vec::new()),
        });
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            own_links("https://x.com/a/status/1"),
        );
        assert_eq!(
            context.image,
            LinkImage::Unavailable {
                source_url: "https://x.com/a/status/1".to_owned(),
            }
        );
        assert_eq!(context.diagnostics, Vec::<String>::new());
    }

    #[test]
    fn the_live_link_reader_runs_without_touching_the_network_when_there_are_no_links() {
        assert_eq!(
            super::read_live_link_context(own_links("sin links")),
            Ok(LinkContext::default())
        );
    }

    #[test]
    fn link_downloads_stop_at_the_shared_deadline() {
        let expired = super::DeadlineWebFetchTransport {
            inner: &NoFetchStub,
            deadline: std::time::Instant::now(),
        };
        assert_eq!(
            expired.get("https://example.com"),
            Err(WebFetchTransportError::Timeout)
        );
        let down = super::DeadlineWebFetchTransport {
            inner: &NoFetchStub,
            deadline: std::time::Instant::now() + std::time::Duration::from_secs(60),
        };
        assert_eq!(
            down.get("https://example.com"),
            Err(WebFetchTransportError::Connection)
        );
        let routes = tweet_routes(Some(b"pixels"));
        let open = super::DeadlineWebFetchTransport {
            inner: &routes,
            deadline: std::time::Instant::now() + std::time::Duration::from_secs(60),
        };
        assert!(open.get("https://pbs.twimg.com/media/a.jpg").is_ok());
    }

    struct LinkPreviewTransportStub;

    struct PublicResolverStub;

    impl bot_adapters::web_fetch::HostResolver for PublicResolverStub {
        fn addresses(&self, hostname: &str, _: u16) -> Result<Vec<std::net::IpAddr>, String> {
            let address = if hostname.starts_with("internal.") {
                [10, 0, 0, 1]
            } else {
                [93, 184, 216, 34]
            };
            Ok(vec![std::net::IpAddr::from(address)])
        }
    }

    /// Redirects `/hop/<target>` to `<target>` and records every request.
    struct RedirectingPreviewTransport {
        requests: std::cell::RefCell<Vec<PreviewRequest>>,
    }

    impl LinkPreviewTransport for RedirectingPreviewTransport {
        fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
            self.requests.borrow_mut().push(request.clone());
            let location = request
                .url
                .split_once("/hop/")
                .map(|(_, target)| target.to_owned());
            Ok(PreviewResponse {
                status_code: if location.is_some() { 302 } else { 200 },
                final_url: request.url.clone(),
                content_type: "text/html".to_owned(),
                content_length: None,
                location,
                body: "<meta property='og:title' content='public title'>".to_owned(),
            })
        }
    }

    impl LinkPreviewTransport for LinkPreviewTransportStub {
        fn request(&self, request: &PreviewRequest) -> Result<PreviewResponse, PreviewFailure> {
            let media = if request.url.contains("plain") {
                String::new()
            } else {
                "<meta property='og:video' content='https://cdn.example.test/video.mp4'>".to_owned()
            };
            if request.url.contains("cdn.example.test") {
                return Ok(PreviewResponse {
                    status_code: 200,
                    final_url: request.url.clone(),
                    content_type: "video/mp4".to_owned(),
                    content_length: Some(25_000_000),
                    location: None,
                    body: String::new(),
                });
            }
            Ok(PreviewResponse {
                status_code: 200,
                final_url: request.url.clone(),
                content_type: "text/html".to_owned(),
                content_length: None,
                location: None,
                body: format!(
                    "<meta property='og:title' content='{}'><meta property='og:description' content='{}'>{media}",
                    "title ".repeat(40),
                    "description ".repeat(40)
                ),
            })
        }

        fn download_video(&self, _: &str, _: u64) -> Result<Vec<u8>, PreviewFailure> {
            Ok(vec![1, 2, 3])
        }
    }

    impl PolymarketTransport for PolymarketTransportStub {
        fn events(&self) -> Result<PolymarketHttpResponse, PolymarketFailure> {
            self.events
                .borrow_mut()
                .take()
                .unwrap_or(Err(PolymarketFailure::Request))
        }

        fn midpoints(
            &self,
            request: &MidpointsRequest,
        ) -> Result<PolymarketHttpResponse, PolymarketFailure> {
            self.requests.borrow_mut().push(request.clone());
            self.midpoints
                .borrow_mut()
                .take()
                .unwrap_or(Err(PolymarketFailure::Request))
        }
    }

    impl FinvizTransport for FinvizTransportStub {
        fn fetch(&self) -> Result<FinvizHttpResponse, FinvizFailure> {
            self.response
                .borrow_mut()
                .take()
                .unwrap_or(Err(FinvizFailure::Request))
        }
    }

    impl WeatherTransport for WeatherTransportStub {
        fn get(&self, _request: &WeatherRequest) -> Result<WeatherHttpResponse, WeatherFailure> {
            self.response
                .borrow_mut()
                .take()
                .unwrap_or(Err(WeatherFailure::Request))
        }
    }

    #[derive(Default)]
    struct WeatherCacheStub;

    impl RequestCache for WeatherCacheStub {
        type Error = std::convert::Infallible;

        fn get(&mut self, _key: &str) -> Result<Option<String>, Self::Error> {
            Ok(None)
        }

        fn set(&mut self, _key: &str, _value: &str, _ttl_seconds: i64) -> Result<(), Self::Error> {
            Ok(())
        }

        fn take(&mut self, _key: &str) -> Result<Option<String>, Self::Error> {
            Ok(None)
        }

        fn claim(
            &mut self,
            _key: &str,
            _value: &str,
            _ttl_seconds: i64,
        ) -> Result<bool, Self::Error> {
            Ok(true)
        }
    }

    impl bot_adapters::dollar::DollarCache for WeatherCacheStub {
        fn set_if_absent(
            &mut self,
            _key: &str,
            _value: &str,
            _ttl_seconds: i64,
        ) -> Result<bool, Self::Error> {
            Ok(true)
        }
    }

    impl StockPoolCache for WeatherCacheStub {
        type Error = std::convert::Infallible;

        fn get(&mut self, _key: &str) -> Result<Option<String>, Self::Error> {
            Ok(None)
        }

        fn set(&mut self, _key: &str, _value: &str, _ttl_seconds: i64) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    impl GiphyPoolCache for WeatherCacheStub {
        type Error = std::convert::Infallible;

        fn get(&mut self, _key: &str) -> Result<Option<String>, Self::Error> {
            Ok(None)
        }

        fn set(&mut self, _key: &str, _value: &str, _ttl_seconds: i64) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    impl CriptoYaTransport for CriptoTransport {
        fn get(&self, request: &CriptoYaRequest) -> Result<CriptoYaHttpResponse, CriptoYaFailure> {
            super::lock_unpoisoned(&self.requests).push(request.clone());
            let index = match request {
                CriptoYaRequest::Dollar => 0,
                CriptoYaRequest::Exchange { fiat, .. } if fiat == "USD" => 1,
                CriptoYaRequest::Exchange { .. } => 2,
            };
            self.results
                .lock()
                .ok()
                .and_then(|results| results.get(index).cloned())
                .unwrap_or(Err(CriptoYaFailure::Request))
        }
    }

    impl TelegramTransport for Transport {
        fn send(&self, request: &TelegramRequest) -> Result<HttpResponse, TransportFailureKind> {
            self.requests.borrow_mut().push(request.clone());
            self.next_response()
        }

        fn send_action_multipart(
            &self,
            _request: &TelegramMultipartRequest,
        ) -> Result<HttpResponse, TransportFailureKind> {
            self.next_response()
        }
    }

    impl TelegramTransport for BlockingTelegramTransport {
        fn send(&self, _request: &TelegramRequest) -> Result<HttpResponse, TransportFailureKind> {
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.maximum.fetch_max(active, Ordering::SeqCst);
            let _ = self.entered.send(());
            let (released, wake) = &*self.release;
            let guard = released
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drop(wake.wait_while(guard, |released| !*released));
            self.active.fetch_sub(1, Ordering::SeqCst);
            Ok(HttpResponse {
                status_code: 200,
                body: r#"{"ok":true,"result":{"message_id":9}}"#.to_owned(),
            })
        }
    }

    impl TelegramTransport for StreamDeliveryTransport {
        fn send(&self, request: &TelegramRequest) -> Result<HttpResponse, TransportFailureKind> {
            self.requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(request.clone());
            let response = self
                .responses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop()
                .unwrap_or(Err(TransportFailureKind::Request));
            let _ = self.completed.send(());
            response
        }
    }

    fn transport(status_code: u16, body: &str) -> Transport {
        Transport::with(vec![telegram_response(status_code, body)])
    }

    fn telegram_response(
        status_code: u16,
        body: &str,
    ) -> Result<HttpResponse, TransportFailureKind> {
        Ok(HttpResponse {
            status_code,
            body: body.to_owned(),
        })
    }

    fn read_command(reader: &mut BufReader<TcpStream>) -> std::io::Result<Vec<String>> {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let count = line
            .trim_end()
            .strip_prefix('*')
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            line.clear();
            reader.read_line(&mut line)?;
            let length = line
                .trim_end()
                .strip_prefix('$')
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
            let mut bytes = vec![0_u8; length + 2];
            std::io::Read::read_exact(reader, &mut bytes)?;
            values.push(String::from_utf8_lossy(&bytes[..length]).into_owned());
        }
        Ok(values)
    }

    #[test]
    fn polling_source_uses_configured_timeout_token_and_offset() {
        let transport = transport(200, r#"{"ok":true,"result":[]}"#);
        let mut source =
            TelegramUpdateSource::new(transport, "synthetic-token", Duration::from_secs(17));
        assert_eq!(source.poll(Some(42)), Ok(PollOutcome::Updates(Vec::new())));
        let requests = source.transport.requests.borrow();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].token, "synthetic-token");
        assert_eq!(requests[0].timeout, Duration::from_secs(32));
        assert_eq!(
            requests[0]
                .json_payload
                .as_ref()
                .and_then(|payload| payload.get("offset")),
            Some(&serde_json::json!(42))
        );
    }

    #[test]
    fn polling_transport_failure_is_retryable_not_an_invalid_update() {
        let transport = Transport::with(vec![Err(TransportFailureKind::Timeout)]);
        let mut source = TelegramUpdateSource::new(transport, "token", Duration::from_secs(30));
        assert_eq!(
            source.poll(None),
            Ok(PollOutcome::Retry(PollFailure::Transport {
                failure: TransportFailureKind::Timeout
            }))
        );
    }

    #[test]
    fn action_sink_accepts_only_confirmed_delivery() {
        let mut sink = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":9}}"#),
            "token",
        );
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Ok(ActionReceipt {
                message_id: Some(bot_core::telegram_input::MessageId(9))
            })
        );

        let rate_limit = r#"{"ok":false,"error_code":429,"parameters":{"retry_after":4}}"#;
        let transport = Transport::with(vec![
            telegram_response(429, rate_limit),
            telegram_response(429, rate_limit),
            telegram_response(429, rate_limit),
        ]);
        let waits = Arc::new(Mutex::new(Vec::new()));
        let recorded_waits = waits.clone();
        let mut sink = TelegramActionSink::new(transport, "token").with_wait(move |duration| {
            super::lock_unpoisoned(&recorded_waits).push(duration);
        });
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Err(TelegramActionSinkError::RateLimited {
                retry_after_seconds: Some(4)
            })
        );
        assert_eq!(sink.transport.requests.borrow().len(), 3);
        assert!(waits.lock().is_ok_and(|waits| {
            waits.as_slice() == [Duration::from_secs(4), Duration::from_secs(4)]
        }));
    }

    #[test]
    fn action_sink_does_not_wait_out_long_flood_waits() {
        let transport = Transport::with(vec![telegram_response(
            429,
            r#"{"ok":false,"error_code":429,"parameters":{"retry_after":61}}"#,
        )]);
        // A wait would retry the send, and the transport has one response.
        let mut sink = TelegramActionSink::new(transport, "token");
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Err(TelegramActionSinkError::RateLimited {
                retry_after_seconds: Some(61)
            })
        );
        assert_eq!(sink.transport.requests.borrow().len(), 1);
    }

    #[test]
    fn action_sink_retries_rate_limits_and_delivers_the_original_action() {
        let transport = Transport::with(vec![
            telegram_response(
                429,
                r#"{"ok":false,"error_code":429,"parameters":{"retry_after":60}}"#,
            ),
            telegram_response(200, r#"{"ok":true,"result":{"message_id":9}}"#),
        ]);
        let waits = Arc::new(Mutex::new(Vec::new()));
        let recorded_waits = waits.clone();
        let mut sink = TelegramActionSink::new(transport, "token").with_wait(move |duration| {
            super::lock_unpoisoned(&recorded_waits).push(duration);
        });
        let action = TelegramAction::SendMessage(SendMessage::new(ChatId(1), "hello"));

        assert_eq!(
            sink.execute(action),
            Ok(ActionReceipt {
                message_id: Some(MessageId(9))
            })
        );
        assert_eq!(sink.transport.requests.borrow().len(), 2);
        assert!(
            waits
                .lock()
                .is_ok_and(|waits| waits.as_slice() == [Duration::from_secs(60)])
        );
    }

    #[test]
    fn action_sinks_coordinate_delivery_to_the_same_chat() {
        let active = Arc::new(AtomicUsize::new(0));
        let maximum = Arc::new(AtomicUsize::new(0));
        let (entered_sender, entered_receiver) = mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let transport = BlockingTelegramTransport {
            active: active.clone(),
            maximum: maximum.clone(),
            entered: entered_sender,
            release: release.clone(),
        };
        let delivery = TelegramDeliveryCoordinator::default();
        let mut first = TelegramActionSink::new(transport.clone(), "token")
            .with_delivery_coordinator(delivery.clone());
        let mut second =
            TelegramActionSink::new(transport, "token").with_delivery_coordinator(delivery);

        let first_send = thread::spawn(move || {
            first.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(777),
                "first",
            )))
        });
        assert_eq!(
            entered_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(())
        );
        let second_send = thread::spawn(move || {
            second.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(777),
                "second",
            )))
        });
        assert!(
            entered_receiver
                .recv_timeout(Duration::from_millis(20))
                .is_err()
        );

        *super::lock_unpoisoned(&release.0) = true;
        release.1.notify_all();
        assert!(first_send.join().is_ok_and(|result| result.is_ok()));
        assert!(second_send.join().is_ok_and(|result| result.is_ok()));
        assert_eq!(maximum.load(Ordering::SeqCst), 1);
    }

    fn stream_edit(chat_id: i64, message_id: i64, text: &str) -> TelegramAction {
        TelegramAction::EditMessageNoPreview {
            chat_id: ChatId(chat_id),
            message_id: MessageId(message_id),
            text: text.to_owned(),
            reply_markup: None,
        }
    }

    fn stream_delivery_fixture() -> (
        super::TelegramStreamDelivery,
        Arc<Mutex<super::TelegramStreamDeliveryState>>,
        mpsc::Receiver<()>,
    ) {
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, receiver) = mpsc::sync_channel(1);
        let delivery = super::TelegramStreamDelivery {
            shards: Arc::from(vec![super::TelegramStreamDeliveryShard {
                state: Arc::clone(&state),
                wake,
            }]),
        };
        (delivery, state, receiver)
    }

    #[test]
    fn telegram_stream_delivery_coalesces_intermediate_snapshots() {
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, _receiver) = mpsc::sync_channel(1);
        let delivery = super::TelegramStreamDelivery {
            shards: Arc::from(vec![super::TelegramStreamDeliveryShard {
                state: Arc::clone(&state),
                wake,
            }]),
        };

        assert!(delivery.enqueue(stream_edit(7, 80, "first")));
        assert!(delivery.enqueue(stream_edit(7, 80, "latest")));
        assert_eq!(super::lock_unpoisoned(&state).pending.len(), 1);
        assert_eq!(super::lock_unpoisoned(&state).order.len(), 1);

        let decision = super::lock_unpoisoned(&state).take_next();
        assert!(matches!(
            decision,
            super::TelegramStreamDeliveryDecision::Ready(pending)
                if pending.final_response.is_none()
                    && matches!(
                        &pending.action,
                        TelegramAction::EditMessageNoPreview { text, .. } if text == "latest"
                    )
        ));
        assert!(matches!(
            super::lock_unpoisoned(&state).take_next(),
            super::TelegramStreamDeliveryDecision::Idle
        ));
    }

    #[test]
    fn telegram_stream_delivery_cycles_thinking_status_frames() {
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::from([(
                key,
                super::TelegramStreamThinkingAnimation {
                    text: "Pensando".to_owned(),
                    frame: 1,
                    next_frame_at: Instant::now(),
                },
            )]),
        };

        for expected in ["Pensando..", "Pensando...", "Pensando."] {
            state.thinking.get_mut(&key).must().next_frame_at = Instant::now();
            assert!(matches!(
                state.take_next(),
                super::TelegramStreamDeliveryDecision::Ready(pending)
                    if pending.final_response.is_none()
                        && matches!(
                            &pending.action,
                            TelegramAction::EditMessageNoPreview { text, .. } if text == expected
                        )
            ));
        }
    }

    #[test]
    fn thinking_frame_replaces_an_unsent_draft_in_the_same_queue_slot() {
        let (delivery, shared, _receiver) = stream_delivery_fixture();
        delivery.start_thinking(ChatId(7), MessageId(80), "Thinking");
        delivery.enqueue(stream_edit(7, 80, "first draft"));
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let mut state = super::lock_unpoisoned(&shared);
        state.thinking.get_mut(&key).must().next_frame_at = Instant::now();
        state.enqueue_due_thinking_edits();
        assert_eq!(state.order.len(), 1);
        assert!(matches!(
            state.pending.get(&key).map(|pending| &pending.action),
            Some(TelegramAction::EditMessageNoPreview { text, .. }) if text == "Thinking.."
        ));
    }

    #[test]
    fn telegram_action_sink_forwards_thinking_animation_lifecycle() {
        let mut direct_sink = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":true}"#),
            "synthetic-token",
        );
        direct_sink.start_stream_thinking(ChatId(7), MessageId(80), "Pensando");
        direct_sink.stop_stream_thinking(ChatId(7), MessageId(80));

        let (delivery, state, receiver) = stream_delivery_fixture();
        let mut sink = direct_sink.with_stream_delivery(delivery);
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };

        sink.start_stream_thinking(ChatId(7), MessageId(80), "Pensando");
        assert!(receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        {
            let mut state = super::lock_unpoisoned(&state);
            let animation = state.thinking.get(&key).must();
            assert_eq!(animation.text, "Pensando");
            assert_eq!(animation.frame, 1);
            assert!(matches!(
                state.take_next(),
                super::TelegramStreamDeliveryDecision::Wait(wait) if wait > Duration::ZERO
            ));
            state.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "draft"),
                    final_response: None,
                },
            );
        }

        sink.stop_stream_thinking(ChatId(7), MessageId(80));
        assert!(receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        {
            let state = super::lock_unpoisoned(&state);
            assert!(!state.thinking.contains_key(&key));
            assert!(!state.pending.contains_key(&key));
        }

        sink.start_stream_thinking(ChatId(7), MessageId(80), "Pensando");
        assert!(receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        let (final_sender, _final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: TelegramAction::EditMessage {
                        chat_id: ChatId(7),
                        message_id: MessageId(80),
                        text: "final".to_owned(),
                        reply_markup: None,
                    },
                    final_response: Some(final_sender),
                },
            );
        }
        sink.stop_stream_thinking(ChatId(7), MessageId(80));
        let state = super::lock_unpoisoned(&state);
        assert!(!state.thinking.contains_key(&key));
        assert!(matches!(
            state.pending.get(&key).map(|pending| &pending.action),
            Some(TelegramAction::EditMessage { text, .. }) if text == "final"
        ));
    }

    #[test]
    fn telegram_stream_delivery_prioritizes_final_answers_over_intermediate_edits() {
        let intermediate_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let (final_sender, _final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::from([intermediate_key, final_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::from([(
                final_key,
                super::TelegramStreamThinkingAnimation {
                    text: "Pensando".to_owned(),
                    frame: 1,
                    next_frame_at: Instant::now(),
                },
            )]),
        };
        state.pending.insert(
            intermediate_key,
            super::PendingTelegramStreamEdit {
                key: intermediate_key,
                action: stream_edit(7, 80, "stale draft"),
                final_response: None,
            },
        );
        state.pending.insert(
            final_key,
            super::PendingTelegramStreamEdit {
                key: final_key,
                action: TelegramAction::EditMessage {
                    chat_id: ChatId(8),
                    message_id: MessageId(81),
                    text: "final answer".to_owned(),
                    reply_markup: None,
                },
                final_response: Some(final_sender),
            },
        );

        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Ready(pending)
                if pending.key == final_key
                    && pending.final_response.is_some()
                    && matches!(
                        &pending.action,
                        TelegramAction::EditMessage { text, .. } if text == "final answer"
                    )
        ));
        assert!(state.pending.contains_key(&intermediate_key));
    }

    #[test]
    fn telegram_stream_delivery_rate_limits_each_chat_without_blocking_other_chats() {
        let limited_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let ready_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::from([limited_key, ready_key]),
            last_intermediate_edit: std::collections::HashMap::from([(7, Instant::now())]),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        };
        state.pending.insert(
            limited_key,
            super::PendingTelegramStreamEdit {
                key: limited_key,
                action: stream_edit(7, 80, "limited"),
                final_response: None,
            },
        );
        state.pending.insert(
            ready_key,
            super::PendingTelegramStreamEdit {
                key: ready_key,
                action: stream_edit(8, 81, "ready"),
                final_response: None,
            },
        );

        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Ready(pending) if pending.key == ready_key
        ));
        assert!(state.pending.contains_key(&limited_key));
    }

    #[test]
    fn telegram_stream_delivery_pauses_intermediate_edits_until_rate_limit_passes() {
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 81,
        };
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "draft"),
                    final_response: None,
                },
            )]),
            order: std::collections::VecDeque::from([key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        };
        state.pause_intermediate_edits(7, Duration::from_secs(20));

        let decision = state.take_next();
        assert!(matches!(
            decision,
            super::TelegramStreamDeliveryDecision::Wait(wait)
                if wait > Duration::from_secs(19) && wait <= Duration::from_secs(20)
        ));
        assert!(state.pending.contains_key(&key));

        let (final_sender, _final_receiver) = std::sync::mpsc::channel();
        state.order.push_back(final_key);
        state.pending.insert(
            final_key,
            super::PendingTelegramStreamEdit {
                key: final_key,
                action: stream_edit(7, 81, "final"),
                final_response: Some(final_sender),
            },
        );
        let decision = state.take_next();
        assert!(matches!(
            decision,
            super::TelegramStreamDeliveryDecision::Ready(pending) if pending.key == final_key
        ));

        state.rate_limited_until.insert(7, Instant::now());
        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Ready(pending) if pending.key == key
        ));
        state.prune_inactive_intermediate_edit(7);
        assert!(state.rate_limited_until.is_empty());
    }

    #[test]
    fn telegram_stream_delivery_prunes_throttle_state_when_chat_is_idle() {
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "active"),
                    final_response: None,
                },
            )]),
            order: std::collections::VecDeque::from([key]),
            last_intermediate_edit: std::collections::HashMap::from([(7, Instant::now())]),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        };

        state.prune_inactive_intermediate_edit(7);
        assert!(state.last_intermediate_edit.contains_key(&7));

        state.pending.clear();
        state.prune_inactive_intermediate_edit(7);
        assert!(state.last_intermediate_edit.contains_key(&7));
        state
            .last_intermediate_edit
            .insert(7, Instant::now() - Duration::from_secs(5));
        state.prune_inactive_intermediate_edit(7);
        assert!(!state.last_intermediate_edit.contains_key(&7));
    }

    #[test]
    fn group_drafts_remain_throttled_when_the_queue_briefly_empties() {
        let (delivery, state, _receiver) = stream_delivery_fixture();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.mark_intermediate_edit_started(-7);
            state.prune_inactive_intermediate_edit(-7);
        }
        assert!(delivery.enqueue(stream_edit(-7, 80, "new draft")));
        assert!(delivery.enqueue(stream_edit(8, 81, "other chat")));
        let mut state = super::lock_unpoisoned(&state);
        let next = ready_edit(state.take_next()).must();
        assert_eq!(next.key.chat_id, 8);
        assert!(
            matches!(state.take_next(), super::TelegramStreamDeliveryDecision::Wait(wait)
            if wait > Duration::from_secs(3))
        );
        state
            .last_intermediate_edit
            .insert(-7, Instant::now() - Duration::from_secs(5));
        assert_eq!(ready_edit(state.take_next()).must().key.chat_id, -7);
        state.mark_intermediate_edit_started(8);
        assert!(!state.last_intermediate_edit.contains_key(&-7));
    }

    #[test]
    fn group_thinking_animation_leaves_capacity_for_replies() {
        let (delivery, state, _receiver) = stream_delivery_fixture();
        delivery.start_thinking(ChatId(-7), MessageId(80), "Pensando");
        let key = super::TelegramStreamKey {
            chat_id: -7,
            message_id: 80,
        };
        let mut state = super::lock_unpoisoned(&state);
        let animation = state.thinking.get_mut(&key).must();
        assert!(
            animation
                .next_frame_at
                .saturating_duration_since(Instant::now())
                > Duration::from_secs(3)
        );
        animation.next_frame_at = Instant::now();
        assert_eq!(ready_edit(state.take_next()).must().key, key);
        assert!(
            state
                .thinking
                .get(&key)
                .must()
                .next_frame_at
                .saturating_duration_since(Instant::now())
                > Duration::from_secs(3)
        );
    }

    #[test]
    fn final_edits_recover_transient_errors_without_replaying_the_update() {
        for failure in [
            Err(TransportFailureKind::Timeout),
            Err(TransportFailureKind::Connection),
            telegram_response(502, r#"{"ok":false,"description":"Bad Gateway"}"#),
        ] {
            let sink = TelegramActionSink::new(
                Transport::with(vec![
                    failure,
                    telegram_response(
                        400,
                        r#"{"ok":false,"error_code":400,"description":"Bad Request: message is not modified"}"#,
                    ),
                ]),
                "synthetic-token",
            );
            let state = Mutex::new(super::TelegramStreamDeliveryState::default());
            let key = super::TelegramStreamKey {
                chat_id: -7,
                message_id: 80,
            };
            let (sender, receiver) = mpsc::channel();
            super::deliver_telegram_stream_final(
                &sink,
                &state,
                super::PendingTelegramStreamEdit {
                    key,
                    action: final_edit(-7, 80, "final"),
                    final_response: Some(sender),
                },
            );
            assert!(matches!(
                receiver.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
            let pending = {
                let mut state = super::lock_unpoisoned(&state);
                state.final_retries.get_mut(&key).must().retry_at = Instant::now();
                ready_edit(state.take_next()).must()
            };
            super::deliver_telegram_stream_final(&sink, &state, pending);
            assert_eq!(receiver.recv_timeout(Duration::from_secs(1)), Ok(Ok(true)));
            assert_eq!(sink.transport.requests.borrow().len(), 2);
            assert!(
                sink.transport
                    .requests
                    .borrow()
                    .iter()
                    .all(|request| request.endpoint == "editMessageText")
            );
        }
    }

    #[test]
    fn rejected_final_edits_are_not_retried() {
        for response in [
            Err(TransportFailureKind::Request),
            telegram_response(
                400,
                r#"{"ok":false,"description":"Bad Request: message to edit not found"}"#,
            ),
        ] {
            let sink = TelegramActionSink::new(Transport::with(vec![response]), "synthetic-token");
            let state = Mutex::new(super::TelegramStreamDeliveryState::default());
            let key = super::TelegramStreamKey {
                chat_id: -7,
                message_id: 80,
            };
            let (sender, receiver) = mpsc::channel();
            super::deliver_telegram_stream_final(
                &sink,
                &state,
                super::PendingTelegramStreamEdit {
                    key,
                    action: final_edit(-7, 80, "final"),
                    final_response: Some(sender),
                },
            );
            assert_eq!(receiver.recv_timeout(Duration::from_secs(1)), Ok(Ok(false)));
            assert!(super::lock_unpoisoned(&state).final_retries.is_empty());
            assert_eq!(sink.transport.requests.borrow().len(), 1);
        }
    }

    #[test]
    fn telegram_stream_delivery_rejects_non_edit_actions_and_keeps_final_snapshots() {
        let (delivery, state, _receiver) = stream_delivery_fixture();
        assert_eq!(
            delivery.finalize(TelegramAction::SendMessage(SendMessage::new(
                ChatId(7),
                "not an edit",
            ))),
            Err(TelegramActionSinkError::Adapter(
                bot_adapters::telegram_actions::ActionError::InvalidAction,
            ))
        );
        assert!(
            !delivery.enqueue(TelegramAction::SendMessage(SendMessage::new(
                ChatId(7),
                "not an edit",
            )))
        );

        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let (final_sender, _final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.order.push_back(key);
            state.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: TelegramAction::EditMessage {
                        chat_id: ChatId(7),
                        message_id: MessageId(80),
                        text: "final".to_owned(),
                        reply_markup: None,
                    },
                    final_response: Some(final_sender),
                },
            );
        }
        assert!(delivery.enqueue(stream_edit(7, 80, "late draft")));
        let state = super::lock_unpoisoned(&state);
        assert!(matches!(
            state.pending.get(&key).map(|pending| &pending.action),
            Some(TelegramAction::EditMessage { text, .. }) if text == "final"
        ));
    }

    #[test]
    fn telegram_stream_delivery_finalize_waits_for_the_worker_and_supersedes_old_finals() {
        let (delivery, state, wake_receiver) = stream_delivery_fixture();
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let (old_sender, old_receiver) = mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.order.push_back(key);
            state.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "old draft"),
                    final_response: Some(old_sender),
                },
            );
        }

        let final_delivery = delivery.clone();
        let finalize = thread::spawn(move || {
            final_delivery.finalize(TelegramAction::EditMessage {
                chat_id: ChatId(7),
                message_id: MessageId(80),
                text: "final".to_owned(),
                reply_markup: None,
            })
        });
        assert!(wake_receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        let pending = ready_edit(super::lock_unpoisoned(&state).take_next()).must();
        assert_eq!(pending.key, key);
        assert!(matches!(
            &pending.action,
            TelegramAction::EditMessage { text, .. } if text == "final"
        ));
        assert!(
            pending
                .final_response
                .is_some_and(|response| response.send(Ok(true)).is_ok())
        );
        assert_eq!(
            old_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(false))
        );
        assert_eq!(finalize.join().ok(), Some(Ok(true)));
    }

    #[test]
    fn telegram_stream_delivery_cancel_and_disconnect_clear_pending_edits() {
        let (delivery, state, receiver) = stream_delivery_fixture();
        drop(receiver);
        assert!(!delivery.enqueue(stream_edit(7, 80, "disconnected")));
        assert!(super::lock_unpoisoned(&state).pending.is_empty());

        let (delivery, state, _receiver) = stream_delivery_fixture();
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let (final_sender, final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.order.push_back(key);
            state.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "cancelled"),
                    final_response: Some(final_sender),
                },
            );
        }
        delivery.cancel(ChatId(7), MessageId(80));
        assert!(super::lock_unpoisoned(&state).pending.is_empty());
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(false))
        );
    }

    #[test]
    fn telegram_stream_delivery_waits_when_all_pending_chats_are_rate_limited() {
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(7, 80, "limited"),
                    final_response: None,
                },
            )]),
            order: std::collections::VecDeque::from([key]),
            last_intermediate_edit: std::collections::HashMap::from([(7, Instant::now())]),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        };
        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Wait(wait) if wait > Duration::ZERO
        ));
        assert!(ready_edit(state.take_next()).is_none());
        assert!(state.pending.contains_key(&key));
    }

    #[test]
    fn telegram_stream_delivery_worker_prioritizes_final_and_does_not_retry_drafts() {
        let (completed, completed_receiver) = mpsc::channel();
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![
                Err(TransportFailureKind::Request),
                Ok(HttpResponse {
                    status_code: 200,
                    body: r#"{"ok":true,"result":true}"#.to_owned(),
                }),
            ])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let requests = Arc::clone(&transport.requests);
        let intermediate_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let (final_sender, final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([
                (
                    intermediate_key,
                    super::PendingTelegramStreamEdit {
                        key: intermediate_key,
                        action: stream_edit(7, 80, "draft"),
                        final_response: None,
                    },
                ),
                (
                    final_key,
                    super::PendingTelegramStreamEdit {
                        key: final_key,
                        action: TelegramAction::EditMessage {
                            chat_id: ChatId(8),
                            message_id: MessageId(81),
                            text: "final".to_owned(),
                            reply_markup: None,
                        },
                        final_response: Some(final_sender),
                    },
                ),
            ]),
            order: std::collections::VecDeque::from([intermediate_key, final_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        assert!(wake.send(()).is_ok());
        assert!(
            completed_receiver
                .recv_timeout(Duration::from_secs(1))
                .is_ok()
        );
        assert!(
            completed_receiver
                .recv_timeout(Duration::from_secs(1))
                .is_ok()
        );
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(true))
        );
        let requests = requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let texts = requests
            .iter()
            .filter_map(|request| {
                request
                    .json_payload
                    .as_ref()
                    .and_then(|payload| payload.get("text"))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .collect::<Vec<_>>();
        assert_eq!(texts, ["final", "draft"]);

        drop(wake);
        assert!(worker.join().is_ok());
    }

    #[test]
    fn telegram_stream_delivery_worker_animates_thinking_without_provider_events() {
        let (completed, completed_receiver) = mpsc::channel();
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![Ok(HttpResponse {
                status_code: 200,
                body: r#"{"ok":true,"result":true}"#.to_owned(),
            })])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let requests = Arc::clone(&transport.requests);
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::from([(
                key,
                super::TelegramStreamThinkingAnimation {
                    text: "Pensando".to_owned(),
                    frame: 1,
                    next_frame_at: Instant::now(),
                },
            )]),
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        assert!(wake.send(()).is_ok());
        assert!(
            completed_receiver
                .recv_timeout(Duration::from_secs(1))
                .is_ok()
        );
        let requests = requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(matches!(
            requests.first().and_then(|request| request.json_payload.as_ref()),
            Some(payload) if payload.get("text").and_then(serde_json::Value::as_str)
                == Some("Pensando..")
        ));

        drop(wake);
        assert!(worker.join().is_ok());
    }

    #[test]
    fn telegram_stream_delivery_worker_pauses_rate_limited_chats_and_still_delivers_finals() {
        let (completed, completed_receiver) = mpsc::channel();
        // Responses pop from the end: rate limit, rejected edit, then the final.
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![
                telegram_response(200, r#"{"ok":true,"result":true}"#),
                telegram_response(
                    400,
                    r#"{"ok":false,"error_code":400,"description":"Bad Request: message is not modified"}"#,
                ),
                telegram_response(
                    429,
                    &format!(
                        r#"{{"ok":false,"error_code":429,"description":"Too Many Requests","parameters":{{"retry_after":{}}}}}"#,
                        u64::MAX
                    ),
                ),
            ])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let limited_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let rejected_key = super::TelegramStreamKey {
            chat_id: 9,
            message_id: 90,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 81,
        };
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([
                (
                    limited_key,
                    super::PendingTelegramStreamEdit {
                        key: limited_key,
                        action: stream_edit(7, 80, "draft"),
                        final_response: None,
                    },
                ),
                (
                    rejected_key,
                    super::PendingTelegramStreamEdit {
                        key: rejected_key,
                        action: stream_edit(9, 90, "same"),
                        final_response: None,
                    },
                ),
            ]),
            order: std::collections::VecDeque::from([limited_key, rejected_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        assert!(wake.send(()).is_ok());
        for _ in 0..2 {
            assert!(
                completed_receiver
                    .recv_timeout(Duration::from_secs(1))
                    .is_ok()
            );
        }
        let (final_sender, final_receiver) = mpsc::channel();
        {
            let mut state = super::lock_unpoisoned(&state);
            state.order.push_back(final_key);
            state.pending.insert(
                final_key,
                super::PendingTelegramStreamEdit {
                    key: final_key,
                    action: stream_edit(7, 81, "final"),
                    final_response: Some(final_sender),
                },
            );
        }
        assert!(wake.send(()).is_ok());
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(true))
        );
        let pause = super::lock_unpoisoned(&state)
            .rate_limited_until
            .get(&7)
            .map(|until| until.saturating_duration_since(Instant::now()));
        assert!(matches!(
            pause,
            Some(pause) if pause > Duration::from_secs(290)
                && pause <= super::TELEGRAM_STREAM_MAX_RATE_LIMIT_PAUSE
        ));

        drop(wake);
        assert!(worker.join().is_ok());
    }

    #[test]
    fn telegram_stream_delivery_worker_releases_waiting_final_senders_on_shutdown() {
        let (completed, _completed_receiver) = mpsc::channel();
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(Vec::new())),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let (final_sender, final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([(
                final_key,
                super::PendingTelegramStreamEdit {
                    key: final_key,
                    action: TelegramAction::EditMessage {
                        chat_id: ChatId(8),
                        message_id: MessageId(81),
                        text: "final".to_owned(),
                        reply_markup: None,
                    },
                    final_response: Some(final_sender),
                },
            )]),
            order: std::collections::VecDeque::from([final_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        drop(wake);
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Request
            )))
        );
        assert!(worker.join().is_ok());
    }

    struct ShardTransport {
        gate: Option<Mutex<mpsc::Receiver<()>>>,
        texts: Arc<Mutex<Vec<String>>>,
    }

    impl TelegramTransport for ShardTransport {
        fn send(&self, request: &TelegramRequest) -> Result<HttpResponse, TransportFailureKind> {
            if let Some(gate) = &self.gate
                && let Ok(gate) = gate.lock()
            {
                let _ = gate.recv_timeout(Duration::from_secs(5));
            }
            let text = request
                .json_payload
                .as_ref()
                .and_then(|payload| payload.get("text"))
                .and_then(serde_json::Value::as_str);
            super::lock_unpoisoned(&self.texts).extend(text.map(str::to_owned));
            telegram_response(200, r#"{"ok":true,"result":true}"#)
        }
    }

    fn final_edit(chat_id: i64, message_id: i64, text: &str) -> TelegramAction {
        TelegramAction::EditMessage {
            chat_id: ChatId(chat_id),
            message_id: MessageId(message_id),
            text: text.to_owned(),
            reply_markup: None,
        }
    }

    #[test]
    fn telegram_stream_delivery_shards_chats_so_a_blocked_chat_does_not_delay_others() {
        let (release, gate) = mpsc::channel();
        let blocked_texts = Arc::new(Mutex::new(Vec::new()));
        let free_texts = Arc::new(Mutex::new(Vec::new()));
        let delivery = super::TelegramStreamDelivery::new(
            vec![
                ShardTransport {
                    gate: Some(Mutex::new(gate)),
                    texts: Arc::clone(&blocked_texts),
                },
                ShardTransport {
                    gate: None,
                    texts: Arc::clone(&free_texts),
                },
            ],
            "synthetic-token",
            &TelegramDeliveryCoordinator::default(),
        );
        // A chat always lands on the same worker, which keeps its edits in order.
        let first = delivery.shard(2).map(std::ptr::from_ref);
        assert_eq!(first, delivery.shard(2).map(std::ptr::from_ref));
        assert_eq!(first, delivery.shard(-4).map(std::ptr::from_ref));
        assert_eq!(
            delivery.shard(-1).map(std::ptr::from_ref),
            delivery.shard(3).map(std::ptr::from_ref)
        );
        assert_ne!(first, delivery.shard(3).map(std::ptr::from_ref));

        let blocked_delivery = delivery.clone();
        let blocked = thread::spawn(move || blocked_delivery.finalize(final_edit(2, 20, "slow")));
        thread::sleep(Duration::from_millis(50));

        let started = Instant::now();
        delivery.start_thinking(ChatId(3), MessageId(30), "Pensando");
        delivery.stop_thinking(ChatId(3), MessageId(30));
        assert_eq!(delivery.finalize(final_edit(3, 30, "fast")), Ok(true));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(*super::lock_unpoisoned(&free_texts), ["fast"]);
        assert!(super::lock_unpoisoned(&blocked_texts).is_empty());

        assert!(delivery.enqueue(stream_edit(3, 31, "draft")));
        delivery.cancel(ChatId(3), MessageId(31));
        assert!(release.send(()).is_ok());
        assert_eq!(blocked.join().ok(), Some(Ok(true)));
        assert_eq!(*super::lock_unpoisoned(&blocked_texts), ["slow"]);

        let empty = super::TelegramStreamDelivery::new(
            Vec::<ShardTransport>::new(),
            "synthetic-token",
            &TelegramDeliveryCoordinator::default(),
        );
        assert!(!empty.enqueue(stream_edit(3, 30, "draft")));
        assert_eq!(
            empty.finalize(final_edit(3, 30, "final")),
            Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Request
            ))
        );
        empty.start_thinking(ChatId(3), MessageId(30), "Pensando");
        empty.stop_thinking(ChatId(3), MessageId(30));
        empty.cancel(ChatId(3), MessageId(30));
    }

    #[test]
    fn telegram_stream_delivery_worker_retries_rate_limited_finals_without_blocking_the_shard() {
        let (completed, _completed_receiver) = mpsc::channel();
        // Responses pop from the end: chat 7 is rate limited, chat 8 goes
        // through, then chat 7's retry succeeds once retry_after has passed.
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![
                telegram_response(200, r#"{"ok":true,"result":true}"#),
                telegram_response(200, r#"{"ok":true,"result":true}"#),
                telegram_response(
                    429,
                    r#"{"ok":false,"error_code":429,"description":"Too Many Requests","parameters":{"retry_after":1}}"#,
                ),
            ])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let requests = Arc::clone(&transport.requests);
        let limited_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let free_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let (limited_sender, limited_receiver) = mpsc::channel();
        let (free_sender, free_receiver) = mpsc::channel();
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([
                (
                    limited_key,
                    super::PendingTelegramStreamEdit {
                        key: limited_key,
                        action: final_edit(7, 80, "limited"),
                        final_response: Some(limited_sender),
                    },
                ),
                (
                    free_key,
                    super::PendingTelegramStreamEdit {
                        key: free_key,
                        action: final_edit(8, 81, "free"),
                        final_response: Some(free_sender),
                    },
                ),
            ]),
            order: std::collections::VecDeque::from([limited_key, free_key]),
            ..super::TelegramStreamDeliveryState::default()
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        let started = Instant::now();
        assert!(wake.send(()).is_ok());
        assert_eq!(
            free_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(true))
        );
        assert!(started.elapsed() < Duration::from_millis(900));
        assert_eq!(
            limited_receiver.recv_timeout(Duration::from_secs(3)),
            Ok(Ok(true))
        );
        assert!(started.elapsed() >= Duration::from_millis(900));
        let texts = super::lock_unpoisoned(&requests)
            .iter()
            .filter_map(|request| {
                request
                    .json_payload
                    .as_ref()
                    .and_then(|payload| payload.get("text"))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .collect::<Vec<_>>();
        assert_eq!(texts, ["limited", "free", "limited"]);
        assert!(super::lock_unpoisoned(&state).final_retries.is_empty());

        drop(wake);
        assert!(worker.join().is_ok());
    }

    #[test]
    fn telegram_stream_delivery_gives_up_on_a_final_after_the_last_rate_limited_attempt() {
        let (completed, _completed_receiver) = mpsc::channel();
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![telegram_response(
                429,
                r#"{"ok":false,"error_code":429,"description":"Too Many Requests"}"#,
            )])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let (final_sender, final_receiver) = mpsc::channel();
        let state = Mutex::new(super::TelegramStreamDeliveryState {
            final_retries: std::collections::HashMap::from([(
                key,
                super::TelegramStreamFinalRetry {
                    attempts: super::TELEGRAM_ACTION_MAX_ATTEMPTS - 1,
                    retry_at: Instant::now(),
                },
            )]),
            ..super::TelegramStreamDeliveryState::default()
        });
        let sink = TelegramActionSink::new(transport, "synthetic-token");
        super::deliver_telegram_stream_final(
            &sink,
            &state,
            super::PendingTelegramStreamEdit {
                key,
                action: final_edit(7, 80, "final"),
                final_response: Some(final_sender),
            },
        );
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(false))
        );
        let state = super::lock_unpoisoned(&state);
        assert!(state.final_retries.is_empty() && state.pending.is_empty());
    }

    #[test]
    fn telegram_stream_delivery_parks_retried_finals_and_lets_newer_ones_win() {
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let other_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let mut state = super::TelegramStreamDeliveryState::default();
        state.order.push_back(key);
        state.pending.insert(
            key,
            super::PendingTelegramStreamEdit {
                key,
                action: stream_edit(7, 80, "late draft"),
                final_response: None,
            },
        );
        let (retried_sender, retried_receiver) = mpsc::channel();
        state.retry_final(
            super::PendingTelegramStreamEdit {
                key,
                action: final_edit(7, 80, "retried"),
                final_response: Some(retried_sender),
            },
            1,
            Duration::from_secs(20),
        );
        // The parked final replaced the stale draft and keeps a single slot.
        assert_eq!(state.order.len(), 1);
        assert!(state.has_final(key));
        state.order.push_back(other_key);
        state.pending.insert(
            other_key,
            super::PendingTelegramStreamEdit {
                key: other_key,
                action: stream_edit(8, 81, "other chat"),
                final_response: None,
            },
        );
        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Ready(pending) if pending.key == other_key
        ));
        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Wait(wait)
                if wait > Duration::from_secs(19) && wait <= Duration::from_secs(20)
        ));
        assert!(state.pending.contains_key(&key));

        let (older_sender, older_receiver) = mpsc::channel();
        state.retry_final(
            super::PendingTelegramStreamEdit {
                key,
                action: final_edit(7, 80, "older"),
                final_response: Some(older_sender),
            },
            1,
            Duration::from_secs(1),
        );
        assert_eq!(
            older_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(false))
        );
        assert!(matches!(
            state.pending.get(&key).map(|pending| &pending.action),
            Some(TelegramAction::EditMessage { text, .. }) if text == "retried"
        ));

        let (delivery, shared, _receiver) = stream_delivery_fixture();
        *super::lock_unpoisoned(&shared) = state;
        delivery.cancel(ChatId(7), MessageId(80));
        assert_eq!(
            retried_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Ok(false))
        );
        let shared = super::lock_unpoisoned(&shared);
        assert!(shared.final_retries.is_empty() && shared.pending.is_empty());
    }

    #[test]
    fn payment_sink_rejects_values_that_cannot_fit_the_persistent_schema() {
        let mut repository = BillingRepository::new("postgresql://unused");
        let base = StarPaymentRecord {
            charge_id: "charge-1".to_owned(),
            user_id: 42,
            pack_id: "p50".to_owned(),
            xtr_amount: i64::from(i32::MAX) + 1,
            credits_awarded: 5_000,
            payload: "topup:p50:42:en".to_owned(),
        };
        assert_eq!(
            repository.record(&base),
            Err("Stars amount exceeds the PostgreSQL integer range".to_owned())
        );
        assert_eq!(
            repository.record(&StarPaymentRecord {
                xtr_amount: 25,
                credits_awarded: i64::from(i32::MAX) + 1,
                ..base
            }),
            Err("credit amount exceeds the PostgreSQL integer range".to_owned())
        );
    }

    #[test]
    fn transfer_sink_rejects_values_that_cannot_fit_the_persistent_schema() {
        let mut repository = BillingRepository::new("postgresql://unused");
        assert_eq!(
            repository.transfer(42, -202, i64::from(i32::MAX) + 1, &fresh_op(),),
            Err("credit transfer amount exceeds the persistent range".to_owned())
        );
        assert_eq!(
            repository.transfer_to_user(42, 43, i64::from(i32::MAX) + 1, &fresh_op()),
            Err("credit transfer amount exceeds the persistent range".to_owned())
        );
    }

    #[test]
    fn charge_history_page_groups_rows_and_preserves_bidirectional_cursors() {
        let row = |id: i64, cursor: i64, group: &str| ChargeHistoryRow {
            id,
            event_type: "ai_settlement_result".to_owned(),
            actor_user_id: Some(42),
            user_id: Some(42),
            chat_id: Some(-202),
            amount: -1,
            metadata: serde_json::json!({"charged_credit_units_total":1}),
            created_at: "2026-08-26 17:00:00+00".to_owned(),
            group_key: group.to_owned(),
            group_cursor: cursor,
            group_created_at: "2026-08-26 17:00:00+00".to_owned(),
        };
        let older = build_charge_history_page(
            vec![row(30, 29, "a"), row(29, 29, "a"), row(28, 28, "b")],
            1,
            None,
            "older",
        );
        assert_eq!(older.groups.len(), 1);
        assert_eq!(older.groups[0].entries.len(), 2);
        assert!(!older.has_newer);
        assert!(older.has_older);
        assert_eq!(older.newer_cursor, Some(29));
        assert_eq!(older.older_cursor, Some(29));

        let newer = build_charge_history_page(
            vec![row(28, 28, "b"), row(30, 29, "a")],
            2,
            Some(27),
            "newer",
        );
        assert_eq!(
            newer
                .groups
                .iter()
                .map(|group| group.cursor_id)
                .collect::<Vec<_>>(),
            [29, 28]
        );
        assert!(!newer.has_newer);
        assert!(newer.has_older);
    }

    #[test]
    fn action_sink_preserves_api_and_transport_failures() {
        let mut sink = TelegramActionSink::new(
            transport(400, r#"{"ok":false,"description":"synthetic rejection"}"#),
            "token",
        );
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Err(TelegramActionSinkError::Failed {
                status_code: Some(400),
                description: "synthetic rejection".to_owned()
            })
        );

        let transport = Transport::with(vec![Err(TransportFailureKind::Timeout)]);
        // A timeout might have been delivered, so it is not sent again.
        let mut sink = TelegramActionSink::new(transport, "token");
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Timeout
            ))
        );
        assert_eq!(sink.transport.requests.borrow().len(), 1);
    }

    #[test]
    fn action_sink_resends_after_a_failed_connect_with_growing_waits() {
        let waits = Arc::new(Mutex::new(Vec::new()));
        let recorder = |waits: &Arc<Mutex<Vec<Duration>>>| {
            let waits = waits.clone();
            move |duration| {
                super::lock_unpoisoned(&waits).push(duration);
            }
        };
        let transport = Transport::with(vec![
            Err(TransportFailureKind::Connection),
            telegram_response(200, r#"{"ok":true,"result":{"message_id":9}}"#),
        ]);
        let mut sink = TelegramActionSink::new(transport, "token").with_wait(recorder(&waits));
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Ok(ActionReceipt {
                message_id: Some(bot_core::telegram_input::MessageId(9))
            })
        );
        assert_eq!(sink.transport.requests.borrow().len(), 2);

        let transport = Transport::with(vec![
            Err(TransportFailureKind::Connection),
            Err(TransportFailureKind::Connection),
            Err(TransportFailureKind::Connection),
            telegram_response(200, r#"{"ok":true,"result":{"message_id":9}}"#),
        ]);
        let mut sink = TelegramActionSink::new(transport, "token").with_wait(recorder(&waits));
        assert_eq!(
            sink.execute(TelegramAction::SendMessage(SendMessage::new(
                ChatId(1),
                "hello"
            ))),
            Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Connection
            ))
        );
        assert_eq!(sink.transport.requests.borrow().len(), 3);
        assert!(waits.lock().is_ok_and(|waits| {
            waits.as_slice()
                == [
                    Duration::from_secs(1),
                    Duration::from_secs(1),
                    Duration::from_secs(2),
                ]
        }));
    }

    #[test]
    fn only_rejected_requests_are_permanent_action_failures() {
        let sink = TelegramActionSink::new(Transport::with(Vec::new()), "token");
        let failed = |status_code| TelegramActionSinkError::Failed {
            status_code,
            description: "synthetic".to_owned(),
        };
        assert!(sink.is_permanent_failure(&failed(Some(400))));
        assert!(sink.is_permanent_failure(&failed(Some(403))));
        for retryable in [
            failed(Some(500)),
            failed(Some(401)),
            failed(None),
            TelegramActionSinkError::RateLimited {
                retry_after_seconds: Some(1),
            },
            TelegramActionSinkError::Transport(TransportFailureKind::Timeout),
        ] {
            assert!(!sink.is_permanent_failure(&retryable), "{retryable:?}");
        }
    }

    #[test]
    fn only_a_missing_admin_right_refuses_a_private_group_message() {
        let sink = TelegramActionSink::new(Transport::with(Vec::new()), "token");
        for (status_code, description, refused) in [
            (Some(400), "Bad Request: BOT_NOT_ADMIN", true),
            (Some(400), "Bad Request: can't parse entities", false),
            (Some(500), "BOT_NOT_ADMIN", false),
        ] {
            let error = TelegramActionSinkError::Failed {
                status_code,
                description: description.to_owned(),
            };
            assert_eq!(sink.is_private_message_refusal(&error), refused, "{error}");
        }
        let error = TelegramActionSinkError::Transport(TransportFailureKind::Timeout);
        assert!(!sink.is_private_message_refusal(&error));
    }

    #[test]
    fn optional_edit_reports_api_failure_for_new_message_fallback() {
        let mut sink = TelegramActionSink::new(
            transport(
                400,
                r#"{"ok":false,"description":"message cannot be edited"}"#,
            ),
            "token",
        );
        assert_eq!(
            sink.try_edit(TelegramAction::EditMessage {
                chat_id: ChatId(1),
                message_id: MessageId(2),
                text: "updated settings".to_owned(),
                reply_markup: None,
            }),
            Ok(false)
        );

        let mut sink = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":2}}"#),
            "token",
        );
        assert_eq!(
            sink.try_edit(TelegramAction::EditMessage {
                chat_id: ChatId(1),
                message_id: MessageId(2),
                text: "updated settings".to_owned(),
                reply_markup: None,
            }),
            Ok(true)
        );
    }

    #[test]
    fn optional_invoice_reports_delivery_success_for_callback_feedback() {
        let invoice = || TelegramAction::SendInvoice {
            chat_id: ChatId(1),
            title: "50.00 AI credit pack".to_owned(),
            description: "Add credits".to_owned(),
            payload: "topup:p50:42:en".to_owned(),
            currency: "XTR".to_owned(),
            prices: vec![LabeledPrice {
                label: "50.00 AI credits".to_owned(),
                amount: 25,
            }],
        };
        let mut failed = TelegramActionSink::new(
            transport(400, r#"{"ok":false,"description":"invoice rejected"}"#),
            "token",
        );
        assert_eq!(failed.try_invoice(invoice()), Ok(false));

        let mut delivered = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":3}}"#),
            "token",
        );
        assert_eq!(delivered.try_invoice(invoice()), Ok(true));
        let mut linked = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":"https://t.me/$synthetic"}"#),
            "token",
        );
        assert_eq!(
            linked.invoice_link(invoice()),
            Ok(Some("https://t.me/$synthetic".to_owned()))
        );
        let mut rejected = TelegramActionSink::new(transport(400, r#"{"ok":false}"#), "token");
        assert_eq!(rejected.invoice_link(invoice()), Ok(None));
    }

    #[test]
    fn optional_animation_video_and_photo_preserve_soft_delivery_failures() {
        let animation = || TelegramAction::SendAnimation {
            chat_id: ChatId(1),
            animation: "synthetic-animation".to_owned(),
            reply_to_message_id: Some(MessageId(2)),
            caption: None,
        };
        let video = || TelegramAction::SendVideo {
            chat_id: ChatId(1),
            video: Arc::from([1_u8, 2, 3]),
            reply_to_message_id: Some(MessageId(2)),
            caption: "synthetic video".to_owned(),
            reply_markup: None,
        };
        let photo = || TelegramAction::SendPhoto {
            chat_id: ChatId(1),
            photo: Arc::from([4_u8, 5, 6]),
            reply_to_message_id: Some(MessageId(2)),
            caption: "synthetic photo".to_owned(),
            parse_mode: None,
            reply_markup: None,
        };

        let mut animation_failed = TelegramActionSink::new(
            transport(400, r#"{"ok":false,"description":"animation rejected"}"#),
            "token",
        );
        assert_eq!(animation_failed.try_animation(animation()), Ok(false));
        let mut animation_sent = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":3}}"#),
            "token",
        );
        assert_eq!(animation_sent.try_animation(animation()), Ok(true));

        let mut video_failed = TelegramActionSink::new(
            transport(400, r#"{"ok":false,"description":"video rejected"}"#),
            "token",
        );
        assert_eq!(video_failed.try_video(video()), Ok(None));
        let mut video_sent = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":4}}"#),
            "token",
        );
        assert_eq!(
            video_sent.try_video(video()),
            Ok(Some(ActionReceipt {
                message_id: Some(MessageId(4))
            }))
        );

        let mut photo_failed = TelegramActionSink::new(
            transport(400, r#"{"ok":false,"description":"photo rejected"}"#),
            "token",
        );
        assert_eq!(photo_failed.try_photo(photo()), Ok(None));
        let mut photo_sent = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"message_id":5}}"#),
            "token",
        );
        assert_eq!(
            photo_sent.try_photo(photo()),
            Ok(Some(ActionReceipt {
                message_id: Some(MessageId(5))
            }))
        );
    }

    #[test]
    fn token_signal_dispatch_port_forwards_queries_rendering_and_state_storage() {
        struct TokenTransport;
        impl TokenSignalTransport for TokenTransport {
            fn get_json(
                &self,
                _url: &str,
                _query: &[(&str, String)],
            ) -> Result<TokenJsonResponse, String> {
                Ok(TokenJsonResponse {
                    status_code: 503,
                    body: String::new(),
                })
            }

            fn post_json(
                &self,
                _url: &str,
                _body: &serde_json::Value,
            ) -> Result<TokenJsonResponse, String> {
                Err("synthetic POST failure".to_owned())
            }
        }

        #[derive(Default)]
        struct TokenCache(std::collections::HashMap<String, String>);
        impl TokenSignalCache for TokenCache {
            type Error = &'static str;

            fn get(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
                Ok(self.0.get(key).cloned())
            }

            fn set(
                &mut self,
                key: &str,
                value: &str,
                _ttl_seconds: i64,
            ) -> Result<(), Self::Error> {
                self.0.insert(key.to_owned(), value.to_owned());
                Ok(())
            }
        }

        let address = TokenAddress {
            chain_id: "ethereum".to_owned(),
            network: "eth".to_owned(),
            tag: "ETH".to_owned(),
            address: "0x0000000000000000000000000000000000000001".to_owned(),
        };
        let mut adapter = TokenSignalAdapter::new(TokenTransport, TokenCache::default());
        let symbol =
            TokenSignalSource::load(&mut adapter, &SignalQuery::Symbol("SYNTHETIC".to_owned()));
        assert!(symbol.signal.is_none());
        assert!(!symbol.diagnostics.is_empty());
        let token = TokenSignalSource::load_token(&mut adapter, &address);
        assert!(token.signal.is_none());
        assert!(!token.diagnostics.is_empty());
        let candidates = TokenSignalSource::load_candidates(
            &mut adapter,
            &SignalQuery::Symbol("SYNTHETIC".to_owned()),
        );
        assert!(candidates.signals.is_empty());
        assert!(
            candidates
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("HTTP 503"))
        );

        // A cached Solana pair still loads when the on-chain supply lookup fails.
        let mint = TokenAddress {
            chain_id: "solana".to_owned(),
            network: "solana".to_owned(),
            tag: "SOL".to_owned(),
            address: "SynthMint111".to_owned(),
        };
        let mut solana = TokenSignalAdapter::new(
            TokenTransport,
            TokenCache(std::collections::HashMap::from([(
                "token_signal:pairs:solana:SynthMint111".to_owned(),
                r#"[{"chainId":"solana","baseToken":{"address":"SynthMint111","symbol":"SYN"}}]"#
                    .to_owned(),
            )])),
        );
        let loaded = TokenSignalSource::load_token(&mut solana, &mint);
        assert!(
            loaded
                .signal
                .is_some_and(|signal| signal.token == mint && signal.supply.is_none())
        );
        assert!(
            loaded
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("synthetic POST failure"))
        );

        let signal = TokenSignal {
            token: address.clone(),
            pair: TokenPair {
                base_token: PairToken {
                    symbol: "SYN".to_owned(),
                    ..PairToken::default()
                },
                ..TokenPair::default()
            },
            candles: Vec::new(),
            supply: None,
            token_image_url: None,
            socials: std::collections::BTreeMap::new(),
            pump: None,
        };
        assert!(
            TokenSignalSource::render_period_photo(&mut adapter, &signal, "24h", 1_800_000_000, -3)
                .is_err()
        );

        assert!(
            TokenSignalSource::render_period_photo(&mut adapter, &signal, "7d", 1_800_000_000, -3)
                .is_err()
        );
        assert_eq!(
            TokenSignalSource::period_candles(&mut adapter, &signal, "24h", 1_800_000_000),
            Ok(Vec::new())
        );

        let state = SignalState {
            chart_period: None,
            chat_id: "synthetic-chat".to_owned(),
            message_id: 2,
            source_message_id: 1,
            requester_id: "synthetic-user".to_owned(),
            chain_id: address.chain_id,
            network: address.network,
            tag: address.tag,
            address: address.address,
            last_refresh_at: None,
            alternatives: None,
        };
        assert_eq!(
            TokenSignalSource::load_state(&mut adapter, "missing"),
            Ok(None)
        );
        assert_eq!(
            TokenSignalSource::save_state(&mut adapter, "saved", &state),
            Ok(())
        );
        assert_eq!(
            TokenSignalSource::load_state(&mut adapter, "saved"),
            Ok(Some(state))
        );
        assert_eq!(
            TokenSignalSource::clear_state(&mut adapter, "saved"),
            Ok(())
        );
        assert_eq!(
            TokenSignalSource::load_state(&mut adapter, "saved"),
            Ok(None)
        );
    }

    #[test]
    fn command_publication_tries_every_menu_and_reports_the_first_failure() {
        #[derive(Default)]
        struct Flaky(usize);

        impl ActionSink for Flaky {
            type Error = usize;

            fn execute(&mut self, _action: TelegramAction) -> Result<ActionReceipt, Self::Error> {
                self.0 += 1;
                if self.0 <= 2 {
                    Err(self.0)
                } else {
                    Ok(ActionReceipt { message_id: None })
                }
            }
        }

        let mut flaky = Flaky::default();
        assert_eq!(publish_telegram_commands(&mut flaky), Err(1));
        assert_eq!(flaky.0, 5);
    }

    #[test]
    fn command_publication_executes_default_spanish_and_english_in_order() {
        #[derive(Default)]
        struct Published(Vec<TelegramAction>);

        impl ActionSink for Published {
            type Error = std::convert::Infallible;

            fn execute(&mut self, action: TelegramAction) -> Result<ActionReceipt, Self::Error> {
                self.0.push(action);
                Ok(ActionReceipt { message_id: None })
            }
        }

        let mut published = Published::default();
        assert_eq!(publish_telegram_commands(&mut published), Ok(()));
        assert_eq!(
            published.0,
            bot_core::telegram_commands::command_publication_actions()
        );
        assert!(matches!(
            published.0.as_slice(),
            [
                TelegramAction::SetCommands { language_code: None, .. },
                TelegramAction::SetCommands { language_code: Some(spanish), .. },
                TelegramAction::SetCommands { language_code: Some(english), .. },
                TelegramAction::SetCommands {
                    language_code: None,
                    scope: bot_core::telegram_actions::CommandScope::AllGroupChats,
                    ..
                },
                TelegramAction::SetCommands {
                    language_code: Some(group_english),
                    scope: bot_core::telegram_actions::CommandScope::AllGroupChats,
                    ..
                },
            ] if spanish == "es" && english == "en" && group_english == "en"
        ));
    }

    #[test]
    fn system_runtime_values_preserve_instance_and_current_epoch_seconds() {
        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs());
        let mut values = SystemRuntimeValues::new(Some("synthetic".to_owned()));
        let actual = values.unix_timestamp();
        let after = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs());
        assert!(actual >= before as i64);
        assert!(actual <= after as i64);
        assert!((before as i64..=after as i64).contains(&super::current_unix_timestamp()));
        assert_eq!(values.instance_name(), Some("synthetic"));
    }

    #[test]
    fn telegram_action_chat_identity_excludes_callback_only_actions() {
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::SendDocument {
                chat_id: ChatId(41),
                document: Arc::from(b"synthetic transcript".as_slice()),
                file_name: "transcript.txt".to_owned(),
                reply_to_message_id: None,
                caption: "synthetic transcript".to_owned(),
            }),
            Some(41)
        );
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::SendTyping {
                chat_id: ChatId(42),
            }),
            Some(42)
        );
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::SendMedia {
                chat_id: ChatId(44),
                kind: bot_core::media_reply::MediaKind::Video,
                file: Arc::from(b"synthetic video".as_slice()),
                file_name: "clip.mp4".to_owned(),
                content_type: "video/mp4".to_owned(),
                reply_to_message_id: None,
                caption: String::new(),
            }),
            Some(44)
        );
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::EditMessagePhoto {
                chat_id: ChatId(43),
                message_id: MessageId(5),
                photo: Arc::from(b"synthetic chart".as_slice()),
                caption: "synthetic caption".to_owned(),
                parse_mode: None,
                reply_markup: None,
            }),
            Some(43)
        );
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::EditMessageReplyMarkup {
                chat_id: ChatId(44),
                message_id: MessageId(6),
                reply_markup: None,
            }),
            Some(44)
        );
        assert_eq!(
            super::telegram_action_chat_id(&TelegramAction::AnswerCallback {
                callback_id: "synthetic-callback".to_owned(),
                text: None,
                show_alert: false,
            }),
            None
        );
    }

    #[test]
    fn system_random_source_samples_choices_and_arbitrary_precision_ranges() {
        let mut random = SystemRandomSource;
        for _ in 0..32 {
            let index = random.choice_index(3);
            assert!(index.is_ok_and(|value| value < 3));
        }
        assert_eq!(random.choice_index(0), Err(SystemRandomError::EmptyRange));

        let start = BigInt::parse_bytes(b"100000000000000000000", 10).must();
        let end = BigInt::parse_bytes(b"100000000000000000002", 10).must();
        for _ in 0..32 {
            let sampled = random.inclusive_integer(&start, &end);
            assert!(sampled.is_ok_and(|value| value >= start && value <= end));
        }
        assert_eq!(
            random.inclusive_integer(&BigInt::from(2_u8), &BigInt::from(1_u8)),
            Err(SystemRandomError::EmptyRange)
        );
    }

    #[test]
    fn group_authorizer_uses_cached_compatible_boolean_without_telegram() {
        let listener = TcpListener::bind(("127.0.0.1", 0));
        assert!(listener.is_ok());
        let Ok(listener) = listener else { return };
        let port = listener.local_addr().map(|address| address.port());
        assert!(port.is_ok());
        let Ok(port) = port else { return };
        let server = thread::spawn(move || {
            let accepted = listener.accept();
            assert!(accepted.is_ok());
            let Ok((stream, _)) = accepted else { return };
            let mut reader = BufReader::new(stream);
            assert_eq!(
                read_command(&mut reader).ok(),
                Some(vec!["GET".to_owned(), "chat_admin:-42:7".to_owned()])
            );
            assert!(reader.get_mut().write_all(b"$4\r\ntrue\r\n").is_ok());
        });
        let transport = Transport::with(Vec::new());
        let mut authorizer = TelegramGroupAuthorizer::new(
            transport,
            "token",
            &RedisEndpoint {
                host: "127.0.0.1".to_owned(),
                port,
                password: None,
            },
        );
        let decision = authorizer.authorize("-42", "7");
        assert!(decision.is_admin);
        assert!(decision.diagnostics.is_empty());
        assert!(authorizer.transport.requests.borrow().is_empty());
        assert!(server.join().is_ok());
    }

    #[test]
    fn group_authorizer_queries_telegram_on_cache_miss_and_caches_result() {
        let listener = TcpListener::bind(("127.0.0.1", 0));
        assert!(listener.is_ok());
        let Ok(listener) = listener else { return };
        let port = listener.local_addr().map(|address| address.port());
        assert!(port.is_ok());
        let Ok(port) = port else { return };
        let server = thread::spawn(move || {
            let accepted = listener.accept();
            assert!(accepted.is_ok());
            let Ok((stream, _)) = accepted else { return };
            let mut reader = BufReader::new(stream);
            assert_eq!(
                read_command(&mut reader)
                    .ok()
                    .and_then(|command| command.first().cloned()),
                Some("GET".to_owned())
            );
            assert!(reader.get_mut().write_all(b"$-1\r\n").is_ok());

            let accepted = listener.accept();
            assert!(accepted.is_ok());
            let Ok((stream, _)) = accepted else { return };
            let mut reader = BufReader::new(stream);
            let command = read_command(&mut reader);
            assert!(command.is_ok());
            let Ok(command) = command else { return };
            assert_eq!(command.first().map(String::as_str), Some("SETEX"));
            assert_eq!(command.get(1).map(String::as_str), Some("chat_admin:-42:7"));
            assert_eq!(command.get(2).map(String::as_str), Some("300"));
            assert_eq!(
                command.get(3).map(String::as_str),
                Some(r#"{"is_admin":true}"#)
            );
            assert!(reader.get_mut().write_all(b"+OK\r\n").is_ok());
        });
        let transport = transport(200, r#"{"ok":true,"result":{"status":"administrator"}}"#);
        let mut authorizer = TelegramGroupAuthorizer::new(
            transport,
            "token",
            &RedisEndpoint {
                host: "127.0.0.1".to_owned(),
                port,
                password: None,
            },
        );
        let decision = authorizer.authorize("-42", "7");
        assert!(decision.is_admin);
        assert!(decision.diagnostics.is_empty());
        assert_eq!(authorizer.transport.requests.borrow().len(), 1);
        assert!(server.join().is_ok());
    }

    #[test]
    fn redis_command_state_writes_history_member_and_metadata_contracts()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(
            move || -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                let (stream, _) = listener.accept()?;
                let mut reader = BufReader::new(stream);
                assert_eq!(
                    read_command(&mut reader)?.first().map(String::as_str),
                    Some("FT.CREATE")
                );
                reader.get_mut().write_all(b"-Index already exists\r\n")?;

                let command = read_command(&mut reader)?;
                assert_eq!(command.first().map(String::as_str), Some("EVAL"));
                assert!(command.iter().any(|value| value == "chat_history:-42"));
                reader.get_mut().write_all(b":1\r\n")?;

                assert_eq!(read_command(&mut reader)?, ["MULTI"]);
                reader.get_mut().write_all(b"+OK\r\n")?;
                assert_eq!(
                    read_command(&mut reader)?.first().map(String::as_str),
                    Some("HSET")
                );
                reader.get_mut().write_all(b"+QUEUED\r\n")?;
                assert_eq!(
                    read_command(&mut reader)?.first().map(String::as_str),
                    Some("EXPIRE")
                );
                reader.get_mut().write_all(b"+QUEUED\r\n")?;
                assert_eq!(read_command(&mut reader)?, ["EXEC"]);
                reader.get_mut().write_all(b"*2\r\n:1\r\n:1\r\n")?;

                let command = read_command(&mut reader)?;
                assert_eq!(command.first().map(String::as_str), Some("EVAL"));
                assert!(command.iter().any(|value| value == "bot_99"));
                reader.get_mut().write_all(b":1\r\n")?;

                let command = read_command(&mut reader)?;
                assert_eq!(command.first().map(String::as_str), Some("SETEX"));
                assert_eq!(
                    command.get(1).map(String::as_str),
                    Some("bot_message_meta:-42:99")
                );
                reader.get_mut().write_all(b"+OK\r\n")?;
                Ok(())
            },
        );

        let mut state = RedisCommandState::new(&RedisEndpoint {
            host: "127.0.0.1".to_owned(),
            port,
            password: None,
        })?;
        let incoming = prepare_incoming_command_state(IncomingCommandState {
            chat_id: ChatId(-42),
            message_id: MessageId(7),
            user_id: UserId(88),
            first_name: Some("Synthetic"),
            username: Some("tester"),
            is_bot: false,
            text: "/time",
            is_group: true,
            timestamp: 1_672_531_200,
        })?;
        state.record_incoming(&incoming)?;
        let outgoing = prepare_outgoing_command_state(OutgoingCommandState {
            chat_id: ChatId(-42),
            incoming_message_id: MessageId(7),
            sent_message_id: Some(MessageId(99)),
            text: "1672531200",
            command: "/time",
            timestamp: 1_672_531_200,
        })?;
        state.record_outgoing(&outgoing)?;

        server.join().must()?;
        Ok(())
    }

    #[test]
    fn rulo_source_keeps_exchange_failures_nonfatal_and_primary_failures_explicit() {
        let transport = CriptoTransport {
            results: Mutex::new(vec![
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: r#"{"oficial":{"price":1440},"blue":{"bid":1430}}"#.to_owned(),
                }),
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: "bad".to_owned(),
                }),
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: r#"{"buenbit":{"totalBid":1458.44}}"#.to_owned(),
                }),
            ]),
            requests: Mutex::new(Vec::new()),
        };
        let mut source = CriptoYaRuloSource {
            transport,
            cache: WeatherCacheStub,
        };
        let load = source.rulo_input().must();
        assert_eq!(load.input.official, Some(1440.0));
        assert!(load.input.usd_to_usdt.is_empty());
        assert_eq!(load.input.usdt_to_ars[0].exchange, "buenbit");
        assert_eq!(load.diagnostics.len(), 1);
        assert!(load.diagnostics[0].contains("USDT/USD"));
        assert_eq!(
            source
                .transport
                .requests
                .lock()
                .map(|requests| requests.len())
                .ok(),
            Some(3)
        );

        let transport = CriptoTransport {
            results: Mutex::new(vec![Ok(CriptoYaHttpResponse {
                status_code: 503,
                body: String::new(),
            })]),
            requests: Mutex::new(Vec::new()),
        };
        let mut source = CriptoYaRuloSource {
            transport,
            cache: WeatherCacheStub,
        };
        assert!(
            source
                .rulo_input()
                .is_err_and(|error| error.contains("HTTP 503"))
        );
    }

    #[test]
    fn concrete_runtime_composes_without_contacting_external_services() {
        let endpoint = RedisEndpoint {
            host: "127.0.0.1".to_owned(),
            port: 1,
            password: None,
        };
        let result = build_native_runtime(NativeRuntimeOptions {
            token: "synthetic-token",
            database_url: "postgresql://synthetic.invalid/database",
            bot_name: "@synthetic_bot",
            instance_name: Some("synthetic-instance".to_owned()),
            redis_endpoint: &endpoint,
            long_poll_timeout: Duration::from_secs(30),
            admin_user_id: Some(99),
            coinmarketcap_key: None,
            giphy_api_key: None,
            openrouter_api_key: None,
            openrouter_base_url: None,
            openrouter_pricing: None,
            venice: None,
            firecrawl_api_key: None,
            supadata_api_key: None,
            apify_api_key: None,
            opennode: None,
            system_prompt: None,
            trigger_words: None,
            active_operations: ActiveOperationRegistry::default(),
            telegram_delivery: TelegramDeliveryCoordinator::default(),
            ai_ledger_retention_days: 30,
            diagnostic_log: None,
        });
        assert!(result.is_ok());
        let result = build_native_runtime(NativeRuntimeOptions {
            token: "synthetic-token",
            database_url: "postgresql://synthetic.invalid/database",
            bot_name: "@synthetic_bot",
            instance_name: Some("synthetic-instance".to_owned()),
            redis_endpoint: &endpoint,
            long_poll_timeout: Duration::from_secs(30),
            admin_user_id: Some(99),
            coinmarketcap_key: Some("synthetic-cmc-key".to_owned()),
            giphy_api_key: None,
            openrouter_api_key: None,
            openrouter_base_url: None,
            openrouter_pricing: None,
            venice: None,
            firecrawl_api_key: None,
            supadata_api_key: None,
            apify_api_key: None,
            opennode: None,
            system_prompt: None,
            trigger_words: None,
            active_operations: ActiveOperationRegistry::default(),
            telegram_delivery: TelegramDeliveryCoordinator::default(),
            ai_ledger_retention_days: 30,
            diagnostic_log: None,
        });
        assert!(result.is_ok());
        let result = build_native_runtime(NativeRuntimeOptions {
            token: "synthetic-token",
            database_url: "postgresql://synthetic.invalid/database",
            bot_name: "@synthetic_bot",
            instance_name: Some("synthetic-instance".to_owned()),
            redis_endpoint: &endpoint,
            long_poll_timeout: Duration::from_secs(30),
            admin_user_id: Some(99),
            coinmarketcap_key: Some("synthetic-cmc-key".to_owned()),
            giphy_api_key: None,
            openrouter_api_key: Some("synthetic-openrouter-key".to_owned()),
            openrouter_base_url: Some("https://openrouter.example.test/v1".to_owned()),
            openrouter_pricing: Some(Arc::new(
                OpenRouterPricingCache::new(
                    "synthetic-openrouter-key",
                    "https://openrouter.example.test/v1",
                )
                .must(),
            )),
            venice: None,
            firecrawl_api_key: Some("synthetic-firecrawl-key".to_owned()),
            supadata_api_key: Some("synthetic-supadata-key".to_owned()),
            apify_api_key: Some("synthetic-apify-key".to_owned()),
            opennode: Some(OpenNodeOptions {
                api_key: "synthetic-opennode-key".to_owned(),
                api_url: "https://opennode.example.test".to_owned(),
            }),
            system_prompt: Some("synthetic persona".to_owned()),
            trigger_words: Some(vec!["synthetic".to_owned()]),
            active_operations: ActiveOperationRegistry::default(),
            telegram_delivery: TelegramDeliveryCoordinator::default(),
            ai_ledger_retention_days: 30,
            diagnostic_log: None,
        });
        assert!(result.is_ok());
    }

    #[test]
    fn known_members_read_the_members_the_bot_has_seen_in_redis() {
        use crate::chat_members_tool::ChatMemberSource;
        let Some(endpoint) = redis_env() else { return };
        let chat_id = "-100900411";
        let payload =
            r#"{"schema_version":1,"first_name":"Lemon","username":"lemon","last_seen":1}"#;
        let saved =
            bot_adapters::redis_message_state::RedisMessageState::new(&endpoint).map(|state| {
                state.save_chat_member(
                    &bot_core::message_state::chat_members_key(chat_id),
                    "77",
                    payload,
                    60,
                )
            });
        assert!(matches!(saved, Ok(Ok(()))));
        let mut members = super::KnownMembers {
            redis_endpoint: endpoint.clone(),
        };
        assert_eq!(
            members.members(chat_id),
            Ok(vec![("77".to_owned(), payload.to_owned())])
        );
        let mut offline = super::KnownMembers {
            redis_endpoint: RedisEndpoint {
                port: 1,
                ..endpoint
            },
        };
        assert!(offline.members(chat_id).is_err());
    }

    #[test]
    fn group_spending_reads_the_ledger_and_names_members_the_bot_has_seen() {
        use crate::dispatcher::GroupSpendingSource;
        let Some(database_url) = db_env() else { return };
        let Some(endpoint) = redis_env() else { return };
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.subsec_nanos());
        // A fresh group per run, so spending from earlier runs never adds up.
        let chat_id = -100_900_000_000 - i64::from(nanos);
        let (ana, beto) = (900_311_i64, 900_312_i64);
        assert!(
            bot_adapters::billing_schema::BillingSchemaRepository::new(&database_url)
                .ensure_schema()
                .is_ok()
        );
        let billing = BillingRepository::new(&database_url);
        let operation = |name: &str| format!("synthetic-group-spending-{chat_id}-{name}");
        assert!(
            billing
                .mint_user_credits(ana, 10_000, None, &operation("mint"))
                .is_ok()
        );
        assert!(
            billing
                .transfer_user_to_chat(ana, chat_id, 10_000, &operation("fund"))
                .is_ok()
        );
        for (user_id, reserved, actual) in [(ana, 300, 120), (beto, 200, 200)] {
            let operation_id = operation(&format!("{user_id}"));
            let metadata = serde_json::Map::from_iter([(
                "operation_id".to_owned(),
                serde_json::json!(operation_id),
            )]);
            let reserve = billing.charge_ai_credits(
                user_id,
                Some(chat_id),
                reserved,
                "ai_reserve",
                &metadata,
                Some("chat"),
                Some(&operation_id),
                &operation_id,
            );
            assert!(reserve.is_ok_and(|reserve| reserve.ok));
            let settled = billing.settle_ai_operation_once(
                user_id,
                Some(chat_id),
                &operation_id,
                actual,
                &metadata,
            );
            assert!(settled.is_ok());
        }
        let members = bot_adapters::redis_message_state::RedisMessageState::new(&endpoint);
        assert!(members.is_ok_and(|members| {
            members
                .save_chat_member(
                    &bot_core::message_state::chat_members_key(&chat_id.to_string()),
                    &ana.to_string(),
                    r#"{"schema_version":1,"first_name":"Ana","username":"ana","last_seen":1}"#,
                    60,
                )
                .is_ok()
        }));

        let mut source = super::GroupSpending {
            billing,
            redis_endpoint: endpoint,
            ledger_retention_days: 7,
        };
        // A shorter ledger retention lowers how far back admins can look.
        assert_eq!(source.max_days(), 7);
        let spender = |user_id, name: &str, credit_units| bot_core::group_charges::GroupSpender {
            user_id,
            name: name.to_owned(),
            credit_units,
            messages: 1,
        };
        assert_eq!(
            source.load(chat_id, 1, 10),
            Ok(vec![spender(beto, "", 200), spender(ana, "Ana", 120)])
        );
        assert_eq!(
            source.load(chat_id, 1, usize::MAX),
            Ok(vec![spender(beto, "", 200), spender(ana, "Ana", 120)])
        );

        // Without Redis the list still loads, only without names.
        let mut nameless = super::GroupSpending {
            billing: BillingRepository::new(&database_url),
            redis_endpoint: RedisEndpoint {
                host: "127.0.0.1".to_owned(),
                port: 1,
                ..source.redis_endpoint.clone()
            },
            ledger_retention_days: 30,
        };
        assert_eq!(
            nameless.load(chat_id, 1, 1),
            Ok(vec![spender(beto, "", 200)])
        );
        let mut offline = super::GroupSpending {
            billing: BillingRepository::new("postgresql://synthetic:synthetic@127.0.0.1:1/none"),
            redis_endpoint: source.redis_endpoint.clone(),
            ledger_retention_days: 90,
        };
        assert_eq!(offline.max_days(), 30);
        assert!(offline.load(chat_id, 1, 10).is_err());
    }

    #[test]
    fn chat_limit_repository_backs_the_dispatcher_limit_store() {
        use crate::dispatcher::ChatLimitStore;
        let Some(database_url) = db_env() else { return };
        let mut store = bot_adapters::chat_limits::ChatLimitRepository::new(&database_url);
        let chat_id = -100_900_211;
        let _cleared = ChatLimitStore::clear(&mut store, chat_id, 2);
        assert_eq!(
            ChatLimitStore::set(&mut store, chat_id, 2, "Ana", 3, 1),
            Ok(())
        );
        assert_eq!(
            ChatLimitStore::hourly_limit(&mut store, chat_id, 2),
            Ok(Some(3))
        );
        assert_eq!(
            ChatLimitStore::list(&mut store, chat_id),
            Ok(vec![bot_core::chat_limits::LimitedUser {
                user_id: 2,
                name: "Ana".to_owned(),
                hourly_limit: 3
            }])
        );
        assert_eq!(ChatLimitStore::clear(&mut store, chat_id, 2), Ok(true));
    }

    #[test]
    fn chat_ban_repository_backs_the_dispatcher_ban_store() {
        use crate::dispatcher::ChatBanStore;
        let Some(database_url) = db_env() else { return };
        let mut store = bot_adapters::chat_bans::ChatBanRepository::new(&database_url);
        let chat_id = -100_900_201;
        let _cleared = ChatBanStore::unban(&mut store, chat_id, 2);
        assert_eq!(ChatBanStore::is_banned(&mut store, chat_id, 2), Ok(false));
        assert_eq!(
            ChatBanStore::ban(&mut store, chat_id, 2, "Ana", 1),
            Ok(true)
        );
        assert_eq!(
            ChatBanStore::ban(&mut store, chat_id, 2, "Ana", 1),
            Ok(false)
        );
        assert_eq!(ChatBanStore::is_banned(&mut store, chat_id, 2), Ok(true));
        assert_eq!(
            ChatBanStore::list(&mut store, chat_id),
            Ok(vec![bot_core::chat_bans::BannedUser {
                user_id: 2,
                name: "Ana".to_owned()
            }])
        );
        assert_eq!(ChatBanStore::unban(&mut store, chat_id, 2), Ok(true));
        assert_eq!(ChatBanStore::is_banned(&mut store, chat_id, 2), Ok(false));
        assert_eq!(ChatBanStore::unban(&mut store, chat_id, 2), Ok(false));
    }

    #[test]
    fn production_dispatcher_composes_every_optional_feature_with_real_local_stores() {
        let Some(endpoint) = redis_env() else { return };
        let Some(database_url) = db_env() else { return };
        let result = super::build_native_dispatcher(NativeRuntimeOptions {
            token: "synthetic-token",
            database_url: &database_url,
            bot_name: "@synthetic_bot",
            instance_name: Some("synthetic-instance".to_owned()),
            redis_endpoint: &endpoint,
            long_poll_timeout: Duration::from_secs(30),
            admin_user_id: Some(99),
            coinmarketcap_key: Some("synthetic-market-key".to_owned()),
            giphy_api_key: Some("synthetic-image-key".to_owned()),
            openrouter_api_key: Some("synthetic-ai-key".to_owned()),
            openrouter_base_url: Some("https://provider.example.test/v1".to_owned()),
            openrouter_pricing: None,
            venice: Some(VeniceOptions {
                api_key: "synthetic-venice-key".to_owned(),
                base_url: "https://venice.example.test/api/v1".to_owned(),
            }),
            firecrawl_api_key: Some("synthetic-search-key".to_owned()),
            supadata_api_key: Some("synthetic-supadata-key".to_owned()),
            apify_api_key: Some("synthetic-apify-key".to_owned()),
            opennode: Some(OpenNodeOptions {
                api_key: "synthetic-opennode-key".to_owned(),
                api_url: "https://opennode.example.test".to_owned(),
            }),
            system_prompt: Some("synthetic system prompt".to_owned()),
            trigger_words: Some(vec!["synthetic".to_owned()]),
            active_operations: ActiveOperationRegistry::default(),
            telegram_delivery: TelegramDeliveryCoordinator::default(),
            ai_ledger_retention_days: 30,
            diagnostic_log: None,
        });
        assert!(result.is_ok());
    }

    #[test]
    fn production_tool_factory_exposes_all_configured_tools_with_local_stores() {
        let Some(endpoint) = redis_env() else { return };
        let Some(database_url) = db_env() else { return };
        let mut factory = super::ProductionToolFactory::new(
            &endpoint,
            &database_url,
            Some("synthetic-market-key".to_owned()),
            Some("synthetic-search-key".to_owned()),
        )
        .with_telegram_token("synthetic-token")
        .with_image_generation(super::ImageGeneration {
            api_key: "synthetic-openrouter-key".to_owned(),
            base_url: "https://openrouter.test/api/v1".to_owned(),
            venice: None,
            billing: Arc::new(std::sync::Mutex::new(
                crate::conversation_adapters::PostgresConversationBilling::new(&database_url),
            )),
        })
        .with_task_image_generation(super::ImageGeneration {
            api_key: "synthetic-openrouter-key".to_owned(),
            base_url: "https://openrouter.test/api/v1".to_owned(),
            venice: None,
            billing: Arc::new(std::sync::Mutex::new(
                crate::native_ai::PostgresTaskBilling::new(
                    crate::conversation_adapters::PostgresConversationBilling::new(&database_url),
                    crate::native_ai::PRIMARY_CHAT_MODEL,
                ),
            )),
        });
        let input = AiConversationInput {
            chat_id: ChatId(-42),
            message_id: MessageId(7),
            chat_type: "supergroup".to_owned(),
            chat_title: "Synthetic chat".to_owned(),
            sender_id: UserId(9),
            sender_first_name: "Synthetic".to_owned(),
            sender_username: "synthetic_user".to_owned(),
            sender_is_bot: false,
            message_text: "synthetic question".to_owned(),
            command: String::new(),
            reply_to_message_id: None,
            reply_context: None,
            has_reply: false,
            visual_media_kind: None,
            audio_media_kind: None,
            photo_file_id: None,
            audio_file_id: None,
            audio_duration_seconds: None,
            locale: Locale::En,
            timezone_offset_hours: i64::from(i32::MAX) + 1,
            creditless_limit: crate::ai_dispatch::CreditlessLimit::Group(10),
            group_pays_first: false,
            chat_model: ChatModel::Standard,
            image_models: SelectedImageModels::default(),
            timestamp: 1_700_000_000,
            spontaneous: false,
            link_context: None,
            link_image: LinkImage::None,
        };
        use crate::chat_tool_loop::NativeToolRuntime;
        let tools = factory.create(&input);
        assert!(tools.is_ok());
        let Ok(mut tools) = tools else { return };
        // Fully configured, every declared tool is wired up and offered.
        assert_eq!(tools.schemas().len(), crate::native_tools::ALL_TOOLS.len());
        // Read-only tools run in parallel; building the call must not run it.
        for (name, arguments) in [
            ("crypto_prices", serde_json::json!({"assets": ["BTC"]})),
            ("stock_prices", serde_json::json!({"queries": ["AAPL"]})),
            ("dollar_rates", serde_json::json!({})),
            ("weather", serde_json::json!({"location": "Synthetic City"})),
            ("hacker_news", serde_json::json!({})),
            ("polymarket", serde_json::json!({"query": "synthetic"})),
            ("web_search", serde_json::json!({"query": "synthetic"})),
            (
                "web_fetch",
                serde_json::json!({"url": "https://example.com"}),
            ),
        ] {
            assert!(
                tools.concurrent_call(name, &arguments, "call").is_some(),
                "{name}"
            );
        }
        assert!(
            tools
                .concurrent_call("task_list", &serde_json::json!({}), "call")
                .is_none()
        );

        let mut minimal = super::ProductionToolFactory::new(&endpoint, &database_url, None, None);
        assert!(minimal.create(&input).is_ok());

        let mut polls = super::ProductionToolFactory::new(&endpoint, &database_url, None, None)
            .with_telegram_token("synthetic-token");
        let tools = polls.create(&input);
        assert!(
            tools
                .as_ref()
                .is_ok_and(|tools| tools.contains("create_poll"))
        );
        // Without the OpenRouter key and billing, no picture can be made.
        assert!(
            tools
                .as_ref()
                .is_ok_and(|tools| !tools.contains("generate_image"))
        );
        assert!(tools.is_ok_and(|tools| tools.contains("get_polls")));
        let mut no_token = super::ProductionToolFactory::new(&endpoint, &database_url, None, None)
            .with_telegram_token("");
        assert!(
            no_token
                .create(&input)
                .is_ok_and(|tools| !tools.contains("create_poll"))
        );

        // Scheduled tasks get every tool a message gets, except web search
        // and create_poll: the task runs those itself.
        let mut task = bot_core::scheduled_tasks::ScheduledTask {
            id: bot_core::scheduled_tasks::TaskId::new("synthetic-task").must(),
            chat_id: "-42".to_owned(),
            text: "synthetic task".to_owned(),
            user_name: "synthetic_user".to_owned(),
            user_id: Some(9),
            schedule: bot_core::scheduled_tasks::TaskSchedule::Once,
            timezone_offset: -3,
            locale: "en".to_owned(),
            schedule_anchor_at: None,
            next_run_at: None,
            last_execution_id: None,
            resume_at: None,
        };
        let task_names =
            |factory: &mut super::ProductionToolFactory,
             task: &bot_core::scheduled_tasks::ScheduledTask| {
                crate::native_ai::TaskToolFactory::create(
                    factory,
                    task,
                    ChatModels::from_chat(ChatModel::Standard),
                    "synthetic-run",
                )
                .map(|tools| {
                    tools
                        .schemas()
                        .iter()
                        .filter_map(|schema| schema["function"]["name"].as_str().map(str::to_owned))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
            };
        let names = task_names(&mut factory, &task);
        let expected = crate::native_tools::ALL_TOOLS
            .iter()
            .map(|tool| tool.name())
            .filter(|name| !matches!(*name, "web_search" | "create_poll"))
            .collect::<Vec<_>>();
        assert_eq!(names, expected);
        // A chat that is not a Telegram chat id gets no tool that posts.
        task.chat_id = "synthetic-chat".to_owned();
        let names = task_names(&mut factory, &task);
        assert!(names.iter().any(|name| name == "task_set"));
        assert!(!names.iter().any(|name| name == "send_media"));
        task.locale = "es".to_owned();
        assert!(
            crate::native_ai::TaskToolFactory::create(
                &mut minimal,
                &task,
                ChatModels::from_chat(ChatModel::Standard),
                "synthetic-run"
            )
            .is_ok_and(|tools| tools.contains("polymarket")
                && tools.contains("task_set")
                && !tools.contains("crypto_prices")
                && !tools.contains("generate_image"))
        );

        // A run that acts is recorded, so a retry of it does not act again.
        let execution_id = crate::test_env::unique("synthetic-acted");
        assert_eq!(
            crate::native_ai::TaskToolFactory::acted(&mut factory, &execution_id),
            Ok(false)
        );
        assert_eq!(
            crate::native_ai::TaskToolFactory::mark_acted(&mut factory, &execution_id),
            Ok(())
        );
        assert_eq!(
            crate::native_ai::TaskToolFactory::acted(&mut factory, &execution_id),
            Ok(true)
        );
        let mut offline = super::ProductionToolFactory::new(
            &RedisEndpoint {
                host: "127.0.0.1".to_owned(),
                port: 1,
                password: None,
            },
            &database_url,
            None,
            None,
        );
        assert!(crate::native_ai::TaskToolFactory::acted(&mut offline, &execution_id).is_err());
        assert!(
            crate::native_ai::TaskToolFactory::mark_acted(&mut offline, &execution_id).is_err()
        );
    }

    #[test]
    fn production_tool_factory_exposes_auto_image_model_schema_only_when_active() {
        use crate::chat_tool_loop::NativeToolRuntime;
        use bot_core::image_model::{StandardImageModel, UncensoredImageModel};

        let endpoint = RedisEndpoint {
            host: "synthetic.invalid".to_owned(),
            port: 6379,
            password: None,
        };
        let database_url = "postgresql://synthetic.invalid/database";
        let venice = crate::venice::VeniceOptions {
            api_key: "synthetic-venice-key".to_owned(),
            base_url: "https://venice.test/api/v1".to_owned(),
        };
        let make_factory = |venice: Option<crate::venice::VeniceOptions>| {
            super::ProductionToolFactory::new(&endpoint, database_url, None, None)
                .with_telegram_token("synthetic-token")
                .with_image_generation(super::ImageGeneration {
                    api_key: "synthetic-openrouter-key".to_owned(),
                    base_url: "https://openrouter.test/api/v1".to_owned(),
                    venice: venice.clone(),
                    billing: Arc::new(std::sync::Mutex::new(
                        crate::conversation_adapters::PostgresConversationBilling::new(
                            database_url,
                        ),
                    )),
                })
                .with_task_image_generation(super::ImageGeneration {
                    api_key: "synthetic-openrouter-key".to_owned(),
                    base_url: "https://openrouter.test/api/v1".to_owned(),
                    venice,
                    billing: Arc::new(std::sync::Mutex::new(
                        crate::native_ai::PostgresTaskBilling::new(
                            crate::conversation_adapters::PostgresConversationBilling::new(
                                database_url,
                            ),
                            crate::native_ai::PRIMARY_CHAT_MODEL,
                        ),
                    )),
                })
        };
        let image_properties = |schemas: &[serde_json::Value]| {
            let schema = schemas
                .iter()
                .find(|schema| schema["function"]["name"] == "generate_image")
                .must();
            schema["function"]["parameters"]["properties"].clone()
        };
        let task = bot_core::scheduled_tasks::ScheduledTask {
            id: bot_core::scheduled_tasks::TaskId::new("synthetic-auto-task").must(),
            chat_id: "-42".to_owned(),
            text: "synthetic task".to_owned(),
            user_name: "synthetic_user".to_owned(),
            user_id: Some(9),
            schedule: bot_core::scheduled_tasks::TaskSchedule::Once,
            timezone_offset: -3,
            locale: "en".to_owned(),
            schedule_anchor_at: None,
            next_run_at: None,
            last_execution_id: None,
            resume_at: None,
        };
        for (with_venice, chat_model, uncensored, expected_auto, max_chars) in [
            (
                true,
                ChatModel::Standard,
                UncensoredImageModel::Auto,
                false,
                4_000,
            ),
            (
                false,
                ChatModel::Uncensored,
                UncensoredImageModel::Chroma,
                false,
                4_000,
            ),
            (
                false,
                ChatModel::Uncensored,
                UncensoredImageModel::Auto,
                false,
                4_000,
            ),
            (
                true,
                ChatModel::Uncensored,
                UncensoredImageModel::Chroma,
                false,
                7_500,
            ),
            (
                true,
                ChatModel::Uncensored,
                UncensoredImageModel::Seedream,
                false,
                4_000,
            ),
            (
                true,
                ChatModel::Uncensored,
                UncensoredImageModel::Auto,
                true,
                7_500,
            ),
        ] {
            let images = SelectedImageModels {
                standard: StandardImageModel::Seedream,
                uncensored,
            };
            let mut factory = make_factory(with_venice.then(|| venice.clone()));
            let input = AiConversationInput {
                chat_id: ChatId(-42),
                message_id: MessageId(7),
                chat_type: "private".to_owned(),
                chat_title: "Synthetic".to_owned(),
                sender_id: UserId(9),
                sender_first_name: "Synthetic".to_owned(),
                sender_username: "synthetic_user".to_owned(),
                sender_is_bot: false,
                message_text: "draw".to_owned(),
                command: String::new(),
                reply_to_message_id: None,
                reply_context: None,
                has_reply: false,
                visual_media_kind: None,
                audio_media_kind: None,
                photo_file_id: None,
                audio_file_id: None,
                audio_duration_seconds: None,
                locale: Locale::En,
                timezone_offset_hours: 0,
                creditless_limit: crate::ai_dispatch::CreditlessLimit::Group(10),
                group_pays_first: false,
                chat_model,
                image_models: images,
                timestamp: 1_700_000_000,
                spontaneous: false,
                link_context: None,
                link_image: LinkImage::None,
            };
            let reply_tools = factory.create(&input).must();
            let task_tools = crate::native_ai::TaskToolFactory::create(
                &mut factory,
                &task,
                ChatModels {
                    chat: chat_model,
                    images,
                },
                "synthetic-auto-run",
            )
            .must();
            for schemas in [reply_tools.schemas(), task_tools.schemas()] {
                let properties = image_properties(&schemas);
                assert_eq!(!properties["model"].is_null(), expected_auto);
                if with_venice && uncensored == UncensoredImageModel::Chroma {
                    assert_eq!(
                        properties["prompt"]["description"],
                        "What the picture shows. For photo edits, describe what to change and preserve (max 1500 characters)."
                    );
                }
                assert_eq!(
                    properties["prompt"]["maxLength"], max_chars,
                    "with_venice={with_venice} chat={chat_model:?} uncensored={uncensored:?}"
                );
            }
        }
    }

    #[test]
    fn link_replacement_includes_bounded_preview_context_and_large_video() {
        let mut source = super::NativeLinkReplacementSource {
            transport: LinkPreviewTransportStub,
            context_transport: LinkPreviewTransportStub,
            context_resolver: PublicResolverStub,
            context_fetch: NoFetchStub,
        };
        let load = crate::dispatcher::LinkReplacementSource::load(
            &mut source,
            "see https://www.instagram.com/p/synthetic/",
            1_700_000_000,
        );
        assert!(load.replacement.changed);
        assert!(load.replacement.text.contains("eeinstagram"));
        assert!(load.context.as_deref().is_some_and(|context| {
            context.contains("LINKS DEL MENSAJE:")
                && context.contains("titulo:")
                && context.contains("descripcion:")
        }));
        assert_eq!(load.oversized_video, Some(vec![1, 2, 3]));
        assert!(load.diagnostics.is_empty());
        assert_eq!(super::bounded_link_text(Some("   "), 10), None);
        assert_eq!(super::bounded_link_text(None, 10), None);
        assert_eq!(
            super::bounded_link_text(Some("  short   title  "), 20),
            Some("short title".to_owned())
        );
        assert_eq!(
            super::bounded_link_text(Some("abcdefgh"), 6),
            Some("abc...".to_owned())
        );
    }

    #[test]
    fn ai_link_context_previews_unique_non_youtube_links_under_a_deadline() {
        let mut source = super::NativeLinkReplacementSource {
            transport: LinkPreviewTransportStub,
            context_transport: LinkPreviewTransportStub,
            context_resolver: PublicResolverStub,
            context_fetch: NoFetchStub,
        };
        let context = crate::dispatcher::LinkReplacementSource::preview_context(
            &mut source,
            own_links(
                "mirá https://example.com/nota https://example.com/nota https://youtu.be/abc",
            ),
        )
        .text;
        assert!(context.as_deref().is_some_and(|context| {
            context.starts_with("LINKS DEL MENSAJE:\n1. https://example.com/nota\ntitulo: ")
                && context.contains("descripcion: ")
                && !context.contains("2. ")
        }));
        assert_eq!(
            crate::dispatcher::LinkReplacementSource::preview_context(
                &mut source,
                own_links("solo https://www.youtube.com/watch?v=abc y https://m.youtube.com/x")
            ),
            LinkContext::default()
        );
        assert!(super::is_youtube_link(
            "https://music.youtube.com/watch?v=abc"
        ));
        assert!(!super::is_youtube_link("https://notyoutube.com/watch"));
        assert!(!super::is_youtube_link("not a url"));

        let expired = super::DeadlineLinkPreviewTransport {
            inner: &LinkPreviewTransportStub,
            deadline: std::time::Instant::now(),
        };
        assert_eq!(
            expired.request(&PreviewRequest {
                url: "https://example.com".to_owned(),
                method: bot_adapters::link_preview::PreviewMethod::Get,
                follow_redirects: true,
            }),
            Err(PreviewFailure::Timeout)
        );
        let open = super::DeadlineLinkPreviewTransport {
            inner: &LinkPreviewTransportStub,
            deadline: std::time::Instant::now() + std::time::Duration::from_secs(60),
        };
        assert!(
            open.request(&PreviewRequest {
                url: "https://example.com".to_owned(),
                method: bot_adapters::link_preview::PreviewMethod::Get,
                follow_redirects: true,
            })
            .is_ok()
        );
    }

    #[test]
    fn ai_link_context_only_reaches_public_hosts_on_every_redirect_hop() {
        let inner = RedirectingPreviewTransport {
            requests: std::cell::RefCell::new(Vec::new()),
        };
        let public = super::PublicLinkPreviewTransport {
            inner: &inner,
            resolver: &PublicResolverStub,
        };
        let get = |url: &str, follow_redirects| PreviewRequest {
            url: url.to_owned(),
            method: bot_adapters::link_preview::PreviewMethod::Get,
            follow_redirects,
        };
        for blocked in [
            "https://127.0.0.1:8080/admin",
            "https://169.254.169.254/latest/meta-data/",
            "https://localhost/",
            "https://internal.example.com/",
            "https://example.com/hop/https://10.0.0.5/secret",
        ] {
            assert_eq!(
                public.request(&get(blocked, true)),
                Err(PreviewFailure::Request),
                "{blocked}"
            );
        }
        assert!(
            inner
                .requests
                .borrow()
                .iter()
                .all(|request| request.url.starts_with("https://example.com/")
                    && !request.follow_redirects)
        );

        inner.requests.borrow_mut().clear();
        let followed = public.request(&get(
            "https://example.com/hop/https://example.org/final",
            true,
        ));
        assert!(followed.is_ok_and(|response| response.status_code == 200
            && response.final_url == "https://example.org/final"));
        assert_eq!(inner.requests.borrow().len(), 2);

        let unfollowed = public.request(&get(
            "https://example.com/hop/https://example.org/final",
            false,
        ));
        assert!(unfollowed.is_ok_and(|response| response.status_code == 302));

        let endless = format!(
            "https://example.com{}",
            "/hop/https://example.com".repeat(8)
        );
        assert_eq!(
            public.request(&get(&endless, true)),
            Err(PreviewFailure::Request)
        );

        let mut source = super::NativeLinkReplacementSource {
            transport: LinkPreviewTransportStub,
            context_transport: LinkPreviewTransportStub,
            context_resolver: PublicResolverStub,
            context_fetch: NoFetchStub,
        };
        assert_eq!(
            crate::dispatcher::LinkReplacementSource::preview_context(
                &mut source,
                own_links(
                    "qué dice https://169.254.169.254/latest/meta-data/ y https://127.0.0.1:6379/"
                )
            ),
            LinkContext::default()
        );
    }

    #[test]
    fn provider_source_wrappers_preserve_success_missing_and_failure_semantics() {
        use crate::dispatcher::{BitcoinPriceSource, DollarQuotesSource, GreetingPoolSource};

        for (response, expected) in [
            (
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: serde_json::json!({"data":[{"quote":{"USD":{"price":42.5}}}]})
                        .to_string(),
                }),
                Ok(Some(42.5)),
            ),
            (
                Ok(CoinMarketCapHttpResponse {
                    status_code: 404,
                    body: String::new(),
                }),
                Err("CoinMarketCap returned HTTP 404".to_owned()),
            ),
            (
                Err(CoinMarketCapFailure::Timeout),
                Err("CoinMarketCap transport failed: Timeout".to_owned()),
            ),
        ] {
            let mut source = super::CoinMarketCapBitcoinPriceSource {
                transport: BitcoinTransportStub {
                    response: RefCell::new(Some(response)),
                },
                api_key: "synthetic-key".to_owned(),
            };
            assert_eq!(source.price("USD"), expected);
        }

        let mut dollar = super::CriptoYaDollarQuotesSource {
            transport: CriptoTransport {
                results: Mutex::new(vec![Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: serde_json::json!({
                        "oficial":{"price":100},
                        "tarjeta":{"price":150},
                        "cripto":{"usdt":{"ask":200,"bid":190}}
                    })
                    .to_string(),
                })]),
                requests: Mutex::new(Vec::new()),
            },
            cache: WeatherCacheStub,
        };
        assert!(dollar.devo_quotes().is_ok_and(|quotes| quotes.is_some()));

        let mut greetings = super::GiphyGreetingPoolSource {
            transport: GiphyTransportStub,
            cache: WeatherCacheStub,
            api_key: Some("synthetic-key".to_owned()),
        };
        let load = greetings.pool(GreetingCategory::Morning);
        assert!(!load.urls.is_empty());
        assert!(load.diagnostics.is_empty());

        for (response, expected) in [
            (
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: serde_json::json!({"data":[]}).to_string(),
                }),
                Ok(None),
            ),
            (
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: "not-json".to_owned(),
                }),
                Err("CoinMarketCap returned invalid JSON".to_owned()),
            ),
        ] {
            let mut source = super::CoinMarketCapBitcoinPriceSource {
                transport: BitcoinTransportStub {
                    response: RefCell::new(Some(response)),
                },
                api_key: "synthetic-key".to_owned(),
            };
            assert_eq!(source.price("USD"), expected);
        }

        for (result, expected) in [
            (
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: serde_json::json!({
                        "oficial":{"price":"NaN"},
                        "tarjeta":{"price":150},
                        "cripto":{"usdt":{"ask":200,"bid":190}}
                    })
                    .to_string(),
                }),
                Ok(None),
            ),
            (
                Ok(CriptoYaHttpResponse {
                    status_code: 503,
                    body: String::new(),
                }),
                Err("CriptoYa returned HTTP 503".to_owned()),
            ),
            (
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: "not-json".to_owned(),
                }),
                Err("CriptoYa returned invalid JSON".to_owned()),
            ),
            (
                Err(CriptoYaFailure::Timeout),
                Err("CriptoYa transport failed: Timeout".to_owned()),
            ),
        ] {
            let mut source = super::CriptoYaDollarQuotesSource {
                transport: CriptoTransport {
                    results: Mutex::new(vec![result]),
                    requests: Mutex::new(Vec::new()),
                },
                cache: WeatherCacheStub,
            };
            assert_eq!(source.devo_quotes(), expected);
        }

        let exchange = |body: &str| {
            Ok(CriptoYaHttpResponse {
                status_code: 200,
                body: body.to_owned(),
            })
        };
        let mut rulo = CriptoYaRuloSource {
            transport: CriptoTransport {
                results: Mutex::new(vec![
                    exchange(r#"{"oficial":{"price":100},"blue":{"bid":110}}"#),
                    exchange(r#"{"synthetic_exchange":{"totalAsk":1.1}}"#),
                    exchange(r#"{"synthetic_exchange":{"totalBid":120}}"#),
                ]),
                requests: Mutex::new(Vec::new()),
            },
            cache: WeatherCacheStub,
        };
        let input = rulo.rulo_input().must();
        assert_eq!(input.input.official, Some(100.0));
        assert_eq!(input.input.usd_to_usdt.len(), 1);
        assert_eq!(input.input.usdt_to_ars.len(), 1);
        assert!(input.diagnostics.is_empty());

        for (result, expected) in [
            (
                Ok(CriptoYaHttpResponse {
                    status_code: 200,
                    body: "not-json".to_owned(),
                }),
                "CriptoYa dollar market returned invalid JSON",
            ),
            (
                Ok(CriptoYaHttpResponse {
                    status_code: 429,
                    body: String::new(),
                }),
                "CriptoYa dollar market returned HTTP 429",
            ),
            (
                Err(CriptoYaFailure::Connection),
                "CriptoYa dollar market transport failed: Connection",
            ),
        ] {
            let mut source = CriptoYaRuloSource {
                transport: CriptoTransport {
                    results: Mutex::new(vec![result]),
                    requests: Mutex::new(Vec::new()),
                },
                cache: WeatherCacheStub,
            };
            assert_eq!(source.rulo_input(), Err(expected.to_owned()));
        }

        let mut partial_rulo = CriptoYaRuloSource {
            transport: CriptoTransport {
                results: Mutex::new(vec![
                    exchange("{}"),
                    Err(CriptoYaFailure::Timeout),
                    Ok(CriptoYaHttpResponse {
                        status_code: 503,
                        body: String::new(),
                    }),
                ]),
                requests: Mutex::new(Vec::new()),
            },
            cache: WeatherCacheStub,
        };
        let input = partial_rulo.rulo_input().must();
        assert_eq!(input.diagnostics.len(), 2);
    }

    #[test]
    fn dollar_market_wrapper_merges_independent_provider_diagnostics() {
        use crate::dispatcher::DollarMarketSource;

        let mut source = super::CriptoYaDollarMarketSource {
            transport: DollarTransportStub,
            bcra_transport: BcraTransportStub,
            cache: WeatherCacheStub,
        };
        let load = source.load(6, Locale::En, 1_700_000_000);
        assert!(load.text.is_none());
        // Without CriptoYa rates there is nothing to compare, so the daily
        // history is not read; the stub fails it like every other request.
        assert!(
            bot_adapters::dollar::DollarTransport::get_daily_history(&source.transport).is_err()
        );
        assert!(
            load.diagnostics
                .iter()
                .any(|item| item.contains("CriptoYa dollar request"))
        );
        assert!(
            load.diagnostics
                .iter()
                .any(|item| item.contains("BCRA") || item.contains("ITCRM"))
        );
    }

    #[test]
    fn cached_market_wrapper_forwards_listing_and_quote_requests() {
        let asset = |container: &str| format!(r#"{{"data":{container}}}"#,);
        let row = r#"{"id":1,"symbol":"EXM","name":"Synthetic Asset","slug":"synthetic-asset","quote":{"USD":{"price":42,"percent_change_24h":1}}}"#;
        let transport = MarketTransportStub {
            responses: RefCell::new(vec![
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: asset(&format!("[{row}]")),
                }),
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: asset(&format!(r#"{{"EXM":[{row}]}}"#)),
                }),
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: asset(&format!(r#"{{"1":[{row}]}}"#)),
                }),
            ]),
            requests: RefCell::new(Vec::new()),
        };
        let mut cache = WeatherCacheStub;
        let mut source = super::CachedCoinMarketCap {
            transport: &transport,
            cache: &mut cache,
            api_key: "synthetic-key",
            now_unix: 100,
            diagnostics: Vec::new(),
        };
        assert_eq!(source.listings("USD").map(|assets| assets.len()), Ok(1));
        assert_eq!(
            source
                .quotes(&["EXM".to_owned()], "USD", false)
                .map(|assets| assets[0].symbol.clone()),
            Ok("EXM".to_owned())
        );
        assert_eq!(
            source
                .quotes_by_id(&["1".to_owned()], "USD")
                .map(|assets| assets[0].symbol.clone()),
            Ok("EXM".to_owned())
        );
        assert!(source.diagnostics.is_empty());
        assert!(matches!(
            transport.requests.borrow()[0].kind,
            MarketRequestKind::Listings
        ));
        assert!(matches!(
            &transport.requests.borrow()[1].kind,
            MarketRequestKind::Quotes { identifiers, by_slug: false }
                if identifiers == &["EXM".to_owned()]
        ));
        assert!(matches!(
            &transport.requests.borrow()[2].kind,
            MarketRequestKind::QuotesById { identifiers }
                if identifiers == &["1".to_owned()]
        ));

        let failing = MarketTransportStub {
            responses: RefCell::new(vec![
                Err(CoinMarketCapFailure::Timeout),
                Err(CoinMarketCapFailure::Connection),
            ]),
            requests: RefCell::new(Vec::new()),
        };
        let mut cache = WeatherCacheStub;
        let mut source = super::CachedCoinMarketCap {
            transport: &failing,
            cache: &mut cache,
            api_key: "synthetic-key",
            now_unix: 100,
            diagnostics: Vec::new(),
        };
        assert_eq!(
            source.listings("USD"),
            Err("provider returned no usable market data".to_owned())
        );
        assert_eq!(source.diagnostics.len(), 2);
    }

    #[test]
    fn native_market_source_combines_provider_output_and_diagnostics() -> Result<(), String> {
        use bot_core::market_prices::MarketPriceCommand;

        let row = r#"{"id":1,"symbol":"EXM","name":"Synthetic Asset","slug":"synthetic-asset","quote":{"USD":{"price":42,"percent_change_24h":1}}}"#;
        let transport = MarketTransportStub {
            responses: RefCell::new(vec![
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: format!(r#"{{"data":[{row}]}}"#),
                }),
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: format!(r#"{{"data":{{"EXM":[{row}]}}}}"#),
                }),
                Ok(CoinMarketCapHttpResponse {
                    status_code: 200,
                    body: format!(r#"{{"data":{{"1":[{row}]}}}}"#),
                }),
            ]),
            requests: RefCell::new(Vec::new()),
        };
        let stocks = super::YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(Vec::new()),
                search_responses: RefCell::new(Vec::new()),
                charts: RefCell::new(Vec::new()),
                searches: RefCell::new(Vec::new()),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let mut source = super::NativeMarketPriceSource {
            transport,
            cache: WeatherCacheStub,
            api_key: "synthetic-key".to_owned(),
            stocks,
        };
        let load = source.load(
            "EXM",
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            1_700_000_000,
        );
        assert!(load.text.contains("EXM"));
        assert!(load.text.contains("42"));
        assert!(load.diagnostics.is_empty());
        let chart = load.chart.ok_or("resolved asset has no chart identity")?;
        let candidate = bot_core::market_prices::MarketCandidate {
            id: "1".to_owned(),
            symbol: "EXM".to_owned(),
            name: "Synthetic Asset".to_owned(),
            slug: "synthetic-asset".to_owned(),
            price: "42".to_owned(),
            change: "1".to_owned(),
            currency: String::new(),
            exchange: String::new(),
            asset_type: String::new(),
            contracts: Vec::new(),
        };
        let candidate_load = source.load_candidate(
            &candidate,
            Some("7d"),
            "USD",
            "USD",
            None,
            MarketPriceCommand::CryptoOnly,
            Locale::En,
            1_700_000_000,
        );
        assert!(candidate_load.text.contains("EXM"));
        assert!(candidate_load.diagnostics.is_empty());

        source
            .stocks
            .yahoo_transport
            .chart_responses
            .borrow_mut()
            .push(Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"chart":{"result":[{"meta":{"symbol":"EXM-USD","regularMarketPrice":42,"chartPreviousClose":40,"currency":"USD"},"timestamp":[1700000000],"indicators":{"quote":[{"open":[40],"high":[44],"low":[39],"close":[42],"volume":[1000]}]}}]}}"#
                    .to_owned(),
            }));
        let stock_candidate = bot_core::market_prices::MarketCandidate {
            id: "stock:EXM-USD".to_owned(),
            symbol: "EXM-USD".to_owned(),
            name: "Example stock".to_owned(),
            slug: "exm-usd".to_owned(),
            price: "42".to_owned(),
            change: "+5% 1m".to_owned(),
            currency: "USD".to_owned(),
            exchange: "TEST".to_owned(),
            asset_type: "Equity".to_owned(),
            contracts: Vec::new(),
        };
        let stock_candidate_load = source.load_candidate(
            &stock_candidate,
            Some("1m"),
            "USD",
            "USD",
            None,
            MarketPriceCommand::Unified,
            Locale::En,
            1_700_000_000,
        );
        assert_eq!(stock_candidate_load.text, "EXM-USD: 42 USD (+5% 1m)");
        assert_eq!(
            stock_candidate_load
                .chart
                .as_ref()
                .and_then(|chart| chart.timeframe.as_deref()),
            Some("1m")
        );
        assert!(stock_candidate_load.diagnostics.is_empty());
        assert_eq!(source.save_selection("market-key", "value", 60), Ok(()));
        assert_eq!(source.load_selection("market-key"), Ok(None));
        assert_eq!(source.take_selection("market-key"), Ok(None));
        assert_eq!(source.claim("market-key", "1", 60), Ok(true));
        assert_eq!(source.release("market-key", "1"), Ok(false));
        assert_eq!(source.clear_selection("market-key"), Ok(()));

        struct FailingCache;
        impl RequestCache for FailingCache {
            type Error = &'static str;

            fn get(&mut self, _: &str) -> Result<Option<String>, Self::Error> {
                Err("synthetic cache get failure")
            }

            fn set(&mut self, _: &str, _: &str, _: i64) -> Result<(), Self::Error> {
                Err("synthetic cache set failure")
            }

            fn take(&mut self, _: &str) -> Result<Option<String>, Self::Error> {
                Err("synthetic cache take failure")
            }

            fn claim(&mut self, _: &str, _: &str, _: i64) -> Result<bool, Self::Error> {
                Err("synthetic cache claim failure")
            }
        }
        let failing_stocks = super::YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(Vec::new()),
                search_responses: RefCell::new(Vec::new()),
                charts: RefCell::new(Vec::new()),
                searches: RefCell::new(Vec::new()),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let mut failing_source = super::NativeMarketPriceSource {
            transport: MarketTransportStub {
                responses: RefCell::new(Vec::new()),
                requests: RefCell::new(Vec::new()),
            },
            cache: FailingCache,
            api_key: "synthetic-key".to_owned(),
            stocks: failing_stocks,
        };
        assert!(
            failing_source
                .save_selection("market-key", "value", 60)
                .is_err()
        );
        assert!(failing_source.load_selection("market-key").is_err());
        assert!(failing_source.take_selection("market-key").is_err());
        assert!(failing_source.claim("market-key", "1", 60).is_err());
        assert!(failing_source.release("market-key", "1").is_err());
        assert!(failing_source.clear_selection("market-key").is_err());
        assert!(source.render_chart(&chart, 1_700_000_000, -3).is_err());
        // The resolver intentionally leaves unknown identities without a
        // guessed Yahoo symbol. Supply a verified fixture target to exercise
        // the renderer itself.
        let mut chart = chart;
        chart.yahoo_symbol = "EXM-USD".to_owned();
        let response = || {
            Ok(YahooHttpResponse {
            status_code: 200,
            body: r#"{"chart":{"result":[{"meta":{"symbol":"EXM-USD","regularMarketPrice":42,"chartPreviousClose":40,"currency":"USD"},"timestamp":[1700000000],"indicators":{"quote":[{"open":[40],"high":[44],"low":[39],"close":[42],"volume":[1000]}]}}]}}"#.to_owned(),
        })
        };
        source
            .stocks
            .yahoo_transport
            .chart_responses
            .borrow_mut()
            .extend([response(), response()]);
        let png = source.render_chart(&chart, 1_700_000_000, -3)?;
        assert!(png.photo.starts_with(b"\x89PNG"));
        // Without intraday bars the quote keeps its 1d change, and the chart
        // shows the last 24 hours of 1-minute bars, extended hours included.
        let default_window = Some((1_699_913_580, 1_700_000_000, "1m".to_owned()));
        assert_eq!(
            source
                .stocks
                .yahoo_transport
                .charts
                .borrow()
                .last()
                .and_then(|request| request.window.clone()),
            default_window
        );
        // The chart shows the quote text's own change, so the text stays the
        // caption.
        assert_eq!(png.caption, None);
        let mut ranged_chart = chart.clone();
        ranged_chart.timeframe = Some("1m".to_owned());
        source
            .stocks
            .yahoo_transport
            .chart_responses
            .borrow_mut()
            .push(response());
        let ranged = source.render_chart(&ranged_chart, 1_700_000_000, -3)?;
        assert!(ranged.photo.starts_with(b"\x89PNG"));
        assert_eq!(ranged.caption.as_deref(), Some("EXM: 42 USD (+5% 1m)"));
        assert_eq!(
            source
                .stocks
                .yahoo_transport
                .charts
                .borrow()
                .last()
                .map(|request| request.symbol.as_str()),
            Some("EXM-USD")
        );
        let quote = bot_core::stocks::StockQuote {
            symbol: "EXM".into(),
            name: "Example".into(),
            price: 42.0,
            currency: "USD".into(),
            exchange: "TEST".into(),
            asset_type: String::new(),
            variation: 5.0,
            change_window: bot_core::stocks::ChangeWindow::PreviousClose,
        };
        assert!(
            source
                .stocks
                .render_chart(&quote, 1_700_000_000, -3)
                .is_err()
        );
        source
            .stocks
            .yahoo_transport
            .chart_responses
            .borrow_mut()
            .extend([response(), response()]);
        assert!(
            source
                .stocks
                .render_chart(&quote, 1_700_000_000, -3)?
                .starts_with(b"\x89PNG")
        );
        assert_eq!(
            source
                .stocks
                .yahoo_transport
                .charts
                .borrow()
                .last()
                .and_then(|request| request.window.clone()),
            default_window
        );
        Ok(())
    }

    #[test]
    fn native_source_wrappers_preserve_failures_and_redis_task_boundaries() -> Result<(), String> {
        use bot_adapters::redis_task_store::RedisTaskStore;
        use bot_core::market_prices::UnifiedStockProvider;
        use bot_core::scheduled_tasks::TaskId;

        let mut bcra = super::NativeBcraSource {
            transport: BcraTransportStub,
            cache: WeatherCacheStub,
        };
        let load = bcra.load(Locale::En, 1_700_000_000);
        assert!(load.text.is_none());
        assert!(!load.diagnostics.is_empty());

        let mut stock_source = super::YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(Vec::new()),
                search_responses: RefCell::new(Vec::new()),
                charts: RefCell::new(Vec::new()),
                searches: RefCell::new(Vec::new()),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let mut stocks = super::UnifiedStocks {
            source: &mut stock_source,
            now_unix: 1_700_000_000,
            diagnostics: Vec::new(),
        };
        assert!(stocks.lookup("Synthetic Corporation")?.is_some());
        assert!(!stocks.diagnostics.is_empty());

        let Some(ep) = redis_env() else { return Ok(()) };
        let endpoint = ep;
        let mut tasks = super::RedisScheduledTaskSource {
            store: RedisTaskStore::new(&endpoint).map_err(super::error_text)?,
        };
        let chat_id = crate::test_env::unique("synthetic-wrapper");
        assert!(tasks.list(&chat_id)?.is_empty());
        let task_id =
            TaskId::new(crate::test_env::unique("synthetic-task")).map_err(super::error_text)?;
        assert!(!tasks.cancel(&task_id, &chat_id)?);
        let record = bot_adapters::task_record::decode_task_record(
            &serde_json::json!({
                "schema_version": 1,
                "id": task_id.as_str(),
                "chat_id": chat_id,
                "text": "synthetic task",
                "run_date": "2026-11-23T00:00:00Z",
                "next_run_at": "2026-11-23T00:00:00Z",
            })
            .to_string(),
        )
        .map_err(super::error_text)?;
        assert!(
            tasks
                .store
                .save_task(&record, 60)
                .map_err(super::error_text)?
        );
        assert_eq!(tasks.list(&chat_id)?, std::slice::from_ref(&record.task));
        assert!(tasks.run_now(&task_id, &chat_id)?);
        let listed = tasks.list(&chat_id)?;
        assert_eq!(listed[0].resume_at, record.task.next_run_at);
        assert!(!tasks.run_now(&task_id, "synthetic-other-chat")?);
        assert!(tasks.cancel(&task_id, &chat_id)?);
        assert!(!tasks.run_now(&task_id, &chat_id)?);
        assert!(tasks.list(&chat_id)?.is_empty());
        Ok(())
    }

    #[test]
    fn postgres_dispatcher_ports_round_trip_balances_payments_history_and_chat_config()
    -> Result<(), String> {
        use crate::dispatcher::{
            AdminCreditLogSource, AdminCreditSink, BillingBalanceSource, BillingTransferSink,
            ChargeHistorySource, ChatConfigSource, StarPaymentSink,
        };

        let Some(db) = db_env() else { return Ok(()) };
        let database_url = db;
        bot_adapters::billing_schema::BillingSchemaRepository::new(&database_url)
            .ensure_schema()
            .map_err(super::error_text)?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(super::error_text)?
            .as_nanos();
        let suffix = i64::try_from(nonce % 100_000_000).map_err(super::error_text)?;
        let user_id = 7_300_000_000_000_i64 + suffix;
        let chat_id = -7_400_000_000_000_i64 - suffix;
        let mut billing = BillingRepository::new(&database_url);
        assert_eq!(
            AdminCreditSink::mint(&mut billing, user_id, 100, &fresh_op())?,
            100
        );
        let balances = BillingBalanceSource::load(&mut billing, user_id, Some(chat_id))?;
        assert!(matches!(balances.user_balance, 100 | 400));
        assert_eq!(balances.chat_balance, Some(0));
        let initial_user_balance = balances.user_balance;
        let transfer =
            BillingTransferSink::transfer(&mut billing, user_id, chat_id, 25, &fresh_op())?;
        assert!(transfer.transferred);
        assert_eq!(transfer.user_balance, initial_user_balance - 25);
        assert_eq!(transfer.chat_balance, 25);
        // Personal credits to another user; only the recipient gains them.
        let (recipient_id, operation) = (user_id + 1, fresh_op());
        let sent = BillingTransferSink::transfer_to_user(
            &mut billing,
            user_id,
            recipient_id,
            5,
            &operation,
        );
        let sent = sent?;
        assert!(sent.transferred);
        assert_eq!(sent.user_balance, initial_user_balance - 30);
        assert_eq!(sent.chat_balance, 5);

        let payment = StarPaymentRecord {
            charge_id: format!("synthetic-charge-{nonce}"),
            user_id,
            pack_id: "synthetic-pack".to_owned(),
            xtr_amount: 5,
            credits_awarded: 50,
            payload: format!("synthetic:{nonce}"),
        };
        let receipt = StarPaymentSink::record(&mut billing, &payment)?;
        assert!(receipt.inserted);
        assert_eq!(receipt.user_balance, initial_user_balance + 20);
        let replay = StarPaymentSink::record(&mut billing, &payment)?;
        assert!(!replay.inserted);
        assert_eq!(replay.user_balance, initial_user_balance + 20);

        let operation_id = format!("synthetic-history-{nonce}");
        let metadata = serde_json::Map::from_iter([
            ("operation_id".to_owned(), serde_json::json!(&operation_id)),
            ("credit_scale".to_owned(), serde_json::json!(100)),
        ]);
        let reserve = billing
            .charge_ai_credits(
                user_id,
                None,
                10,
                "ai_reserve",
                &metadata,
                Some("user"),
                Some(&operation_id),
                &operation_id,
            )
            .map_err(super::error_text)?;
        assert!(reserve.ok);
        billing
            .settle_ai_operation_once(user_id, None, &operation_id, 2, &metadata)
            .map_err(super::error_text)?;

        let history = ChargeHistorySource::load(&mut billing, user_id, 10, None, "older")?;
        assert!(!history.groups.is_empty());
        assert!(!AdminCreditLogSource::load(&mut billing, 10)?.is_empty());

        let mut configs = ChatConfigRepository::new(&database_url);
        let previous =
            ChatConfigSource::get(&mut configs, &chat_id.to_string()).map_err(super::error_text)?;
        let mut changed = previous.clone();
        changed.language = "en".to_owned();
        let stored =
            ChatConfigSource::set_changed(&mut configs, &chat_id.to_string(), &previous, &changed)
                .map_err(super::error_text)?;
        assert_eq!(stored.language, "en");
        assert_eq!(
            ChatConfigSource::get(&mut configs, &chat_id.to_string())
                .map_err(super::error_text)?
                .language,
            "en"
        );
        let mut restored = stored;
        restored.language = previous.language.clone();
        let restored = ChatConfigSource::set(&mut configs, &chat_id.to_string(), &restored)
            .map_err(super::error_text)?;
        assert_eq!(restored.language, previous.language);
        assert_eq!(
            ChatConfigSource::get(&mut configs, &chat_id.to_string()).map_err(super::error_text)?,
            restored
        );
        Ok(())
    }

    #[test]
    fn weather_source_maps_the_typed_adapter_load() {
        let transport = WeatherTransportStub {
            response: RefCell::new(Some(Ok(WeatherHttpResponse {
                status_code: 200,
                body: r#"{"current":{"time":"2026-01-02T10:00"},"hourly":{"time":["2026-01-02T10:00"],"apparent_temperature":[19.5],"precipitation_probability":[20],"weather_code":[1],"cloud_cover":[30],"visibility":[15000]}}"#.to_owned(),
            }))),
        };
        let mut source = OpenMeteoWeatherSource {
            transport,
            cache: WeatherCacheStub,
        };
        let load = source.load("CABA", 1_767_345_000);
        assert_eq!(
            load.observation.map(|observation| observation.location),
            Some("Buenos Aires, Argentina".to_owned())
        );
        assert!(load.diagnostics.is_empty());
    }

    #[test]
    fn oil_source_loads_both_yahoo_contract_symbols() {
        let chart = |symbol: &str, price: f64| YahooHttpResponse {
            status_code: 200,
            body: format!(
                r#"{{"chart":{{"result":[{{"meta":{{"symbol":"{symbol}","instrumentType":"FUTURE","regularMarketPrice":{price},"chartPreviousClose":100,"currency":"USD"}}}}]}}}}"#
            ),
        };
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![Ok(chart("BZ=F", 98.15)), Ok(chart("CL=F", 95.45))]),
            search_responses: RefCell::default(),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooOilPriceSource {
            transport,
            cache: WeatherCacheStub,
        };
        let load = source.load(100);
        assert_eq!(load.brent.map(|quote| quote.price), Some(98.15));
        assert_eq!(load.wti.map(|quote| quote.price), Some(95.45));
        assert!(load.diagnostics.is_empty());
        assert_eq!(
            source
                .transport
                .charts
                .borrow()
                .iter()
                .map(|request| request.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["BZ=F", "CL=F"]
        );
        assert!(source.transport.searches.borrow().is_empty());
    }

    #[test]
    fn election_source_maps_cached_events_and_batch_live_prices() {
        let transport = PolymarketTransportStub {
            events: RefCell::new(Some(Ok(PolymarketHttpResponse {
                status_code: 200,
                body: r#"[{"title":"Election","slug":"election","liquidity":1000,"markets":[{"groupItemTitle":"A","outcomes":["Yes","No"],"outcomePrices":[0.4,0.6],"clobTokenIds":["a","a-no"]}]}]"#.to_owned(),
            }))),
            midpoints: RefCell::new(Some(Ok(PolymarketHttpResponse {
                status_code: 200,
                body: r#"{"a":"0.72"}"#.to_owned(),
            }))),
            requests: RefCell::default(),
        };
        let mut source = PolymarketElectionSource {
            transport,
            cache: WeatherCacheStub,
        };
        let load = source.load(100);
        assert_eq!(load.events.len(), 1);
        assert_eq!(load.live_prices.get("a"), Some(&0.72));
        assert!(load.diagnostics.is_empty());
        assert_eq!(source.transport.requests.borrow()[0].token_ids, ["a"]);
    }

    #[test]
    fn stock_source_resolves_a_multiword_company_as_one_quote() {
        let empty_chart = || {
            Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"chart":{"result":[]}}"#.to_owned(),
            })
        };
        let apple_chart = Ok(YahooHttpResponse {
            status_code: 200,
            body: r#"{"chart":{"result":[{"meta":{"symbol":"AAPL","regularMarketPrice":205.5,"chartPreviousClose":200,"currency":"USD"}}]}}"#.to_owned(),
        });
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![empty_chart(), empty_chart(), apple_chart]),
            search_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"quotes":[{"quoteType":"EQUITY","symbol":"AAPL"}]}"#.to_owned(),
            })]),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooStockPriceSource {
            yahoo_transport: transport,
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let load = source.load("Apple Inc.", 100);
        let quotes = load.quotes.unwrap_or_default();
        assert_eq!(quotes.len(), 1);
        assert_eq!(quotes[0].0, "Apple Inc.");
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.symbol.as_str()),
            Some("AAPL")
        );
        assert_eq!(
            source
                .yahoo_transport
                .charts
                .borrow()
                .iter()
                .map(|request| (request.symbol.as_str(), request.intraday))
                .collect::<Vec<_>>(),
            // The resolved quote also loads its intraday bars.
            [
                ("APPLE", false),
                ("INC.", false),
                ("AAPL", false),
                ("AAPL", true)
            ]
        );
        assert_eq!(
            source.yahoo_transport.searches.borrow()[0].query,
            "Apple Inc."
        );
    }

    #[test]
    fn stock_source_discovers_hyphenated_companies_but_keeps_hyphenated_tickers_exact() {
        let empty_chart = || {
            Ok::<YahooHttpResponse, YahooFailure>(YahooHttpResponse {
                status_code: 200,
                body: r#"{"chart":{"result":[]}}"#.to_owned(),
            })
        };
        let chart = |symbol: &str, name: &str, exchange: &str| {
            Ok::<YahooHttpResponse, YahooFailure>(YahooHttpResponse {
                status_code: 200,
                body: serde_json::json!({
                    "chart": {
                        "result": [{
                            "meta": {
                                "symbol": symbol,
                                "shortName": name,
                                "regularMarketPrice": 12.5,
                                "chartPreviousClose": 10,
                                "currency": "USD",
                                "exchangeName": exchange,
                            }
                        }]
                    }
                })
                .to_string(),
            })
        };
        let source = |charts, search_body: &str| YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(charts),
                search_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                    status_code: 200,
                    body: search_body.to_owned(),
                })]),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };

        let mut rolls_royce = source(
            vec![
                empty_chart(),
                chart("RR.L", "Rolls-Royce Holdings plc", "London"),
                chart("RYCEF", "Rolls-Royce Holdings plc", "OTC Markets"),
            ],
            r#"{"quotes":[
                {"quoteType":"EQUITY","symbol":"RR.L","longname":"Rolls-Royce Holdings plc","exchDisp":"London"},
                {"quoteType":"EQUITY","symbol":"RYCEF","longname":"Rolls-Royce Holdings plc","exchDisp":"OTC Markets"}
            ]}"#,
        );
        let rolls = rolls_royce.load_with_timeframe("Rolls-Royce", Some("1m"), 100);
        assert_eq!(
            rolls
                .quotes
                .as_ref()
                .into_iter()
                .flatten()
                .filter_map(|(_, quote)| quote.as_ref().map(|quote| quote.symbol.as_str()))
                .collect::<Vec<_>>(),
            ["RR.L", "RYCEF"]
        );
        assert_eq!(
            rolls_royce.yahoo_transport.searches.borrow()[0].query,
            "Rolls-Royce"
        );

        struct EmptyCrypto;
        impl bot_core::market_prices::CryptoMarketProvider for EmptyCrypto {
            fn listings(
                &mut self,
                _: &str,
            ) -> Result<Vec<bot_core::market_prices::CryptoAsset>, String> {
                Ok(Vec::new())
            }

            fn quotes(
                &mut self,
                _: &[String],
                _: &str,
                _: bool,
            ) -> Result<Vec<bot_core::market_prices::CryptoAsset>, String> {
                Ok(Vec::new())
            }
        }
        let mut unified_source = source(
            vec![
                empty_chart(),
                chart("RR.L", "Rolls-Royce Holdings plc", "London"),
                chart("RYCEF", "Rolls-Royce Holdings plc", "OTC Markets"),
            ],
            r#"{"quotes":[
                {"quoteType":"EQUITY","symbol":"RR.L","longname":"Rolls-Royce Holdings plc","exchDisp":"London"},
                {"quoteType":"EQUITY","symbol":"RYCEF","longname":"Rolls-Royce Holdings plc","exchDisp":"OTC Markets"}
            ]}"#,
        );
        let mut unified_stocks = super::UnifiedStocks {
            source: &mut unified_source,
            now_unix: 100,
            diagnostics: Vec::new(),
        };
        let mut crypto = EmptyCrypto;
        let unified = super::execute_market_price_command(
            "Rolls-Royce",
            bot_core::market_prices::MarketPriceCommand::Unified,
            Locale::En,
            &mut crypto,
            &mut unified_stocks,
        );
        let selection = unified.selection.must();
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            ["RR.L", "RYCEF"]
        );

        let mut berkshire = source(
            vec![
                empty_chart(),
                chart("BRK-A", "Berkshire Hathaway Inc.", "NYSE"),
                chart("BRK-B", "Berkshire Hathaway Inc.", "NYSE"),
            ],
            r#"{"quotes":[
                {"quoteType":"EQUITY","symbol":"BRK-A","longname":"Berkshire Hathaway Inc.","exchDisp":"NYSE"},
                {"quoteType":"EQUITY","symbol":"BRK-B","longname":"Berkshire Hathaway Inc.","exchDisp":"NYSE"}
            ]}"#,
        );
        let berkshire_load = berkshire.load_with_timeframe("Berkshire-Hathaway", Some("1m"), 100);
        assert_eq!(
            berkshire_load
                .quotes
                .as_ref()
                .into_iter()
                .flatten()
                .filter_map(|(_, quote)| quote.as_ref().map(|quote| quote.symbol.as_str()))
                .collect::<Vec<_>>(),
            ["BRK-A", "BRK-B"]
        );

        let mut ticker = source(
            vec![
                empty_chart(),
                chart("BRK-B", "Berkshire Hathaway Inc.", "NYSE"),
            ],
            r#"{"quotes":[
                {"quoteType":"EQUITY","symbol":"BRK-A","longname":"Berkshire Hathaway Inc.","exchDisp":"NYSE"},
                {"quoteType":"EQUITY","symbol":"BRK-B","longname":"Berkshire Hathaway Inc.","exchDisp":"NYSE"}
            ]}"#,
        );
        let ticker_load = ticker.load_with_timeframe("BRK-B", Some("1m"), 100);
        assert_eq!(
            ticker_load
                .quotes
                .as_ref()
                .into_iter()
                .flatten()
                .filter_map(|(_, quote)| quote.as_ref().map(|quote| quote.symbol.as_str()))
                .collect::<Vec<_>>(),
            ["BRK-B"]
        );
    }

    #[test]
    fn stock_source_preserves_multiple_yahoo_listings_for_selection() {
        let chart = |symbol: &str, name: &str, exchange: &str, currency: &str| {
            Ok(YahooHttpResponse {
                status_code: 200,
                body: serde_json::json!({
                    "chart": {
                        "result": [{
                            "meta": {
                                "symbol": symbol,
                                "shortName": name,
                                "regularMarketPrice": 12.5,
                                "chartPreviousClose": 10,
                                "currency": currency,
                                "exchangeName": exchange,
                            }
                        }]
                    }
                })
                .to_string(),
            })
        };
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![
                chart("RKHNF", "Rockhaven Resources Ltd.", "OTC Markets", "USD"),
                chart("RKH.L", "Rockhopper Exploration plc", "London", "GBp"),
                chart("RKHNF", "Rockhaven Resources Ltd.", "OTC Markets", "USD"),
            ]),
            search_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"quotes":[
                    {"quoteType":"EQUITY","symbol":"RKHNF","longname":"Rockhaven Resources Ltd.","exchDisp":"OTC Markets"},
                    {"quoteType":"EQUITY","symbol":"RKH.L","longname":"Rockhopper Exploration plc","exchDisp":"London"}
                ]}"#
                    .to_owned(),
            })]),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooStockPriceSource {
            yahoo_transport: transport,
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };

        let load = source.load_with_timeframe("rkh", Some("1m"), 100);
        let quotes = load.quotes.unwrap_or_default();
        assert_eq!(quotes.len(), 2);
        assert_eq!(quotes[0].0, "rkh");
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.symbol.as_str()),
            Some("RKH.L")
        );
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.exchange.as_str()),
            Some("London")
        );
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.asset_type.as_str()),
            Some("Equity")
        );
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.currency.as_str()),
            Some("GBp")
        );
        assert_eq!(
            quotes[1].1.as_ref().map(|quote| quote.symbol.as_str()),
            Some("RKHNF")
        );
    }

    #[test]
    fn stock_source_searches_the_ticker_of_an_exchange_qualified_query() {
        let chart = |symbol: &str, exchange: &str| {
            Ok(YahooHttpResponse {
                status_code: 200,
                body: serde_json::json!({
                    "chart": {"result": [{"meta": {
                        "symbol": symbol,
                        "regularMarketPrice": 230,
                        "chartPreviousClose": 200,
                        "currency": "USD",
                        "exchangeName": exchange,
                    }}]}
                })
                .to_string(),
            })
        };
        // Yahoo's search finds nothing for `TTWO:NASDAQ`, only for `TTWO`.
        let search = || {
            Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"quotes":[
                    {"quoteType":"EQUITY","symbol":"TTWO","longname":"Take-Two Interactive Software, Inc.","exchange":"NMS","exchDisp":"NASDAQ"},
                    {"quoteType":"EQUITY","symbol":"TTWO.MX","longname":"Take-Two Interactive Software, Inc.","exchange":"MEX","exchDisp":"Mexico"},
                    {"quoteType":"EQUITY","symbol":"TKE.F","longname":"Take-Two Interactive Software, Inc.","exchange":"FRA","exchDisp":"Frankfurt"}
                ]}"#
                .to_owned(),
            })
        };
        let source = |chart_responses| YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(chart_responses),
                search_responses: RefCell::new(vec![search()]),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let charted = |transport: &StockYahooTransportStub| {
            transport
                .charts
                .borrow()
                .iter()
                .filter(|request| !request.intraday)
                .map(|request| request.symbol.clone())
                .collect::<Vec<_>>()
        };

        for query in ["ttwo:nasdaq", "NASDAQ:TTWO"] {
            let mut nasdaq = source(vec![
                Ok(YahooHttpResponse {
                    status_code: 404,
                    body: String::new(),
                }),
                chart("TTWO", "NasdaqGS"),
            ]);
            let load = nasdaq.load_with_timeframe(query, Some("7d"), 1_800_000_000);
            assert_eq!(
                quote_symbols(&load),
                [(query.to_owned(), Some("TTWO".to_owned()))],
                "{query}"
            );
            assert_eq!(
                nasdaq.yahoo_transport.searches.borrow()[0].query,
                if query.starts_with('t') {
                    "ttwo"
                } else {
                    "TTWO"
                }
            );
            assert_eq!(charted(&nasdaq.yahoo_transport)[1..], ["TTWO"], "{query}");
        }

        // Two unknown sides: both readings are searched, and with no
        // listing on either "exchange" nothing is shown, not even TTWO.
        let mut unknown = source(vec![Err(YahooFailure::Request)]);
        unknown
            .yahoo_transport
            .search_responses
            .borrow_mut()
            .push(search());
        let load = unknown.load_with_timeframe("XYZ:TTWO", Some("7d"), 1_800_000_000);
        assert_eq!(quote_symbols(&load), [("XYZ:TTWO".to_owned(), None)]);
        assert_eq!(
            unknown
                .yahoo_transport
                .searches
                .borrow()
                .iter()
                .map(|request| request.query.as_str())
                .collect::<Vec<_>>(),
            ["XYZ", "TTWO"]
        );

        // A known exchange with no listing still finds every listing.
        let mut elsewhere = source(vec![
            Err(YahooFailure::Request),
            chart("TTWO", "NasdaqGS"),
            chart("TTWO.MX", "Mexico"),
            chart("TKE.F", "Frankfurt"),
        ]);
        let load = elsewhere.load_with_timeframe("TTWO:LSE", Some("7d"), 1_800_000_000);
        assert_eq!(load.quotes.map_or(0, |quotes| quotes.len()), 3);
        assert_eq!(
            charted(&elsewhere.yahoo_transport)[1..],
            ["TTWO", "TTWO.MX", "TKE.F"]
        );
    }

    #[test]
    fn stock_source_keeps_direct_bare_quote_when_discovery_fails() {
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"chart":{"result":[{"meta":{"symbol":"RKHNF","regularMarketPrice":12.5,"chartPreviousClose":10,"currency":"USD"}}]}}"#.to_owned(),
            })]),
            search_responses: RefCell::new(vec![
                Err(YahooFailure::Timeout),
                Err(YahooFailure::Connection),
            ]),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooStockPriceSource {
            yahoo_transport: transport,
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };

        let load = source.load_with_timeframe("rkh", Some("1m"), 100);
        let quotes = load.quotes.unwrap_or_default();
        assert_eq!(quotes.len(), 1);
        assert_eq!(
            quotes[0].1.as_ref().map(|quote| quote.symbol.as_str()),
            Some("RKHNF")
        );
        assert_eq!(source.yahoo_transport.searches.borrow().len(), 2);
    }

    #[test]
    fn stock_source_keeps_qualified_and_selected_symbols_exact() {
        let mut qualified_success = YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[{"meta":{"symbol":"RKH.L","regularMarketPrice":0.8,"chartPreviousClose":0.7,"currency":"GBp"}}]}}"#.to_owned(),
                })]),
                search_responses: RefCell::default(),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let exact = qualified_success.load_with_timeframe("RKH.L", Some("1m"), 100);
        assert_eq!(
            exact
                .quotes
                .as_ref()
                .and_then(|quotes| quotes[0].1.as_ref())
                .map(|quote| quote.symbol.as_str()),
            Some("RKH.L")
        );
        assert!(
            qualified_success
                .yahoo_transport
                .searches
                .borrow()
                .is_empty()
        );

        let mut qualified_failure = YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[]}}"#.to_owned(),
                })]),
                search_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"quotes":[{"quoteType":"EQUITY","symbol":"RKHNF","longname":"Rockhaven Resources Ltd."}]}"#.to_owned(),
                })]),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let failed = qualified_failure.load_with_timeframe("RKH.L", Some("1m"), 100);
        assert!(
            failed
                .quotes
                .as_ref()
                .and_then(|quotes| quotes[0].1.as_ref())
                .is_none()
        );
        assert_eq!(qualified_failure.yahoo_transport.searches.borrow().len(), 1);

        let mut selected_bare = YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[{"meta":{"symbol":"RKHNF","regularMarketPrice":12.5,"chartPreviousClose":10,"currency":"USD"}}]}}"#.to_owned(),
                })]),
                search_responses: RefCell::default(),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let selected = selected_bare.load_exact_with_timeframe("RKH", Some("1m"), 100);
        assert!(
            selected
                .quotes
                .as_ref()
                .and_then(|quotes| quotes[0].1.as_ref())
                .is_none()
        );
        assert!(
            selected
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("symbol mismatch"))
        );
        assert!(selected_bare.yahoo_transport.searches.borrow().is_empty());
    }

    #[test]
    fn stock_source_uses_requested_timeframe_for_quote_variation() -> Result<(), &'static str> {
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"chart":{"result":[{"meta":{"symbol":"RKHNF","regularMarketPrice":130,"chartPreviousClose":129,"currency":"USD"},"timestamp":[100,200],"indicators":{"quote":[{"open":[100,110],"high":[105,135],"low":[95,105],"close":[102,130],"volume":[10,20]}]}}]}}"#
                    .to_owned(),
            })]),
            search_responses: RefCell::default(),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooStockPriceSource {
            yahoo_transport: transport,
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        };
        let load = source.load_with_timeframe("RKHNF", Some("1m"), 1_800_000_000);
        let quote = load
            .quotes
            .and_then(|quotes| quotes.into_iter().next())
            .and_then(|(_, quote)| quote)
            .ok_or("missing ranged stock quote")?;
        assert!((quote.variation - 30.0).abs() < 1e-9);
        assert_eq!(
            source.yahoo_transport.charts.borrow()[0].window,
            Some((1_797_408_000, 1_800_000_000, "1h".to_owned()))
        );
        Ok::<(), &str>(())
    }

    #[test]
    fn stock_source_uses_finviz_pool_for_an_empty_query() {
        let chart = |symbol: &str, price: f64| {
            Ok(YahooHttpResponse {
                status_code: 200,
                body: format!(
                    r#"{{"chart":{{"result":[{{"meta":{{"symbol":"{symbol}","instrumentType":"FUTURE","regularMarketPrice":{price},"chartPreviousClose":100,"currency":"USD"}}}}]}}}}"#
                ),
            })
        };
        let transport = StockYahooTransportStub {
            chart_responses: RefCell::new(vec![chart("AAPL", 205.5), chart("MSFT", 150.0)]),
            search_responses: RefCell::default(),
            charts: RefCell::default(),
            searches: RefCell::default(),
        };
        let mut source = YahooStockPriceSource {
            yahoo_transport: transport,
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(Some(Ok(FinvizHttpResponse {
                    status_code: 200,
                    body: concat!(
                        r#"<div data-row-key="AAPL" role="row">"#,
                        r#"<div data-column-id="company" role="gridcell">Apple Inc</div></div>"#,
                        r#"<div data-row-key="MSFT" role="row">"#,
                        r#"<div data-column-id="company" role="gridcell">Microsoft Corp</div></div>"#
                    )
                    .to_owned(),
                }))),
            },
            cache: WeatherCacheStub,
        };
        let load = source.load("", 100);
        let quotes = load.quotes.unwrap_or_default();
        assert_eq!(quotes.len(), 2);
        assert!(quotes.iter().all(|(_, quote)| quote.is_some()));
        assert!(source.yahoo_transport.searches.borrow().is_empty());
    }

    fn stock_source(
        charts: Vec<Result<YahooHttpResponse, YahooFailure>>,
        searches: Vec<Result<YahooHttpResponse, YahooFailure>>,
    ) -> YahooStockPriceSource<StockYahooTransportStub, FinvizTransportStub, WeatherCacheStub> {
        YahooStockPriceSource {
            yahoo_transport: StockYahooTransportStub {
                chart_responses: RefCell::new(charts),
                search_responses: RefCell::new(searches),
                charts: RefCell::default(),
                searches: RefCell::default(),
            },
            finviz_transport: FinvizTransportStub {
                response: RefCell::new(None),
            },
            cache: WeatherCacheStub,
        }
    }

    fn yahoo_chart(symbol: &str) -> Result<YahooHttpResponse, YahooFailure> {
        Ok(YahooHttpResponse {
            status_code: 200,
            body: serde_json::json!({
                "chart": {"result": [{"meta": {
                    "symbol": symbol,
                    "regularMarketPrice": 12.5,
                    "chartPreviousClose": 10,
                    "currency": "USD"
                }}]}
            })
            .to_string(),
        })
    }

    fn quote_symbols(load: &crate::dispatcher::StockQuotesLoad) -> Vec<(String, Option<String>)> {
        load.quotes
            .iter()
            .flatten()
            .map(|(query, quote)| {
                (
                    query.clone(),
                    quote.as_ref().map(|quote| quote.symbol.clone()),
                )
            })
            .collect()
    }

    #[test]
    fn stock_source_rejects_empty_pools_blank_symbols_and_mismatched_charts() {
        let mut empty_pool = stock_source(Vec::new(), Vec::new());
        let load = empty_pool.load("  ", 100);
        assert_eq!(load.quotes, None);
        assert!(!load.diagnostics.is_empty());
        assert!(empty_pool.yahoo_transport.charts.borrow().is_empty());

        let mut blank = stock_source(Vec::new(), Vec::new());
        let load = blank.load_exact_with_timeframe(" $ ", Some("1m"), 100);
        assert_eq!(quote_symbols(&load), [(String::new(), None)]);
        assert!(load.diagnostics.is_empty());
        assert!(blank.yahoo_transport.charts.borrow().is_empty());

        let mut qualified = stock_source(vec![yahoo_chart("RKHNF")], Vec::new());
        let load = qualified.load_with_timeframe("RKH.L", Some("1m"), 100);
        assert_eq!(quote_symbols(&load), [("RKH.L".to_owned(), None)]);
        assert!(
            load.diagnostics
                .contains(&"Yahoo chart symbol mismatch requested=RKH.L returned=RKHNF".to_owned())
        );

        let mut candidate = stock_source(
            vec![
                Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[]}}"#.to_owned(),
                }),
                yahoo_chart("OTHER"),
            ],
            vec![Ok(YahooHttpResponse {
                status_code: 200,
                body: r#"{"quotes":[{"quoteType":"EQUITY","symbol":"RKHNF","longname":"Rockhaven Resources Ltd."}]}"#.to_owned(),
            })],
        );
        let load = candidate.load_with_timeframe("rkh", Some("1m"), 100);
        assert_eq!(quote_symbols(&load), [("rkh".to_owned(), None)]);
        assert!(
            load.diagnostics
                .contains(&"Yahoo chart symbol mismatch requested=RKHNF returned=OTHER".to_owned())
        );
    }

    #[test]
    fn stock_source_keeps_direct_quotes_when_the_full_query_finds_nothing() {
        let mut source = stock_source(
            vec![
                yahoo_chart("AAPL"),
                Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[]}}"#.to_owned(),
                }),
            ],
            Vec::new(),
        );
        let load = source.load_with_timeframe("AAPL zzzz", Some("1m"), 100);
        assert_eq!(
            quote_symbols(&load),
            [
                ("AAPL".to_owned(), Some("AAPL".to_owned())),
                ("zzzz".to_owned(), None)
            ]
        );
        assert_eq!(
            source
                .yahoo_transport
                .charts
                .borrow()
                .iter()
                .map(|request| request.symbol.as_str())
                .collect::<Vec<_>>(),
            ["AAPL", "ZZZZ"]
        );
        assert_eq!(
            source.yahoo_transport.searches.borrow()[0].query,
            "AAPL zzzz"
        );
    }

    #[test]
    fn provider_symbol_shapes_and_listing_identity_are_classified_exactly() {
        for (query, qualified) in [
            ("^GSPC", true),
            ("^", false),
            ("EURUSD=X", true),
            ("EUR=USD=X", false),
            ("=X", false),
            ("BRK-B", true),
            ("BRK-B-C", false),
            ("BERKSHIRE-B", false),
            ("RKH.L", true),
            ("$ ", false),
        ] {
            assert_eq!(
                super::is_qualified_symbol_query(query),
                qualified,
                "{query}"
            );
        }

        let quote = |symbol: &str, exchange: &str, asset_type: &str| bot_core::stocks::StockQuote {
            symbol: symbol.to_owned(),
            name: "Synthetic".to_owned(),
            price: 1.0,
            currency: "USD".to_owned(),
            exchange: exchange.to_owned(),
            asset_type: asset_type.to_owned(),
            variation: 0.0,
            change_window: bot_core::stocks::ChangeWindow::PreviousClose,
        };
        let unique = super::unique_discovered_quotes(vec![
            quote("EXM", "NASDAQ", "Equity"),
            quote("exm", "nasdaq", "equity"),
            quote("EXM", "XETRA", "Equity"),
            quote("EXM", "NASDAQ", "ETF"),
        ]);
        assert_eq!(
            unique
                .iter()
                .map(|quote| (quote.exchange.as_str(), quote.asset_type.as_str()))
                .collect::<Vec<_>>(),
            [("NASDAQ", "Equity"), ("XETRA", "Equity"), ("NASDAQ", "ETF")]
        );
    }

    #[test]
    fn market_charts_require_a_verified_target_and_price_history() {
        use crate::dispatcher::MarketPriceSource;

        let mut source = super::NativeMarketPriceSource {
            transport: MarketTransportStub {
                responses: RefCell::new(Vec::new()),
                requests: RefCell::new(Vec::new()),
            },
            cache: WeatherCacheStub,
            api_key: "synthetic-key".to_owned(),
            stocks: stock_source(vec![yahoo_chart("EXM-USD")], Vec::new()),
        };
        let mut chart = bot_core::market_prices::MarketChart {
            timeframe: None,
            symbol: "EXM".to_owned(),
            name: "Synthetic Asset".to_owned(),
            yahoo_symbol: "  ".to_owned(),
            token: None,
            candidate: None,
        };
        assert_eq!(
            source
                .render_chart(&chart, 1_700_000_000, -3)
                .err()
                .as_deref(),
            Some("no verified market chart target")
        );
        assert!(source.stocks.yahoo_transport.charts.borrow().is_empty());

        chart.yahoo_symbol = "EXM-USD".to_owned();
        assert_eq!(
            source
                .render_chart(&chart, 1_700_000_000, -3)
                .err()
                .as_deref(),
            Some("historical chart data unavailable")
        );
        // The quote text's own loads: the daily quote and the intraday bars.
        // Without a 24-hour change, the chart loads 24 hours of 1-minute bars,
        // retried once when they fail.
        let requests = source
            .stocks
            .yahoo_transport
            .charts
            .borrow()
            .iter()
            .map(|request| (request.intraday, request.window.clone()))
            .collect::<Vec<_>>();
        let day = Some((1_699_913_580, 1_700_000_000, "1m".to_owned()));
        assert_eq!(
            requests,
            vec![
                (false, None),
                (true, None),
                (false, day.clone()),
                (false, day)
            ]
        );
        // A timeframe chart with a quote but no history fails the same way.
        source
            .stocks
            .yahoo_transport
            .chart_responses
            .borrow_mut()
            .push(yahoo_chart("EXM-USD"));
        chart.timeframe = Some("7d".to_owned());
        assert_eq!(
            source
                .render_chart(&chart, 1_700_000_000, -3)
                .err()
                .as_deref(),
            Some("historical chart data unavailable")
        );
    }

    #[test]
    fn link_replacement_keeps_links_without_embeddable_previews() {
        let mut source = super::NativeLinkReplacementSource {
            transport: LinkPreviewTransportStub,
            context_transport: LinkPreviewTransportStub,
            context_resolver: PublicResolverStub,
            context_fetch: NoFetchStub,
        };
        let text = "see https://www.instagram.com/p/plain/";
        let load = crate::dispatcher::LinkReplacementSource::load(&mut source, text, 1_700_000_000);
        assert!(!load.replacement.changed);
        assert_eq!(load.replacement.text, text);
        assert_eq!(load.context, None);
        assert_eq!(load.oversized_video, None);
    }

    #[test]
    fn dollar_market_wrapper_renders_quotes_and_stores_the_hourly_snapshot() {
        use crate::dispatcher::DollarMarketSource;

        struct DollarQuotes;
        impl bot_adapters::dollar::DollarTransport for DollarQuotes {
            fn get(
                &self,
            ) -> Result<
                bot_adapters::dollar::HttpResponse,
                bot_adapters::dollar::TransportFailureKind,
            > {
                Ok(bot_adapters::dollar::HttpResponse {
                    status_code: 200,
                    body: r#"{"oficial":{"price":1420,"variation":2},"blue":{"ask":1430,"variation":6}}"#
                        .to_owned(),
                })
            }

            fn get_daily_history(
                &self,
            ) -> Result<
                bot_adapters::dollar::HttpResponse,
                bot_adapters::dollar::TransportFailureKind,
            > {
                Ok(bot_adapters::dollar::HttpResponse {
                    status_code: 200,
                    body: r#"[{"casa":"oficial","compra":700,"venta":710,"fecha":"2024-08-30"}]"#
                        .to_owned(),
                })
            }
        }

        let mut source = super::CriptoYaDollarMarketSource {
            transport: DollarQuotes,
            bcra_transport: BcraTransportStub,
            cache: WeatherCacheStub,
        };
        let load = source.load(6, Locale::En, 1_700_000_000);
        let text = load.text.unwrap_or_default();
        assert!(text.contains("Official: 1,420"), "{text}");
        assert!(text.contains("Blue: 1,430"), "{text}");
        assert!(
            load.diagnostics
                .iter()
                .all(|item| !item.contains("dollar history"))
        );

        // A year back comes from the daily closes: 2025-08-30 vs 2024-08-30.
        let load = source.load(8_760, Locale::En, 1_756_555_200);
        let text = load.text.unwrap_or_default();
        assert!(text.starts_with("Dollar in pesos, 1y change"), "{text}");
        assert!(text.contains("Official: 1,420 (+100%)"), "{text}");
        assert!(text.lines().any(|line| line == "Blue: 1,430"), "{text}");
    }

    #[test]
    fn telegram_action_sink_routes_stream_edits_to_delivery_or_direct_edits() {
        let mut direct = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":true}"#),
            "synthetic-token",
        );
        assert_eq!(
            direct.enqueue_stream_edit(stream_edit(7, 80, "draft")),
            Ok(true)
        );
        assert_eq!(
            direct.finalize_stream_edit(stream_edit(7, 80, "final")),
            Ok(false)
        );
        direct.cancel_stream_edits(ChatId(7), MessageId(80));
        assert_eq!(
            direct
                .transport
                .requests
                .borrow()
                .iter()
                .map(|request| request.endpoint.as_str())
                .collect::<Vec<_>>(),
            ["editMessageText", "editMessageText"]
        );

        let (delivery, state, receiver) = stream_delivery_fixture();
        let mut streamed = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":true}"#),
            "synthetic-token",
        )
        .with_stream_delivery(delivery);
        let key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        assert_eq!(
            streamed.enqueue_stream_edit(stream_edit(7, 80, "draft")),
            Ok(true)
        );
        assert!(super::lock_unpoisoned(&state).pending.contains_key(&key));
        streamed.cancel_stream_edits(ChatId(7), MessageId(80));
        assert!(!super::lock_unpoisoned(&state).pending.contains_key(&key));

        drop(receiver);
        assert_eq!(
            streamed.finalize_stream_edit(stream_edit(7, 80, "final")),
            Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Request
            ))
        );
        assert!(super::lock_unpoisoned(&state).pending.is_empty());
        assert!(streamed.transport.requests.borrow().is_empty());
    }

    #[test]
    fn telegram_stream_delivery_worker_reports_malformed_edit_responses() {
        let (completed, completed_receiver) = mpsc::channel();
        let malformed = || {
            Ok(HttpResponse {
                status_code: 200,
                body: "not json".to_owned(),
            })
        };
        let transport = StreamDeliveryTransport {
            responses: Arc::new(Mutex::new(vec![malformed(), malformed()])),
            requests: Arc::new(Mutex::new(Vec::new())),
            completed,
        };
        let requests = Arc::clone(&transport.requests);
        let draft_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let final_key = super::TelegramStreamKey {
            chat_id: 8,
            message_id: 81,
        };
        let (final_sender, final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        let state = Arc::new(Mutex::new(super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([
                (
                    draft_key,
                    super::PendingTelegramStreamEdit {
                        key: draft_key,
                        action: stream_edit(7, 80, "draft"),
                        final_response: None,
                    },
                ),
                (
                    final_key,
                    super::PendingTelegramStreamEdit {
                        key: final_key,
                        action: stream_edit(8, 81, "final"),
                        final_response: Some(final_sender),
                    },
                ),
            ]),
            order: std::collections::VecDeque::from([draft_key, final_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::new(),
            thinking: std::collections::HashMap::new(),
        }));
        let (wake, receiver) = mpsc::channel();
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            super::run_telegram_stream_delivery_worker(
                transport,
                "synthetic-token".to_owned(),
                TelegramDeliveryCoordinator::default(),
                receiver,
                worker_state,
            );
        });

        assert!(wake.send(()).is_ok());
        assert_eq!(
            final_receiver.recv_timeout(Duration::from_secs(1)),
            Ok(Err(TelegramActionSinkError::Adapter(
                bot_adapters::telegram_actions::ActionError::InvalidResponse
            )))
        );
        for _ in 0..2 {
            assert!(
                completed_receiver
                    .recv_timeout(Duration::from_secs(1))
                    .is_ok()
            );
        }
        drop(wake);
        assert!(worker.join().is_ok());
        assert_eq!(
            requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            2
        );
        assert!(super::lock_unpoisoned(&state).pending.is_empty());
    }

    #[test]
    fn telegram_delivery_locks_are_shared_per_chat_and_pruned_once_released() {
        let coordinator = TelegramDeliveryCoordinator::default();
        let held = coordinator.delivery_lock(1);
        assert!(Arc::ptr_eq(&held, &coordinator.delivery_lock(1)));
        for chat_id in
            2..=i64::try_from(super::TELEGRAM_DELIVERY_LOCK_CLEANUP_THRESHOLD).unwrap_or(i64::MAX)
        {
            drop(coordinator.delivery_lock(chat_id));
        }
        assert_eq!(
            super::lock_unpoisoned(&coordinator.locks).len(),
            super::TELEGRAM_DELIVERY_LOCK_CLEANUP_THRESHOLD
        );
        let fresh = coordinator.delivery_lock(-5);
        let locks = super::lock_unpoisoned(&coordinator.locks);
        assert_eq!(locks.len(), 2);
        assert!(locks.contains_key(&1) && locks.contains_key(&-5));
        drop(locks);
        drop((held, fresh));
    }

    #[test]
    fn poisoned_delivery_state_stays_usable() {
        let state = Arc::new(Mutex::new(7));
        assert_eq!(*super::lock_unpoisoned(&state), 7);
        let poisoner = Arc::clone(&state);
        let joined = thread::spawn(move || {
            let _guard = poisoner.lock();
            std::panic::resume_unwind(Box::new("synthetic delivery panic"));
        })
        .join();
        assert!(joined.is_err());
        assert!(state.is_poisoned());
        assert_eq!(*super::lock_unpoisoned(&state), 7);
    }

    #[test]
    fn system_random_source_covers_whole_byte_ranges_and_rejects_inverted_ones() {
        let mut random = SystemRandomSource;
        for _ in 0..64 {
            assert!(
                random
                    .inclusive_integer(&BigInt::from(0_u8), &BigInt::from(199_u8))
                    .is_ok_and(|value| value >= BigInt::from(0_u8) && value <= BigInt::from(199_u8))
            );
        }
        assert_eq!(
            random.inclusive_integer(&BigInt::from(3_u8), &BigInt::from(1_u8)),
            Err(SystemRandomError::EmptyRange)
        );
    }

    type ScriptedRedisServer = thread::JoinHandle<Result<Vec<Vec<String>>, String>>;

    /// Serves one scripted Redis conversation per accepted connection and
    /// returns every command it received.
    fn scripted_redis_server(
        connections: Vec<Vec<(&'static str, &'static [u8])>>,
    ) -> std::io::Result<(u16, ScriptedRedisServer)> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<Vec<Vec<String>>, String> {
            let mut commands = Vec::new();
            for script in connections {
                let (stream, _) = listener.accept().map_err(super::error_text)?;
                let mut reader = BufReader::new(stream);
                for (expected, reply) in script {
                    let command = read_command(&mut reader).map_err(super::error_text)?;
                    assert_eq!(command.first().map(String::as_str), Some(expected));
                    reader
                        .get_mut()
                        .write_all(reply)
                        .map_err(super::error_text)?;
                    commands.push(command);
                }
            }
            Ok(commands)
        });
        Ok((port, server))
    }

    #[test]
    fn group_authorizer_keeps_cache_and_lookup_failures_as_diagnostics()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let servers = scripted_redis_server(vec![
            vec![("GET", b"-ERR synthetic read failure\r\n")],
            vec![("SETEX", b"-ERR synthetic write failure\r\n")],
        ]);
        let (port, server) = servers?;
        let mut authorizer = TelegramGroupAuthorizer::new(
            transport(
                400,
                r#"{"ok":false,"description":"synthetic lookup refusal"}"#,
            ),
            "token",
            &RedisEndpoint {
                host: "127.0.0.1".to_owned(),
                port,
                password: None,
            },
        );
        let decision = authorizer.authorize("-42", "7");
        assert!(!decision.is_admin);
        assert_eq!(decision.diagnostics.len(), 3);
        assert!(decision.diagnostics[0].starts_with("chat-admin cache read:"));
        assert!(decision.diagnostics[0].contains("synthetic read failure"));
        assert_eq!(decision.diagnostics[1], "synthetic lookup refusal");
        assert!(decision.diagnostics[2].starts_with("chat-admin cache write:"));
        assert!(decision.diagnostics[2].contains("synthetic write failure"));
        let commands = server.join().must()?;
        assert_eq!(
            commands[1].get(3).map(String::as_str),
            Some(r#"{"is_admin":false}"#)
        );
        Ok(())
    }

    #[test]
    fn redis_command_state_surfaces_each_write_failure_and_skips_absent_plans()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let servers = scripted_redis_server(vec![vec![
            ("FT.CREATE", b"-Index already exists\r\n"),
            ("EVAL", b"-ERR synthetic history failure\r\n"),
            ("EVAL", b":1\r\n"),
            ("MULTI", b"+OK\r\n"),
            ("HSET", b"-ERR synthetic member failure\r\n"),
            ("EXPIRE", b"+QUEUED\r\n"),
            ("EXEC", b"-EXECABORT Transaction discarded\r\n"),
            ("EVAL", b":1\r\n"),
            ("EVAL", b"-ERR synthetic outgoing failure\r\n"),
            ("EVAL", b":1\r\n"),
            ("SETEX", b"-ERR synthetic metadata failure\r\n"),
            ("EVAL", b":1\r\n"),
        ]]);
        let (port, server) = servers?;
        let mut state = RedisCommandState::new(&RedisEndpoint {
            host: "127.0.0.1".to_owned(),
            port,
            password: None,
        })?;
        let incoming = |is_group| {
            prepare_incoming_command_state(IncomingCommandState {
                chat_id: ChatId(-42),
                message_id: MessageId(7),
                user_id: UserId(88),
                first_name: Some("Synthetic"),
                username: Some("tester"),
                is_bot: false,
                text: "/time",
                is_group,
                timestamp: 1_672_531_200,
            })
        };
        let outgoing = |sent_message_id| {
            prepare_outgoing_command_state(OutgoingCommandState {
                chat_id: ChatId(-42),
                incoming_message_id: MessageId(7),
                sent_message_id,
                text: "1672531200",
                command: "/time",
                timestamp: 1_672_531_200,
            })
        };

        let group = incoming(true)?;
        assert!(
            state
                .record_incoming(&group)
                .is_err_and(|error| error.to_string().contains("synthetic history failure"))
        );
        assert!(state.record_incoming(&group).is_err());
        let private = incoming(false)?;
        assert!(private.member.is_none());
        state.record_incoming(&private)?;

        let answered = outgoing(Some(MessageId(99)))?;
        assert!(
            state
                .record_outgoing(&answered)
                .is_err_and(|error| error.to_string().contains("synthetic outgoing failure"))
        );
        assert!(
            state
                .record_outgoing(&answered)
                .is_err_and(|error| error.to_string().contains("synthetic metadata failure"))
        );
        let unsent = outgoing(None)?;
        assert!(unsent.metadata.is_none());
        state.record_outgoing(&unsent)?;

        let commands = server.join().must()?;
        assert_eq!(commands.len(), 12);
        assert_eq!(
            commands[4].get(1).map(String::as_str),
            Some("chat_members:-42")
        );
        assert_eq!(
            commands[10].get(1).map(String::as_str),
            Some("bot_message_meta:-42:99")
        );
        Ok(())
    }

    #[test]
    fn read_only_billing_still_loads_balances_and_reports_the_onboarding_grant()
    -> Result<(), String> {
        use crate::dispatcher::BillingBalanceSource;

        let Some(db) = db_env() else { return Ok(()) };
        bot_adapters::billing_schema::BillingSchemaRepository::new(&db)
            .ensure_schema()
            .map_err(super::error_text)?;
        let separator = if db.contains('?') { '&' } else { '?' };
        let read_only = format!("{db}{separator}options=-c%20default_transaction_read_only%3Don");
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(super::error_text)?
            .as_nanos();
        let suffix = i64::try_from(nonce % 100_000_000).map_err(super::error_text)?;
        let user_id = 7_310_000_000_000_i64 + suffix;
        let mut billing = BillingRepository::new(&read_only);
        let balances = BillingBalanceSource::load(&mut billing, user_id, None)?;
        assert_eq!(balances.user_balance, 0);
        assert_eq!(balances.chat_balance, None);
        assert_eq!(balances.diagnostics.len(), 1);
        assert!(
            balances.diagnostics[0]
                .starts_with(&format!("billing onboarding grant user_id={user_id}:"))
        );
        Ok(())
    }

    #[test]
    fn production_task_tool_uses_configured_pricing_and_falls_back_to_first_names()
    -> Result<(), String> {
        use crate::chat_tool_loop::NativeToolRuntime;
        use crate::dispatcher::AdminCreditSink;

        let Some(ep) = redis_env() else { return Ok(()) };
        let Some(db) = db_env() else { return Ok(()) };
        bot_adapters::billing_schema::BillingSchemaRepository::new(&db)
            .ensure_schema()
            .map_err(super::error_text)?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(super::error_text)?
            .as_nanos();
        let suffix = i64::try_from(nonce % 100_000_000).map_err(super::error_text)?;
        let user_id = 7_320_000_000_000_i64 + suffix;
        let chat_id = -7_330_000_000_000_i64 - suffix;
        let mut billing = BillingRepository::new(&db);
        AdminCreditSink::mint(&mut billing, user_id, 1_000_000, &fresh_op())?;
        let input = AiConversationInput {
            chat_id: ChatId(chat_id),
            message_id: MessageId(7),
            chat_type: "supergroup".to_owned(),
            chat_title: "Synthetic chat".to_owned(),
            sender_id: UserId(user_id),
            sender_first_name: "Synthetic First".to_owned(),
            sender_username: String::new(),
            sender_is_bot: false,
            message_text: "remind me".to_owned(),
            command: String::new(),
            reply_to_message_id: None,
            reply_context: None,
            has_reply: false,
            visual_media_kind: None,
            audio_media_kind: None,
            photo_file_id: None,
            audio_file_id: None,
            audio_duration_seconds: None,
            locale: Locale::En,
            timezone_offset_hours: -3,
            creditless_limit: crate::ai_dispatch::CreditlessLimit::Group(10),
            group_pays_first: false,
            chat_model: ChatModel::Standard,
            image_models: SelectedImageModels::default(),
            timestamp: 1_700_000_000,
            spontaneous: false,
            link_context: None,
            link_image: LinkImage::None,
        };
        let arguments = serde_json::json!({"text": "synthetic reminder", "delay_seconds": 3600});

        let pricing = OpenRouterPricingCache::new("", "https://openrouter.invalid")
            .map_err(super::error_text)?;
        let mut priced = super::ProductionToolFactory::new(&ep, &db, None, None)
            .with_openrouter_pricing(Arc::new(pricing));
        let result = priced
            .create(&input)?
            .execute("task_set", &arguments, "synthetic-call");
        assert_eq!(
            result.output,
            "I could not calculate the task cost. Try again"
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("OpenRouter pricing lookup failed"))
        );

        let mut factory = super::ProductionToolFactory::new(&ep, &db, None, None);
        let result = factory
            .create(&input)?
            .execute("task_set", &arguments, "synthetic-call");
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let store =
            bot_adapters::redis_task_store::RedisTaskStore::new(&ep).map_err(super::error_text)?;
        let tasks = store
            .list_chat_tasks(&chat_id.to_string())
            .map_err(super::error_text)?;
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].task.user_name, "Synthetic First");
        assert_eq!(tasks[0].task.user_id, Some(user_id));
        assert!(
            store
                .cancel_task(tasks[0].task.id.as_str(), &chat_id.to_string())
                .map_err(super::error_text)?
        );

        // The uncensored model needs no catalog, so both a message and a task
        // run of a chat that picked it can price a new task.
        let uncensored = AiConversationInput {
            chat_model: ChatModel::Uncensored,
            ..input
        };
        let mut from_message = priced.create(&uncensored)?;
        let mut from_task = crate::native_ai::TaskToolFactory::create(
            &mut priced,
            &tasks[0].task,
            ChatModels::from_chat(ChatModel::Uncensored),
            "synthetic",
        )?;
        for (tools, text) in [
            (&mut from_message as &mut dyn NativeToolRuntime, "first"),
            (from_task.as_mut(), "second"),
        ] {
            let arguments = serde_json::json!({"text": text, "delay_seconds": 3600});
            let result = tools.execute("task_set", &arguments, "synthetic-call");
            assert!(result.output.starts_with("Task scheduled"), "{result:?}");
        }
        let tasks = store
            .list_chat_tasks(&chat_id.to_string())
            .map_err(super::error_text)?;
        assert_eq!(tasks.len(), 2);
        for task in tasks {
            store
                .cancel_task(task.task.id.as_str(), &chat_id.to_string())
                .map_err(super::error_text)?;
        }
        Ok(())
    }

    #[test]
    fn tool_transport_failures_name_the_tool() {
        assert_eq!(super::tool_transport("Synthetic", Ok::<u8, ()>(7)), Ok(7));
        assert_eq!(
            super::tool_transport("Synthetic", Err::<u8, _>("no TLS backend")),
            Err(r#"Synthetic tool transport: "no TLS backend""#.to_owned())
        );
    }

    #[test]
    fn billing_ports_reject_values_outside_the_persistent_ranges_before_querying() {
        use crate::dispatcher::{AdminCreditLogSource, AdminCreditSink, ChargeHistorySource};

        // Nothing listens here: every rejection happens before a connection.
        let mut billing = BillingRepository::new("postgresql://synthetic@127.0.0.1:1/unused");
        assert_eq!(
            AdminCreditSink::mint(&mut billing, 7, i64::MAX, &fresh_op()),
            Err("admin credit amount exceeds the persistent range".to_owned())
        );
        assert_eq!(
            AdminCreditLogSource::load(&mut billing, usize::MAX).err(),
            Some("creditlog limit is too large".to_owned())
        );
        assert_eq!(
            ChargeHistorySource::load(&mut billing, 7, usize::MAX, None, "older").err(),
            Some("charge history limit exceeds the query range".to_owned())
        );
    }

    #[test]
    fn stock_source_adds_full_query_listings_without_repeating_direct_quotes() {
        let mut source = stock_source(
            vec![
                yahoo_chart("AAPL"),
                Ok(YahooHttpResponse {
                    status_code: 200,
                    body: r#"{"chart":{"result":[]}}"#.to_owned(),
                }),
                yahoo_chart("AAPL"),
            ],
            vec![Ok(YahooHttpResponse {
                status_code: 200,
                body:
                    r#"{"quotes":[{"quoteType":"EQUITY","symbol":"AAPL","longname":"Apple Inc."}]}"#
                        .to_owned(),
            })],
        );
        let load = source.load_with_timeframe("AAPL Inc", Some("1m"), 100);
        assert_eq!(
            quote_symbols(&load),
            [("AAPL".to_owned(), Some("AAPL".to_owned()))]
        );
        assert_eq!(
            source.yahoo_transport.searches.borrow()[0].query,
            "AAPL Inc"
        );
        assert_eq!(source.yahoo_transport.charts.borrow().len(), 3);
    }

    #[test]
    fn telegram_stream_delivery_waits_for_the_earliest_final_retry_or_throttled_chat() {
        let final_key = super::TelegramStreamKey {
            chat_id: 7,
            message_id: 80,
        };
        let (final_sender, _final_receiver) =
            mpsc::channel::<Result<bool, TelegramActionSinkError>>();
        let mut state = super::TelegramStreamDeliveryState {
            pending: std::collections::HashMap::from([(
                final_key,
                super::PendingTelegramStreamEdit {
                    key: final_key,
                    action: stream_edit(7, 80, "final"),
                    final_response: Some(final_sender),
                },
            )]),
            order: std::collections::VecDeque::from([final_key]),
            last_intermediate_edit: std::collections::HashMap::new(),
            rate_limited_until: std::collections::HashMap::new(),
            final_retries: std::collections::HashMap::from([(
                final_key,
                super::TelegramStreamFinalRetry {
                    attempts: 1,
                    retry_at: Instant::now() + Duration::from_secs(5),
                },
            )]),
            thinking: std::collections::HashMap::from([(
                super::TelegramStreamKey {
                    chat_id: 8,
                    message_id: 81,
                },
                super::TelegramStreamThinkingAnimation {
                    text: "Pensando".to_owned(),
                    frame: 1,
                    next_frame_at: Instant::now() + Duration::from_secs(30),
                },
            )]),
        };
        assert!(matches!(
            state.take_next(),
            super::TelegramStreamDeliveryDecision::Wait(wait)
                if wait > Duration::from_secs(4) && wait <= Duration::from_secs(5)
        ));
        assert_eq!(state.order, [final_key]);

        let first = super::TelegramStreamKey {
            chat_id: 9,
            message_id: 1,
        };
        let second = super::TelegramStreamKey {
            chat_id: 10,
            message_id: 2,
        };
        let mut throttled = super::TelegramStreamDeliveryState::default();
        for key in [first, second] {
            throttled.order.push_back(key);
            throttled.pending.insert(
                key,
                super::PendingTelegramStreamEdit {
                    key,
                    action: stream_edit(key.chat_id, key.message_id, "draft"),
                    final_response: None,
                },
            );
        }
        throttled.pause_intermediate_edits(9, Duration::from_secs(20));
        throttled.pause_intermediate_edits(10, Duration::from_secs(3));
        assert_eq!(throttled.rate_limited_until.len(), 2);
        assert!(matches!(
            throttled.take_next(),
            super::TelegramStreamDeliveryDecision::Wait(wait)
                if wait > Duration::from_secs(2) && wait <= Duration::from_secs(3)
        ));
        assert_eq!(throttled.order, [first, second]);
    }

    #[test]
    fn telegram_stream_finalize_reports_a_discarded_final_as_undeliverable() {
        let (delivery, state, wake_receiver) = stream_delivery_fixture();
        let final_delivery = delivery.clone();
        let finalize = thread::spawn(move || final_delivery.finalize(stream_edit(7, 80, "final")));
        assert!(wake_receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        super::lock_unpoisoned(&state).pending.clear();
        assert_eq!(
            finalize.join().must(),
            Err(TelegramActionSinkError::Transport(
                TransportFailureKind::Request
            ))
        );
    }

    #[test]
    fn action_sink_delivers_ephemeral_messages_without_public_fallback() {
        let mut sink = TelegramActionSink::new(
            transport(200, r#"{"ok":true,"result":{"ephemeral_message_id":71}}"#),
            "synthetic",
        );
        assert!(
            sink.execute(TelegramAction::Ephemeral {
                receiver_user_id: 42,
                ephemeral_message_id: None,
                callback_query_id: None,
                reply_to_ephemeral_message_id: None,
                action: Box::new(TelegramAction::SendMessage(SendMessage::new(
                    ChatId(-7),
                    "personal menu"
                )))
            })
            .is_ok()
        );
    }

    #[test]
    fn screenshots_are_offered_only_with_a_browser() -> crate::test_env::TestResult {
        use crate::tool_requests::ExternalToolServices;
        let context = super::MediaToolContext {
            chat_id: -100,
            reply_to_message_id: None,
            locale: Locale::En,
        };
        let budget = super::MediaBudget::default();
        let without = super::media_executors(
            super::ExternalToolbox::new(Locale::En),
            "synthetic-token",
            (context, &budget),
            None,
        )?;
        assert!(without.is_available(super::NativeTool::SendMedia));
        assert!(!without.is_available(super::NativeTool::PageScreenshot));
        let with = super::media_executors(
            super::ExternalToolbox::new(Locale::En),
            "synthetic-token",
            (context, &budget),
            bot_adapters::browser::shared_renderer(),
        )?;
        assert!(with.is_available(super::NativeTool::PageScreenshot));
        Ok(())
    }
}
