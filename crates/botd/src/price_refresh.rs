//! Periodic refresh of the persistent market caches.

use std::fmt::Debug;

use bot_adapters::bcra::{BcraTransport, ReqwestBcraTransport, load_dollar_references};
use bot_adapters::coinmarketcap::{
    CoinMarketCapMarketTransport, ReqwestCoinMarketCapTransport, refresh_market_snapshot,
};
use bot_adapters::dollar::{
    DollarCache, DollarTransport, ReqwestDollarTransport, refresh_dollar_snapshot,
};
use bot_adapters::redis_connection::RedisEndpoint;
use bot_adapters::redis_json_cache::RedisJsonCache;
use bot_adapters::request_cache::RequestCache;
use bot_adapters::yahoo_finance::{
    ReqwestYahooFinanceTransport, YahooFinanceTransport, YahooQuoteLoad, load_quote,
};

use crate::background::BackgroundWorker;
use crate::failure_streak::FailureStreaks;

/// What a job could not refresh, and why.
type RefreshFailures = Vec<(&'static str, String)>;

trait PriceRefreshJob: Send {
    fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures;
}

/// Refreshes the persistent CriptoYa dollar snapshot.
struct DollarJob<Transport, Cache> {
    transport: Transport,
    cache: Cache,
}

impl<Transport, Cache> PriceRefreshJob for DollarJob<Transport, Cache>
where
    Transport: DollarTransport + Send,
    Cache: DollarCache + Send,
{
    fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures {
        failures([(
            "dollar refresh",
            refresh_dollar_snapshot(&self.transport, &mut self.cache, now_epoch_seconds),
        )])
    }
}

/// Refreshes the CoinMarketCap listing snapshot for one quote currency.
struct CryptoJob<Transport, Cache> {
    transport: Transport,
    cache: Cache,
    api_key: String,
    currency: &'static str,
}

impl<Transport, Cache> PriceRefreshJob for CryptoJob<Transport, Cache>
where
    Transport: CoinMarketCapMarketTransport + Send,
    Cache: RequestCache + Send,
{
    fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures {
        failures([(
            "CoinMarketCap refresh",
            refresh_market_snapshot(
                &self.transport,
                &mut self.cache,
                &self.api_key,
                self.currency,
                now_epoch_seconds,
            ),
        )])
    }
}

/// Refreshes the Brent and WTI benchmark quotes.
struct OilJob<Transport, Cache> {
    transport: Transport,
    cache: Cache,
}

/// Refreshes the BCRA references used by `/dolar`, including its TCRM history.
struct BcraJob<Transport, Cache> {
    transport: Transport,
    cache: Cache,
}

impl<Transport, Cache> PriceRefreshJob for BcraJob<Transport, Cache>
where
    Transport: BcraTransport + Send,
    Cache: RequestCache + Send,
{
    fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures {
        let load = load_dollar_references(&self.transport, &mut self.cache, now_epoch_seconds);
        // BCRA serves the ITCRM workbook from another site than its API.
        failures([
            ("BCRA dollar references refresh", load.diagnostics),
            ("ITCRM refresh", load.itcrm_diagnostics),
        ])
    }
}

impl<Transport, Cache> PriceRefreshJob for OilJob<Transport, Cache>
where
    Transport: YahooFinanceTransport + Send,
    Cache: RequestCache + Send,
{
    fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures {
        let (transport, cache) = (&self.transport, &mut self.cache);
        refresh_oil(|symbol| load_quote(transport, cache, symbol, now_epoch_seconds))
    }
}

struct NamedJob {
    name: &'static str,
    job: Box<dyn PriceRefreshJob>,
}

impl NamedJob {
    const fn new(name: &'static str, job: Box<dyn PriceRefreshJob>) -> Self {
        Self { name, job }
    }
}

/// Runs every refresh even when an earlier provider or cache fails.
pub struct PriceCacheRefreshWorker {
    jobs: Vec<NamedJob>,
    failures: FailureStreaks,
}

impl PriceCacheRefreshWorker {
    const fn new(jobs: Vec<NamedJob>) -> Self {
        Self {
            jobs,
            failures: FailureStreaks::new(),
        }
    }
}

impl BackgroundWorker for PriceCacheRefreshWorker {
    fn run_once(&mut self, now_epoch_seconds: i64) -> Result<(), String> {
        let failures = self
            .jobs
            .iter_mut()
            .flat_map(|job| {
                let name = job.name;
                job.job
                    .refresh(now_epoch_seconds)
                    .into_iter()
                    .map(move |(what, error)| (format!("{name}: {what}"), error))
            })
            .collect::<Vec<_>>();
        self.failures
            .record("refresh cycles", now_epoch_seconds, &failures)
    }
}

/// The refreshes that left diagnostics.
fn failures<const N: usize>(refreshes: [(&'static str, Vec<String>); N]) -> RefreshFailures {
    refreshes
        .into_iter()
        .filter(|(_, diagnostics)| !diagnostics.is_empty())
        .map(|(what, diagnostics)| (what, diagnostics.join("; ")))
        .collect()
}

pub fn production_price_refresh_worker(
    redis_endpoint: &RedisEndpoint,
    coinmarketcap_key: Option<&str>,
) -> Result<PriceCacheRefreshWorker, String> {
    let cache = || RedisJsonCache::new(redis_endpoint).map_err(crate::error_text);
    let mut jobs = vec![NamedJob::new(
        "dollar",
        Box::new(DollarJob {
            transport: ReqwestDollarTransport::new().map_err(construction_error("dollar"))?,
            cache: cache()?,
        }),
    )];
    jobs.push(NamedJob::new(
        "bcra",
        Box::new(BcraJob {
            transport: ReqwestBcraTransport::new().map_err(construction_error("BCRA"))?,
            cache: cache()?,
        }),
    ));
    if let Some(api_key) = coinmarketcap_key.filter(|value| !value.is_empty()) {
        for (name, currency) in [("crypto-ars", "ARS"), ("crypto-usd", "USD")] {
            jobs.push(NamedJob::new(
                name,
                Box::new(CryptoJob {
                    transport: ReqwestCoinMarketCapTransport::new()
                        .map_err(construction_error("CoinMarketCap"))?,
                    cache: cache()?,
                    api_key: api_key.to_owned(),
                    currency,
                }),
            ));
        }
    }
    jobs.push(NamedJob::new(
        "oil",
        Box::new(OilJob {
            transport: ReqwestYahooFinanceTransport::new()
                .map_err(construction_error("Yahoo Finance"))?,
            cache: cache()?,
        }),
    ));
    Ok(PriceCacheRefreshWorker::new(jobs))
}

fn construction_error<E: Debug>(provider: &'static str) -> impl FnOnce(E) -> String {
    move |error| format!("could not construct {provider} transport: {error:?}")
}

fn refresh_oil(mut load_quote: impl FnMut(&str) -> YahooQuoteLoad) -> RefreshFailures {
    let mut diagnostics = Vec::new();
    for symbol in ["BZ=F", "CL=F"] {
        let load = load_quote(symbol);
        if load.quote.is_none() {
            diagnostics.extend(load.diagnostics);
        }
    }
    failures([("Yahoo oil refresh", diagnostics)])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use bot_adapters::bcra::{BcraRequest, BcraTransport, HttpResponse, TransportFailureKind};
    use bot_adapters::dollar::DollarCache;
    use bot_adapters::request_cache::RequestCache;
    use bot_adapters::yahoo_finance::YahooQuoteLoad;
    use bot_core::stocks::StockQuote;

    use super::{
        BcraJob, CryptoJob, DollarJob, NamedJob, OilJob, PriceCacheRefreshWorker, PriceRefreshJob,
        RefreshFailures, construction_error, production_price_refresh_worker, refresh_oil,
    };
    use crate::failure_streak::FailureStreaks;

    /// A job that fails with the error its closure returns.
    struct ClosureJob<F>(F);

    impl<F> PriceRefreshJob for ClosureJob<F>
    where
        F: FnMut(i64) -> Result<(), String> + Send,
    {
        fn refresh(&mut self, now_epoch_seconds: i64) -> RefreshFailures {
            let failure = (self.0)(now_epoch_seconds).err();
            failure
                .map(|error| ("test refresh", error))
                .into_iter()
                .collect()
        }
    }
    use crate::background::BackgroundWorker;
    use bot_adapters::redis_connection::RedisEndpoint;
    use bot_adapters::redis_json_cache::RedisJsonCache;

    #[test]
    fn runs_all_jobs_and_reports_each_failure() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let jobs = [
            ("first", false),
            ("second", true),
            ("third", true),
            ("fourth", false),
        ]
        .into_iter()
        .map(|(name, fails)| {
            let calls = calls.clone();
            NamedJob::new(
                name,
                Box::new(ClosureJob(move |now| {
                    calls.lock().map_err(crate::error_text)?.push((name, now));
                    if fails {
                        Err("synthetic failure".to_owned())
                    } else {
                        Ok(())
                    }
                })),
            )
        })
        .collect();
        let mut worker = PriceCacheRefreshWorker::new(jobs);
        assert!(worker.run_once(121).is_ok());
        assert!(worker.run_once(122).is_ok());
        let result = worker.run_once(123);
        let recorded = calls.lock().map(|calls| calls.clone()).unwrap_or_default();
        assert_eq!(recorded.len(), 12);
        assert_eq!(
            &recorded[8..],
            [
                ("first", 123),
                ("second", 123),
                ("third", 123),
                ("fourth", 123),
            ]
        );
        let error = result.err().unwrap_or_default();
        assert!(error.contains("second: test refresh: synthetic failure"));
        assert!(error.contains("third: test refresh: synthetic failure"));
    }

    #[test]
    fn production_worker_composes_optional_market_jobs_without_provider_io()
    -> crate::test_env::TestResult {
        let endpoint = RedisEndpoint {
            host: "synthetic.invalid".to_owned(),
            port: 6379,
            password: Some("synthetic-password".to_owned()),
        };
        let without_crypto = production_price_refresh_worker(&endpoint, None)?;
        assert_eq!(without_crypto.jobs.len(), 3);
        assert_eq!(without_crypto.jobs[0].name, "dollar");
        assert_eq!(without_crypto.jobs[1].name, "bcra");
        assert_eq!(without_crypto.jobs[2].name, "oil");

        let with_crypto = production_price_refresh_worker(&endpoint, Some("synthetic-market-key"))?;
        assert_eq!(with_crypto.jobs.len(), 5);
        assert_eq!(
            with_crypto
                .jobs
                .iter()
                .map(|job| job.name)
                .collect::<Vec<_>>(),
            ["dollar", "bcra", "crypto-ars", "crypto-usd", "oil"]
        );
        let empty_key = production_price_refresh_worker(&endpoint, Some(""))?;
        assert_eq!(empty_key.jobs.len(), 3);
        Ok(())
    }

    #[derive(Clone, Default)]
    struct MemoryCache(Arc<Mutex<HashMap<String, String>>>);

    impl RequestCache for MemoryCache {
        type Error = &'static str;

        fn get(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
            Ok(self.0.lock().map_err(|_| "cache lock")?.get(key).cloned())
        }

        fn set(&mut self, key: &str, value: &str, _ttl: i64) -> Result<(), Self::Error> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key.to_owned(), value.to_owned());
            Ok(())
        }

        fn take(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
            Ok(self.0.lock().map_err(|_| "cache lock")?.remove(key))
        }

        fn claim(&mut self, key: &str, value: &str, _ttl: i64) -> Result<bool, Self::Error> {
            let mut values = self.0.lock().map_err(|_| "cache lock")?;
            if values.contains_key(key) {
                return Ok(false);
            }
            values.insert(key.to_owned(), value.to_owned());
            Ok(true)
        }
    }

    impl DollarCache for MemoryCache {
        fn set_if_absent(&mut self, key: &str, value: &str, ttl: i64) -> Result<bool, Self::Error> {
            self.claim(key, value, ttl)
        }
    }

    struct BcraFake(Arc<Mutex<Vec<BcraRequest>>>);

    impl BcraTransport for BcraFake {
        fn get(&self, request: &BcraRequest) -> Result<HttpResponse, TransportFailureKind> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(request.clone());
            match request {
                BcraRequest::Variables => Ok(HttpResponse {
                    status_code: 200,
                    body: br#"{"results":[{"categoria":"Principales Variables","idVariable":5,"descripcion":"Tipo de cambio mayorista","ultFechaInformada":"2025-09-19","ultValorInformado":1450.0}]}"#.to_vec(),
                }),
                BcraRequest::Series { id: 5, limit: 32 } => Ok(HttpResponse {
                    status_code: 200,
                    body: br#"{"results":[{"detalle":[{"fecha":"2025-09-18","valor":1400.0}]}]}"#.to_vec(),
                }),
                _ => Err(TransportFailureKind::Request),
            }
        }
    }

    #[test]
    fn bcra_refresh_writes_history_each_cycle_when_dollar_provider_fails()
    -> crate::test_env::TestResult {
        let mut cache = MemoryCache::default();
        let history = r#"{"results":[{"detalle":[{"fecha":"2025-09-18","valor":100.0},{"fecha":"2025-09-19","valor":100.0}]}]}"#;
        cache.set("itcrm_daily_history:v2", history, 1800)?;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut worker = PriceCacheRefreshWorker::new(vec![
            NamedJob::new(
                "dollar",
                Box::new(DollarJob {
                    transport: OfflineTransport,
                    cache: MemoryCache::default(),
                }),
            ),
            NamedJob::new(
                "bcra",
                Box::new(BcraJob {
                    transport: BcraFake(Arc::clone(&calls)),
                    cache: cache.clone(),
                }),
            ),
        ]);
        let first = 1_758_297_600;
        assert_eq!(worker.run_once(first), Ok(()));
        assert_eq!(worker.run_once(first + 3600), Ok(()));
        assert_eq!(
            calls.lock().map_err(|_| "calls lock")?.as_slice(),
            [
                BcraRequest::Variables,
                BcraRequest::Series { id: 5, limit: 32 },
                BcraRequest::Variables,
                BcraRequest::Series { id: 5, limit: 32 }
            ]
        );
        assert!(cache.set_if_absent("synthetic-lease", "first", 60)?);
        assert!(!cache.set_if_absent("synthetic-lease", "second", 60)?);
        assert_eq!(cache.take("synthetic-lease")?, Some("first".to_owned()));
        let values = cache.0.lock().map_err(|_| "cache lock")?;
        let current: serde_json::Value =
            serde_json::from_str(values.get("tcrm_100:v2").ok_or("missing current TCRM")?)?;
        assert_eq!(
            current,
            serde_json::json!({"timestamp": first + 3600, "data": 1450.0})
        );
        let history = values
            .iter()
            .filter(|(key, _)| key.ends_with(":tcrm_100:v2"))
            .collect::<Vec<_>>();
        assert_eq!(history.len(), 2);
        for timestamp in [first, first + 3600] {
            let expected = serde_json::json!({"timestamp": timestamp, "data": 1450.0});
            assert!(history.iter().any(|(_, value)| {
                serde_json::from_str::<serde_json::Value>(value)
                    .ok()
                    .as_ref()
                    == Some(&expected)
            }));
        }
        Ok(())
    }

    /// BCRA's site refuses the ITCRM workbook. Its API can fail apart.
    struct BlockedItcrm(Arc<AtomicBool>);

    impl BcraTransport for BlockedItcrm {
        fn get(&self, request: &BcraRequest) -> Result<HttpResponse, TransportFailureKind> {
            if self.0.load(Ordering::Relaxed) {
                return Err(TransportFailureKind::Connection);
            }
            BcraFake(Arc::default()).get(request)
        }
    }

    #[test]
    fn a_blocked_itcrm_does_not_hide_a_bcra_api_outage() -> crate::test_env::TestResult {
        let start = 1_758_297_600;
        let mut cache = MemoryCache::default();
        let copy = serde_json::json!({
            "timestamp": start - 49 * 3_600, "data": [[start / 86_400, 100.0]]
        });
        cache.set("itcrm_full_history:v2", &copy.to_string(), 1800)?;
        let api_down = Arc::new(AtomicBool::new(false));
        let mut worker = PriceCacheRefreshWorker::new(vec![NamedJob::new(
            "bcra",
            Box::new(BcraJob {
                transport: BlockedItcrm(Arc::clone(&api_down)),
                cache,
            }),
        )]);
        let mut reported = Vec::new();
        for cycle in 1..=60 {
            api_down.store(cycle >= 50, Ordering::Relaxed);
            let result = worker.run_once(start + (cycle - 1) * 1_800);
            reported.extend(result.err().map(|error| (cycle, error)));
        }
        let cycles = reported.iter().map(|(cycle, _)| *cycle).collect::<Vec<_>>();
        assert_eq!(cycles, [3, 5, 9, 17, 33, 52, 54, 58]);
        for (cycle, error) in &reported {
            assert_eq!(error.contains("ITCRM transport"), *cycle < 50, "{error}");
            assert_eq!(error.contains("BCRA Variables"), *cycle > 50, "{error}");
        }
        Ok(())
    }

    #[test]
    fn bcra_failure_does_not_stop_later_jobs() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let later_calls = Arc::clone(&calls);
        let mut worker = PriceCacheRefreshWorker::new(vec![
            NamedJob::new(
                "bcra",
                Box::new(BcraJob {
                    transport: BcraFake(Arc::new(Mutex::new(Vec::new()))),
                    cache: MemoryCache::default(),
                }),
            ),
            NamedJob::new(
                "later",
                Box::new(ClosureJob(move |now| {
                    later_calls.lock().map_err(crate::error_text)?.push(now);
                    Ok(())
                })),
            ),
        ]);
        assert_eq!(worker.run_once(1), Ok(()));
        assert_eq!(worker.run_once(2), Ok(()));
        let error = worker.run_once(3).err().unwrap_or_default();
        assert!(
            error.contains("failed: bcra: ITCRM refresh: ITCRM transport"),
            "{error}"
        );
        assert!(error.contains("Request"), "{error}");
        assert_eq!(
            calls.lock().map(|calls| calls.clone()).unwrap_or_default(),
            [1, 2, 3]
        );
    }

    #[test]
    fn a_successful_cycle_resets_the_consecutive_failure_budget() {
        let outcomes = Arc::new(Mutex::new(vec![true, true, false, true, true, true]));
        let script = Arc::clone(&outcomes);
        let mut worker = PriceCacheRefreshWorker::new(vec![NamedJob::new(
            "flaky",
            Box::new(ClosureJob(move |_now| {
                let fails = script.lock().map_err(crate::error_text)?.remove(0);
                if fails {
                    Err("synthetic outage".to_owned())
                } else {
                    Ok(())
                }
            })),
        )]);
        assert_eq!(worker.run_once(1), Ok(()));
        assert_eq!(worker.run_once(2), Ok(()));
        assert_eq!(worker.run_once(3), Ok(()));
        assert_eq!(worker.failures, FailureStreaks::new());
        assert_eq!(worker.run_once(4), Ok(()));
        assert_eq!(worker.run_once(5), Ok(()));
        assert_eq!(
            worker.run_once(6),
            Err(
                "3 consecutive refresh cycles failed: flaky: test refresh: synthetic outage"
                    .to_owned()
            )
        );
        assert!(
            outcomes
                .lock()
                .map(|script| script.is_empty())
                .unwrap_or(false)
        );
    }

    /// The admin got one message per cycle for the 8 hours BCRA was down.
    #[test]
    fn a_long_outage_is_reported_as_its_age_doubles_instead_of_every_cycle() {
        let mut worker = PriceCacheRefreshWorker::new(vec![NamedJob::new(
            "bcra",
            Box::new(ClosureJob(|_now| Err("synthetic outage".to_owned()))),
        )]);
        let reported = (1..=16)
            .filter(|cycle| worker.run_once(*cycle * 1_800).is_err())
            .collect::<Vec<_>>();
        assert_eq!(reported, [3, 5, 9]);
    }

    #[test]
    fn a_long_failure_does_not_hide_a_new_one_in_another_job() {
        let mut worker = PriceCacheRefreshWorker::new(vec![
            NamedJob::new(
                "bcra",
                Box::new(ClosureJob(|_now| Err("synthetic outage".to_owned()))),
            ),
            NamedJob::new(
                "crypto-usd",
                Box::new(ClosureJob(|now| {
                    if now < 13 * 1_800 {
                        Ok(())
                    } else {
                        Err("synthetic key expired".to_owned())
                    }
                })),
            ),
        ]);
        let reported = (1..=16)
            .filter_map(|cycle| {
                let error = worker.run_once(cycle * 1_800).err()?;
                Some((cycle, error))
            })
            .collect::<Vec<_>>();
        let bcra = |count: i64| {
            (
                count,
                format!(
                    "{count} consecutive refresh cycles failed: bcra: test refresh: synthetic outage"
                ),
            )
        };
        assert_eq!(
            reported,
            [
                bcra(3),
                bcra(5),
                bcra(9),
                (
                    15,
                    "3 consecutive refresh cycles failed: crypto-usd: test refresh: synthetic key expired"
                        .to_owned()
                ),
            ]
        );
    }

    #[test]
    fn oil_refresh_loads_both_benchmarks_and_reports_only_missing_quotes() {
        let mut requested = Vec::new();
        let result = refresh_oil(|symbol| {
            requested.push(symbol.to_owned());
            YahooQuoteLoad {
                candles: Vec::new(),
                quote: (symbol == "BZ=F").then(|| StockQuote {
                    symbol: symbol.to_owned(),
                    name: "Brent".to_owned(),
                    price: 98.15,
                    currency: "USD".to_owned(),
                    exchange: "NYM".to_owned(),
                    asset_type: String::new(),
                    variation: -8.8,
                    change_window: bot_core::stocks::ChangeWindow::PreviousClose,
                }),
                diagnostics: vec![format!("synthetic diagnostic for {symbol}")],
            }
        });
        assert_eq!(requested, ["BZ=F", "CL=F"]);
        assert_eq!(
            result,
            [(
                "Yahoo oil refresh",
                "synthetic diagnostic for CL=F".to_owned()
            )]
        );

        let healthy = refresh_oil(|symbol| YahooQuoteLoad {
            candles: Vec::new(),
            quote: Some(StockQuote {
                symbol: symbol.to_owned(),
                name: String::new(),
                price: 1.0,
                currency: "USD".to_owned(),
                exchange: String::new(),
                asset_type: String::new(),
                variation: 0.0,
                change_window: bot_core::stocks::ChangeWindow::PreviousClose,
            }),
            diagnostics: vec!["ignored when the quote is usable".to_owned()],
        });
        assert!(healthy.is_empty(), "{healthy:?}");
    }

    /// Rejects every provider request, as when the network is down.
    struct OfflineTransport;

    impl BcraTransport for OfflineTransport {
        fn get(&self, _request: &BcraRequest) -> Result<HttpResponse, TransportFailureKind> {
            Err(TransportFailureKind::Connection)
        }
    }

    impl bot_adapters::dollar::DollarTransport for OfflineTransport {
        fn get(
            &self,
        ) -> Result<bot_adapters::dollar::HttpResponse, bot_adapters::dollar::TransportFailureKind>
        {
            Err(bot_adapters::dollar::TransportFailureKind::Connection)
        }

        fn get_daily_history(
            &self,
        ) -> Result<bot_adapters::dollar::HttpResponse, bot_adapters::dollar::TransportFailureKind>
        {
            Err(bot_adapters::dollar::TransportFailureKind::Connection)
        }
    }

    impl bot_adapters::coinmarketcap::CoinMarketCapMarketTransport for OfflineTransport {
        fn get_market(
            &self,
            _request: &bot_adapters::coinmarketcap::MarketRequest,
        ) -> Result<
            bot_adapters::coinmarketcap::HttpResponse,
            bot_adapters::coinmarketcap::TransportFailureKind,
        > {
            Err(bot_adapters::coinmarketcap::TransportFailureKind::Connection)
        }
    }

    impl bot_adapters::yahoo_finance::YahooFinanceTransport for OfflineTransport {
        fn chart(
            &self,
            _request: &bot_adapters::yahoo_finance::YahooChartRequest,
        ) -> Result<
            bot_adapters::yahoo_finance::HttpResponse,
            bot_adapters::yahoo_finance::TransportFailureKind,
        > {
            Err(bot_adapters::yahoo_finance::TransportFailureKind::Connection)
        }

        fn search(
            &self,
            _request: &bot_adapters::yahoo_finance::YahooSearchRequest,
        ) -> Result<
            bot_adapters::yahoo_finance::HttpResponse,
            bot_adapters::yahoo_finance::TransportFailureKind,
        > {
            Err(bot_adapters::yahoo_finance::TransportFailureKind::Connection)
        }
    }

    fn unreachable_cache() -> Result<RedisJsonCache, Box<dyn std::error::Error>> {
        Ok(RedisJsonCache::new(&RedisEndpoint {
            host: "127.0.0.1".to_owned(),
            port: 1,
            password: None,
        })?)
    }

    #[test]
    fn each_refresh_job_labels_provider_and_cache_failures() -> crate::test_env::TestResult {
        let mut dollar = DollarJob {
            transport: OfflineTransport,
            cache: unreachable_cache()?,
        };
        let mut bcra = BcraJob {
            transport: OfflineTransport,
            cache: unreachable_cache()?,
        };
        let mut crypto = CryptoJob {
            transport: OfflineTransport,
            cache: unreachable_cache()?,
            api_key: "synthetic-market-key".to_owned(),
            currency: "USD",
        };
        let mut oil = OilJob {
            transport: OfflineTransport,
            cache: unreachable_cache()?,
        };
        let failures = [
            (dollar.refresh(1_700_000_000), &["dollar refresh"][..]),
            (
                bcra.refresh(1_700_000_000),
                &["BCRA dollar references refresh", "ITCRM refresh"],
            ),
            (crypto.refresh(1_700_000_000), &["CoinMarketCap refresh"]),
            (oil.refresh(1_700_000_000), &["Yahoo oil refresh"]),
        ];
        for (failures, labels) in failures {
            let failed = failures.iter().map(|(what, _)| *what).collect::<Vec<_>>();
            assert_eq!(failed, labels);
            for (_, error) in failures {
                assert!(error.contains("Connection"), "{error}");
            }
        }
        let search = bot_adapters::yahoo_finance::YahooFinanceTransport::search(
            &OfflineTransport,
            &bot_adapters::yahoo_finance::YahooSearchRequest {
                query: "BZ=F".to_owned(),
            },
        );
        assert_eq!(
            search,
            Err(bot_adapters::yahoo_finance::TransportFailureKind::Connection)
        );
        Ok(())
    }

    #[test]
    fn construction_failures_name_the_provider() {
        assert_eq!(
            construction_error("dollar")("synthetic TLS failure"),
            "could not construct dollar transport: \"synthetic TLS failure\""
        );
    }
}
