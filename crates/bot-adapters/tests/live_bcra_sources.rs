//! Opt-in check against the official BCRA sources (`BCRA_LIVE_TEST=1`).
//!
//! Kept out of the unit suite so default runs never touch the network.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use bot_adapters::bcra::{
    ReqwestBcraTransport, load_bcra, load_dollar_baselines, load_dollar_references,
};
use bot_adapters::request_cache::RequestCache;
use bot_core::locale::Locale;

#[derive(Default)]
struct MemoryCache(HashMap<String, String>);

impl RequestCache for MemoryCache {
    type Error = std::convert::Infallible;

    fn get(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
        Ok(self.0.get(key).cloned())
    }

    fn set(&mut self, key: &str, value: &str, _ttl_seconds: i64) -> Result<(), Self::Error> {
        self.0.insert(key.to_owned(), value.to_owned());
        Ok(())
    }

    fn take(&mut self, key: &str) -> Result<Option<String>, Self::Error> {
        Ok(self.0.remove(key))
    }

    fn claim(&mut self, key: &str, value: &str, _ttl_seconds: i64) -> Result<bool, Self::Error> {
        Ok(self.0.insert(key.to_owned(), value.to_owned()).is_none())
    }
}

fn parse_display_date(value: &str) -> Option<(i64, i64, i64)> {
    let mut parts = value.split('/');
    let day = parts.next()?.parse().ok()?;
    let month = parts.next()?.parse().ok()?;
    let year: i64 = parts.next()?.parse().ok()?;
    Some((if year < 100 { 2_000 + year } else { year }, month, day))
}

#[test]
fn live_official_sources_parse_when_explicitly_enabled() {
    if std::env::var("BCRA_LIVE_TEST").as_deref() != Ok("1") {
        return;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs() as i64);
    let today_days = (now - 10_800).div_euclid(86_400);
    let transport = ReqwestBcraTransport::new();
    assert!(transport.is_ok());
    let Ok(transport) = transport else { return };
    let mut cache = MemoryCache::default();
    let load = load_bcra(&transport, &mut cache, Locale::Es, now);
    assert!(
        load.diagnostics.is_empty(),
        "diagnostics={:?}",
        load.diagnostics
    );
    assert!(load.text.is_some(), "missing /bcra text");
    let Some(text) = load.text else { return };
    eprintln!("{text}");
    for expected in [
        "Base monetaria:",
        "TAMAR:",
        "BADLAR:",
        "Dólar mayorista:",
        "Riesgo país:",
        "Bandas cambiarias:",
        "TCRM:",
    ] {
        assert!(text.contains(expected), "missing {expected} in:\n{text}");
    }
    let references = load_dollar_references(&transport, &mut cache, now);
    assert!(
        references.diagnostics.is_empty(),
        "diagnostics={:?}",
        references.diagnostics
    );
    assert!(references.itcrm.is_some(), "missing ITCRM");
    let Some(itcrm) = references.itcrm else {
        return;
    };
    let parsed_date = parse_display_date(&itcrm.date);
    assert!(parsed_date.is_some(), "invalid ITCRM date: {}", itcrm.date);
    let Some((year, month, day)) = parsed_date else {
        return;
    };
    let itcrm_days = bot_core::calendar::days_from_civil(year, month, day);
    let itcrm_age_days = today_days - itcrm_days;
    eprintln!(
        "ITCRM={} ({}, age={}d), TCRM 100={:?}, prev={:?}",
        itcrm.value,
        itcrm.date,
        itcrm_age_days,
        references.tcrm_100,
        references.tcrm_100_previous_day
    );
    assert!(
        (0..=14).contains(&itcrm_age_days),
        "ITCRM is stale: {} ({itcrm_age_days} days old)",
        itcrm.date
    );
    assert!(references.tcrm_100.is_some(), "missing TCRM 100");
    let baselines = load_dollar_baselines(&transport, &mut cache, now - 7 * 86_400, now);
    assert!(
        baselines.diagnostics.is_empty(),
        "diagnostics={:?}",
        baselines.diagnostics
    );
    assert!(
        baselines.tcrm_100.is_some(),
        "missing 7d TCRM 100 baseline: {baselines:?}"
    );
}
