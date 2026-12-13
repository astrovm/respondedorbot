//! Charge-history command planning, grouping, formatting, and pagination markup.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use serde_json::{Map, Value};

use crate::calendar::{civil_from_days, days_from_civil};
use crate::command_parsing::parse_command;
use crate::credit_units::{CreditUnits, display_credit_units};
use crate::locale::Locale;
use crate::telegram_actions::{InlineKeyboardButton, InlineKeyboardMarkup, TelegramAction};
use crate::telegram_input::{ChatId, MessageId};

const CHARGE_COMMANDS: [&str; 3] = ["/charges", "/history", "/gastos"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChargesCommandContext {
    pub chat_id: ChatId,
    pub message_id: MessageId,
    pub user_id: Option<i64>,
    pub locale: Locale,
    pub timezone_offset_hours: i64,
    pub billing_available: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChargesCommandPlan {
    NotHandled,
    Reply(TelegramAction),
    Load {
        user_id: i64,
        limit: usize,
        timezone_minutes: i64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeHistoryDirection {
    Older,
    Newer,
}

impl ChargeHistoryDirection {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Older => "older",
            Self::Newer => "newer",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChargeHistoryCallbackPlan {
    Answer(Option<TelegramAction>),
    Load {
        owner_id: i64,
        limit: usize,
        direction: ChargeHistoryDirection,
        cursor_id: i64,
        timezone_minutes: i64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChargeHistoryEntry {
    pub id: i64,
    pub event_type: String,
    pub metadata: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChargeHistoryGroup {
    pub cursor_id: i64,
    pub created_at: String,
    pub entries: Vec<ChargeHistoryEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChargeHistoryPage {
    pub groups: Vec<ChargeHistoryGroup>,
    pub has_newer: bool,
    pub has_older: bool,
    pub newer_cursor: Option<i64>,
    pub older_cursor: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Component {
    label: String,
    units: i64,
    pending: bool,
}

fn reply(context: ChargesCommandContext, text: &str) -> ChargesCommandPlan {
    let mut message = crate::telegram_actions::SendMessage::new(context.chat_id, text);
    message.reply_to_message_id = Some(context.message_id);
    ChargesCommandPlan::Reply(TelegramAction::SendMessage(message))
}

#[must_use]
pub fn plan_charges_command(
    message_text: &str,
    bot_name: &str,
    context: ChargesCommandContext,
) -> ChargesCommandPlan {
    let parsed = parse_command(message_text, bot_name);
    if !CHARGE_COMMANDS.contains(&parsed.command.as_str()) {
        return ChargesCommandPlan::NotHandled;
    }
    if !context.billing_available {
        return reply(
            context,
            crate::billing_commands::billing_unavailable(context.locale),
        );
    }
    let Some(user_id) = context.user_id else {
        return reply(
            context,
            match context.locale {
                Locale::Es => "No pude identificar tu usuario para ver tus gastos",
                Locale::En => "I could not identify your user to load your spending",
            },
        );
    };

    let tokens = parsed.message_text.split_whitespace().collect::<Vec<_>>();
    let limit = match tokens.as_slice() {
        [] => 10,
        [token] => {
            let Some(value) = token
                .parse::<BigInt>()
                .ok()
                .filter(|value| value > &0.into())
            else {
                return reply(context, charges_usage(context.locale));
            };
            usize::try_from(value).unwrap_or(20).min(20)
        }
        _ => return reply(context, charges_usage(context.locale)),
    };
    ChargesCommandPlan::Load {
        user_id,
        limit,
        timezone_minutes: context.timezone_offset_hours.saturating_mul(60),
    }
}

const fn charges_usage(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "Mandalo así: /charges [cantidad]",
        Locale::En => "Usage: /charges [count]",
    }
}

fn callback_answer(
    callback_id: Option<&str>,
    text: &str,
    show_alert: bool,
) -> ChargeHistoryCallbackPlan {
    ChargeHistoryCallbackPlan::Answer(callback_id.map(|callback_id| {
        TelegramAction::AnswerCallback {
            callback_id: callback_id.to_owned(),
            text: Some(text.to_owned()),
            show_alert,
        }
    }))
}

#[must_use]
pub fn plan_charge_history_callback(
    callback_id: Option<&str>,
    data: &str,
    requester_id: Option<i64>,
    locale: Locale,
) -> ChargeHistoryCallbackPlan {
    let parts = data.split(':').collect::<Vec<_>>();
    let parsed = (|| {
        let ["chg", owner, limit, direction, cursor, timezone] = parts.as_slice() else {
            return None;
        };
        let owner_id = owner.parse::<i64>().ok()?;
        let limit = limit.parse::<usize>().ok()?;
        let direction = match *direction {
            "n" => ChargeHistoryDirection::Newer,
            "o" => ChargeHistoryDirection::Older,
            _ => return None,
        };
        let cursor_id = cursor.parse::<i64>().ok()?;
        let timezone_minutes = timezone.parse::<i64>().ok()?;
        (1..=20)
            .contains(&limit)
            .then_some(())
            .filter(|_| cursor_id > 0 && (-840..=840).contains(&timezone_minutes))?;
        Some((owner_id, limit, direction, cursor_id, timezone_minutes))
    })();
    let Some((owner_id, limit, direction, cursor_id, timezone_minutes)) = parsed else {
        return callback_answer(
            callback_id,
            match locale {
                Locale::Es => "Este botón ya venció",
                Locale::En => "This button expired",
            },
            true,
        );
    };
    if requester_id != Some(owner_id) {
        return callback_answer(
            callback_id,
            match locale {
                Locale::Es => "Este historial no es tuyo",
                Locale::En => "This history is not yours",
            },
            true,
        );
    }
    ChargeHistoryCallbackPlan::Load {
        owner_id,
        limit,
        direction,
        cursor_id,
        timezone_minutes,
    }
}

#[must_use]
pub fn charge_callback_answer(
    callback_id: Option<&str>,
    text: Option<&str>,
    show_alert: bool,
) -> Option<TelegramAction> {
    callback_id.map(|callback_id| TelegramAction::AnswerCallback {
        callback_id: callback_id.to_owned(),
        text: text.map(str::to_owned),
        show_alert,
    })
}

fn object(value: &Value) -> Option<&Map<String, Value>> {
    value.as_object()
}

fn integer(value: Option<&Value>) -> i64 {
    value
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|raw| raw.parse().ok()))
        })
        .unwrap_or_default()
}

fn text<'a>(metadata: &'a Map<String, Value>, key: &str) -> &'a str {
    metadata
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
}

fn metadata_credit(metadata: &Map<String, Value>, keys: &[&str]) -> i64 {
    keys.iter()
        .find_map(|key| metadata.get(*key).map(|value| integer(Some(value))))
        .unwrap_or_default()
}

fn charged_units(metadata: &Map<String, Value>, event_type: &str) -> i64 {
    if metadata.contains_key("charged_credit_units_total") {
        return integer(metadata.get("charged_credit_units_total")).max(0);
    }
    if event_type == "memory_compaction_settlement" {
        return integer(metadata.get("actual_credit_units")).max(0);
    }
    if event_type == "ai_reserve" {
        return metadata_credit(metadata, &["reserved_credit_units", "reserved_credits"]).max(0);
    }
    let reserved = metadata_credit(
        metadata,
        &[
            "reserved_credit_units_total",
            "reserved_credit_units",
            "reserved_credits_total",
            "reserved_credits",
        ],
    );
    if reserved != 0 {
        return (reserved
            - metadata_credit(metadata, &["refunded_credit_units", "refunded_credits"])
            + metadata_credit(
                metadata,
                &["extra_charged_credit_units", "extra_charged_credits"],
            )
            + metadata_credit(
                metadata,
                &["debt_applied_credit_units", "debt_applied_credits"],
            ))
        .max(0);
    }
    metadata_credit(metadata, &["settled_credit_units", "settled_credits"]).max(0)
}

fn label(locale: Locale, kind: &str) -> &'static str {
    match (locale, kind) {
        (Locale::Es, "title") => "Gastos de IA",
        (Locale::En, "title") => "AI spending",
        (Locale::Es, "empty") => "No tenés gastos de IA recientes",
        (Locale::En, "empty") => "You have no recent AI spending",
        (Locale::Es, "previous") => "‹ Más recientes",
        (Locale::En, "previous") => "‹ Newer",
        (Locale::Es, "next") => "Más antiguos ›",
        (Locale::En, "next") => "Older ›",
        (Locale::Es, "pending") => "pendiente",
        (Locale::En, "pending") => "pending",
        (Locale::Es, "group") => "grupo",
        (Locale::En, "group") => "group",
        (_, "personal") => "personal",
        (Locale::Es, "response") => "respuesta",
        (Locale::En, "response") => "response",
        (_, "audio") => "audio",
        (Locale::Es, "image") => "imagen",
        (Locale::En, "image") => "image",
        (_, "web") => "web",
        (Locale::Es, "transcript") => "transcripción",
        (Locale::En, "transcript") => "transcript",
        (Locale::Es, "tool") => "herramienta",
        (Locale::En, "tool") => "tool",
        (Locale::Es, "memory") => "memoria",
        (Locale::En, "memory") => "memory",
        (Locale::Es, "no_date") => "sin fecha",
        (Locale::En, "no_date") => "no date",
        _ => "",
    }
}

fn raw_components(metadata: &Map<String, Value>, locale: Locale) -> Vec<(String, i64)> {
    let mut totals = Vec::<(String, i64)>::new();
    let mut add = |component_label: String, amount: i64| {
        if let Some((_, total)) = totals
            .iter_mut()
            .find(|(existing, _)| existing == &component_label)
        {
            *total = total.saturating_add(amount.max(0));
        } else {
            totals.push((component_label, amount.max(0)));
        }
    };
    for item in metadata
        .get("model_breakdown")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        let kind = text(item, "kind").to_lowercase();
        let component_label = if kind == "transcribe" || integer(item.get("audio_seconds")) > 0 {
            label(locale, "audio")
        } else if kind == "vision" {
            label(locale, "image")
        } else {
            label(locale, "response")
        };
        add(component_label.to_owned(), integer(item.get("usd_micros")));
    }
    let mut web_count = 0_i64;
    let mut web_micros = 0_i64;
    for item in metadata
        .get("tool_breakdown")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        let tool = text(item, "tool").to_lowercase();
        let count = integer(item.get("count")).max(0);
        if tool == "web_search" {
            web_count = web_count.saturating_add(count);
            web_micros = web_micros.saturating_add(integer(item.get("usd_micros")).max(0));
        } else if tool == "youtube_transcript" {
            add(
                label(locale, "transcript").to_owned(),
                integer(item.get("usd_micros")),
            );
        } else {
            add(
                label(locale, "tool").to_owned(),
                integer(item.get("usd_micros")),
            );
        }
    }
    let web_label = if web_count > 1 {
        format!("{} ({web_count}x)", label(locale, "web"))
    } else {
        label(locale, "web").to_owned()
    };
    add(web_label, web_micros);
    // `allocate_components` drops the parts that cost nothing.
    totals
}

fn allocate_components(total_units: i64, components: Vec<(String, i64)>) -> Vec<(String, i64)> {
    let total_units = total_units.max(0);
    let raw_total = components
        .iter()
        .map(|(_, raw)| i128::from((*raw).max(0)))
        .sum::<i128>();
    if total_units == 0 || raw_total == 0 {
        return Vec::new();
    }
    let mut allocated = components
        .into_iter()
        .enumerate()
        .filter(|(_, (_, raw))| *raw > 0)
        .map(|(index, (component_label, raw))| {
            let numerator = i128::from(total_units) * i128::from(raw);
            (
                component_label,
                numerator / raw_total,
                numerator % raw_total,
                index,
            )
        })
        .collect::<Vec<_>>();
    let used = allocated
        .iter()
        .map(|(_, units, _, _)| *units)
        .sum::<i128>();
    let leftover = usize::try_from(i128::from(total_units) - used).unwrap_or_default();
    let mut order = (0..allocated.len()).collect::<Vec<_>>();
    order.sort_by_key(|index| (std::cmp::Reverse(allocated[*index].2), allocated[*index].3));
    for index in order.into_iter().take(leftover) {
        allocated[index].1 += 1;
    }
    allocated
        .into_iter()
        .filter_map(|(component_label, units, _, _)| {
            i64::try_from(units)
                .ok()
                .map(|units| (component_label, units))
        })
        .collect()
}

/// Memory compaction is labelled by `entry_components` before this fallback runs.
fn activity(metadata: &Map<String, Value>, locale: Locale) -> &'static str {
    let usage_tag = text(metadata, "usage_tag");
    if usage_tag.contains("youtube_transcript") {
        label(locale, "transcript")
    } else if usage_tag.contains("transcribe") || usage_tag.contains("audio") {
        label(locale, "audio")
    } else if usage_tag.contains("image") || usage_tag.contains("vision") {
        label(locale, "image")
    } else {
        label(locale, "response")
    }
}

fn entry_components(entry: &ChargeHistoryEntry, locale: Locale) -> Vec<Component> {
    let metadata = object(&entry.metadata).cloned().unwrap_or_default();
    let units = charged_units(&metadata, &entry.event_type);
    let pending = metadata
        .get("billing_pending")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || entry.event_type == "ai_reserve";
    if entry.event_type == "memory_compaction_settlement"
        || text(&metadata, "usage_tag").contains("memory_compaction")
    {
        return vec![Component {
            label: label(locale, "memory").to_owned(),
            units,
            pending,
        }];
    }
    let allocated = allocate_components(units, raw_components(&metadata, locale));
    if allocated.is_empty() {
        return vec![Component {
            label: activity(&metadata, locale).to_owned(),
            units,
            pending,
        }];
    }
    allocated
        .into_iter()
        .filter(|(_, units)| *units > 0)
        .map(|(component_label, units)| Component {
            label: component_label,
            units,
            pending,
        })
        .collect()
}

fn component_rank(component: &Component, locale: Locale) -> (u8, bool) {
    let rank = if component.label == label(locale, "response") {
        0
    } else if component.label == label(locale, "audio") || component.label == label(locale, "image")
    {
        1
    } else if component.label.starts_with(label(locale, "web")) {
        2
    } else if component.label == label(locale, "memory") {
        4
    } else {
        3
    };
    (rank, component.pending)
}

fn payer_suffix(entries: &[ChargeHistoryEntry], locale: Locale) -> String {
    let mut totals = BTreeMap::from([("user", 0_i64), ("chat", 0_i64)]);
    for entry in entries {
        let metadata = object(&entry.metadata).cloned().unwrap_or_default();
        let mut found = false;
        for payer in metadata
            .get("payer_breakdown")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
        {
            found = true;
            let scope = if payer.get("scope").and_then(Value::as_str) == Some("chat") {
                "chat"
            } else {
                "user"
            };
            let total = totals.entry(scope).or_default();
            *total = total.saturating_add(integer(payer.get("credit_units")).max(0));
        }
        if found {
            continue;
        }
        let scope = ["payer_scope", "source"]
            .into_iter()
            .find_map(|key| metadata.get(key).and_then(Value::as_str))
            .unwrap_or_default();
        if let Some(total) = totals.get_mut(scope) {
            *total = total.saturating_add(charged_units(&metadata, &entry.event_type));
        }
    }
    let user = totals["user"];
    let chat = totals["chat"];
    if chat <= 0 {
        String::new()
    } else if user <= 0 {
        format!(" ({})", label(locale, "group"))
    } else {
        format!(
            " ({} {}, {} {})",
            label(locale, "group"),
            display_credit_units(CreditUnits::new(chat)),
            label(locale, "personal"),
            display_credit_units(CreditUnits::new(user))
        )
    }
}

fn parse_number(raw: &str, start: usize, end: usize) -> Option<i64> {
    raw.get(start..end)?.parse().ok()
}

const fn is_leap_year(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Callers validate `month` to 1..=12 first.
const fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if is_leap_year(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn time_label(raw: &str, timezone_minutes: i64, locale: Locale) -> String {
    if raw.len() < 16 {
        return label(locale, "no_date").to_owned();
    }
    let (year, month, day, hour, minute) = (
        parse_number(raw, 0, 4),
        parse_number(raw, 5, 7),
        parse_number(raw, 8, 10),
        parse_number(raw, 11, 13),
        parse_number(raw, 14, 16),
    );
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute)) =
        (year, month, day, hour, minute)
    else {
        return label(locale, "no_date").to_owned();
    };
    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
    {
        return label(locale, "no_date").to_owned();
    }
    let source_offset = raw
        .get(16..)
        .and_then(|tail| {
            let position = tail.rfind(['+', '-'])?;
            let sign = if tail.as_bytes().get(position) == Some(&b'-') {
                -1
            } else {
                1
            };
            let offset = &tail[position + 1..];
            let hours = offset.get(0..2)?.parse::<i64>().ok()?;
            let minutes = offset
                .strip_prefix(&offset[..2])
                .and_then(|rest| rest.strip_prefix(':'))
                .and_then(|rest| rest.get(0..2))
                .and_then(|rest| rest.parse::<i64>().ok())
                .unwrap_or_default();
            Some(sign * (hours * 60 + minutes))
        })
        .unwrap_or_default();
    let absolute_minutes = days_from_civil(year, month, day)
        .saturating_mul(1_440)
        .saturating_add(hour * 60 + minute)
        .saturating_sub(source_offset)
        .saturating_add(timezone_minutes);
    let local_days = absolute_minutes.div_euclid(1_440);
    let local_minutes = absolute_minutes.rem_euclid(1_440);
    let (_, local_month, local_day) = civil_from_days(local_days);
    format!(
        "{local_day:02}/{local_month:02} {:02}:{:02}",
        local_minutes / 60,
        local_minutes % 60
    )
}

#[must_use]
pub fn render_charge_history_page(
    page: &ChargeHistoryPage,
    user_id: i64,
    limit: usize,
    timezone_minutes: i64,
    locale: Locale,
) -> (String, Option<InlineKeyboardMarkup>) {
    if page.groups.is_empty() {
        return (
            label(locale, "empty").to_owned(),
            Some(InlineKeyboardMarkup {
                inline_keyboard: vec![vec![crate::menu_ui::close(
                    locale,
                    format!("chg:close:{user_id}"),
                )]],
            }),
        );
    }
    let mut lines = vec![label(locale, "title").to_owned()];
    for group in &page.groups {
        let mut components = group
            .entries
            .iter()
            .flat_map(|entry| entry_components(entry, locale))
            .collect::<Vec<_>>();
        components.sort_by_key(|component| component_rank(component, locale));
        let total = components.iter().fold(0_i64, |total, component| {
            total.saturating_add(component.units)
        });
        let timestamp = time_label(&group.created_at, timezone_minutes, locale);
        let payer = payer_suffix(&group.entries, locale);
        lines.push(String::new());
        if let [component] = components.as_slice() {
            let pending = if component.pending {
                format!(" ({})", label(locale, "pending"))
            } else {
                String::new()
            };
            lines.push(format!(
                "{timestamp} | {}: {} cr{pending}{payer}",
                component.label,
                display_credit_units(CreditUnits::new(component.units))
            ));
            continue;
        }
        lines.push(format!(
            "{timestamp} | {} cr{payer}",
            display_credit_units(CreditUnits::new(total))
        ));
        for component in components {
            let pending = if component.pending {
                format!(" ({})", label(locale, "pending"))
            } else {
                String::new()
            };
            lines.push(format!(
                "  {} {} cr{pending}",
                component.label,
                display_credit_units(CreditUnits::new(component.units))
            ));
        }
    }
    let mut buttons = Vec::new();
    if page.has_newer
        && let Some(cursor) = page.newer_cursor
    {
        buttons.push(InlineKeyboardButton {
            text: label(locale, "previous").to_owned(),
            url: None,
            callback_data: Some(format!(
                "chg:{user_id}:{limit}:n:{cursor}:{timezone_minutes}"
            )),
            copy_text: None,
        });
    }
    if page.has_older
        && let Some(cursor) = page.older_cursor
    {
        buttons.push(InlineKeyboardButton {
            text: label(locale, "next").to_owned(),
            url: None,
            callback_data: Some(format!(
                "chg:{user_id}:{limit}:o:{cursor}:{timezone_minutes}"
            )),
            copy_text: None,
        });
    }
    let mut rows = Vec::new();
    if !buttons.is_empty() {
        rows.push(buttons);
    }
    rows.push(vec![crate::menu_ui::close(
        locale,
        format!("chg:close:{user_id}"),
    )]);
    let keyboard = Some(InlineKeyboardMarkup {
        inline_keyboard: rows,
    });
    (lines.join("\n"), keyboard)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn credits_go_only_to_parts_that_cost_something() {
        let parts = |raw: &[(&str, i64)]| {
            raw.iter()
                .map(|(name, amount)| ((*name).to_owned(), *amount))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            super::allocate_components(5, parts(&[("free", 0), ("paid", 3)])),
            parts(&[("paid", 5)])
        );
        assert_eq!(
            super::allocate_components(0, parts(&[("paid", 3)])),
            Vec::new()
        );
        assert_eq!(
            super::allocate_components(5, parts(&[("free", 0)])),
            Vec::new()
        );
    }

    use super::{
        ChargeHistoryCallbackPlan, ChargeHistoryDirection, ChargeHistoryEntry, ChargeHistoryGroup,
        ChargeHistoryPage, ChargesCommandContext, ChargesCommandPlan, charge_callback_answer,
        label, plan_charge_history_callback, plan_charges_command, render_charge_history_page,
    };
    use crate::locale::Locale;
    use crate::telegram_actions::TelegramAction;
    use crate::telegram_input::{ChatId, MessageId};

    fn context(locale: Locale) -> ChargesCommandContext {
        ChargesCommandContext {
            chat_id: ChatId(101),
            message_id: MessageId(11),
            user_id: Some(55),
            locale,
            timezone_offset_hours: -3,
            billing_available: true,
        }
    }

    fn reply_text(plan: ChargesCommandPlan) -> Option<String> {
        match plan {
            ChargesCommandPlan::Reply(TelegramAction::SendMessage(message)) => {
                assert_eq!(message.reply_to_message_id, Some(MessageId(11)));
                Some(message.text)
            }
            _ => None,
        }
    }

    fn callback_alert(plan: ChargeHistoryCallbackPlan) -> Option<(String, bool)> {
        match plan {
            ChargeHistoryCallbackPlan::Answer(Some(TelegramAction::AnswerCallback {
                text,
                show_alert,
                ..
            })) => Some((text.unwrap_or_default(), show_alert)),
            _ => None,
        }
    }

    #[test]
    fn command_plan_parses_aliases_defaults_clamps_and_usage() {
        assert_eq!(
            plan_charges_command("/charges 2", "", context(Locale::Es)),
            ChargesCommandPlan::Load {
                user_id: 55,
                limit: 2,
                timezone_minutes: -180,
            }
        );
        assert!(matches!(
            plan_charges_command("/history", "", context(Locale::En)),
            ChargesCommandPlan::Load { limit: 10, .. }
        ));
        assert!(matches!(
            plan_charges_command(
                "/gastos 999999999999999999999999999",
                "",
                context(Locale::Es)
            ),
            ChargesCommandPlan::Load { limit: 20, .. }
        ));
        assert_eq!(
            reply_text(plan_charges_command(
                "/charges 1 2",
                "",
                context(Locale::En)
            ))
            .as_deref(),
            Some("Usage: /charges [count]")
        );
    }

    #[test]
    fn renders_itemized_history_timezone_payer_and_next_page() -> Result<(), String> {
        let page = ChargeHistoryPage {
            groups: vec![
                ChargeHistoryGroup {
                    cursor_id: 30,
                    created_at: "2026-08-26T17:32:00+00:00".to_owned(),
                    entries: vec![ChargeHistoryEntry {
                        id: 30,
                        event_type: "ai_settlement_result".to_owned(),
                        metadata: json!({
                            "charged_credit_units_total": 8,
                            "payer_scope": "user",
                            "model_breakdown": [{"kind":"chat","usd_micros":30}],
                            "tool_breakdown": [
                                {"tool":"web_search","count":1,"usd_micros":20},
                                {"tool":"web_search","count":1,"usd_micros":30}
                            ]
                        }),
                    }],
                },
                ChargeHistoryGroup {
                    cursor_id: 29,
                    created_at: "2026-08-26 16:00:00+00".to_owned(),
                    entries: vec![ChargeHistoryEntry {
                        id: 29,
                        event_type: "ai_settlement_result".to_owned(),
                        metadata: json!({
                            "usage_tag":"auto_audio_media",
                            "charged_credit_units_total":7,
                            "payer_scope":"chat"
                        }),
                    }],
                },
            ],
            has_newer: false,
            has_older: true,
            newer_cursor: Some(30),
            older_cursor: Some(29),
        };
        let (text, keyboard) = render_charge_history_page(&page, 55, 2, -180, Locale::Es);
        assert_eq!(
            text,
            "Gastos de IA\n\n26/08 14:32 | 0.08 cr\n  respuesta 0.03 cr\n  web (2x) 0.05 cr\n\n26/08 13:00 | audio: 0.07 cr (grupo)"
        );
        let keyboard = keyboard.ok_or("history keyboard")?;
        assert_eq!(keyboard.inline_keyboard[0][0].text, "Más antiguos ›");
        assert_eq!(
            keyboard.inline_keyboard[0][0].callback_data.as_deref(),
            Some("chg:55:2:o:29:-180")
        );
        Ok(())
    }

    #[test]
    fn empty_page_and_page_buttons_have_text_in_each_locale() {
        let empty = ChargeHistoryPage {
            groups: Vec::new(),
            has_newer: false,
            has_older: false,
            newer_cursor: None,
            older_cursor: None,
        };
        // Telegram rejects empty message text, so a missing label would lose the reply.
        for (locale, text) in [
            (Locale::Es, "No tenés gastos de IA recientes"),
            (Locale::En, "You have no recent AI spending"),
        ] {
            assert_eq!(
                render_charge_history_page(&empty, 55, 10, 0, locale).0,
                text
            );
        }
        let middle = ChargeHistoryPage {
            groups: vec![ChargeHistoryGroup {
                cursor_id: 20,
                created_at: "2026-08-26T17:32:00+00:00".to_owned(),
                entries: vec![ChargeHistoryEntry {
                    id: 20,
                    event_type: "ai_settlement_result".to_owned(),
                    metadata: json!({"charged_credit_units_total": 8, "payer_scope": "chat"}),
                }],
            }],
            has_newer: true,
            has_older: true,
            newer_cursor: Some(20),
            older_cursor: Some(20),
        };
        let navigation = |locale: Locale| {
            let (text, keyboard) = render_charge_history_page(&middle, 55, 10, 0, locale);
            let buttons = keyboard
                .and_then(|keyboard| keyboard.inline_keyboard.first().cloned())
                .unwrap_or_default();
            (
                text,
                buttons
                    .into_iter()
                    .map(|button| button.text)
                    .collect::<Vec<_>>(),
            )
        };
        let (text, buttons) = navigation(Locale::Es);
        assert!(text.ends_with("(grupo)"), "{text}");
        assert_eq!(buttons, ["‹ Más recientes", "Más antiguos ›"]);
        let (text, buttons) = navigation(Locale::En);
        assert!(text.ends_with("(group)"), "{text}");
        assert_eq!(buttons, ["‹ Newer", "Older ›"]);
    }

    #[test]
    fn renders_youtube_transcript_charge_in_each_locale() {
        let page = ChargeHistoryPage {
            groups: vec![ChargeHistoryGroup {
                cursor_id: 30,
                created_at: "2026-08-26T17:32:00+00:00".to_owned(),
                entries: vec![ChargeHistoryEntry {
                    id: 30,
                    event_type: "ai_settlement_result".to_owned(),
                    metadata: json!({
                        "charged_credit_units_total": 60,
                        "tool_breakdown": [{
                            "tool": "youtube_transcript",
                            "provider": "supadata",
                            "count": 1,
                            "usd_micros": 3000
                        }]
                    }),
                }],
            }],
            has_newer: false,
            has_older: false,
            newer_cursor: Some(30),
            older_cursor: Some(30),
        };
        assert_eq!(
            render_charge_history_page(&page, 55, 10, -180, Locale::Es).0,
            "Gastos de IA\n\n26/08 14:32 | transcripción: 0.60 cr"
        );
        assert_eq!(
            render_charge_history_page(&page, 55, 10, -180, Locale::En).0,
            "AI spending\n\n26/08 14:32 | transcript: 0.60 cr"
        );
    }

    #[test]
    fn renders_compaction_pending_split_payers_and_empty_page() {
        let page = ChargeHistoryPage {
            groups: vec![ChargeHistoryGroup {
                cursor_id: 12,
                created_at: "2026-08-26T17:00:00+00:00".to_owned(),
                entries: vec![
                    ChargeHistoryEntry {
                        id: 12,
                        event_type: "memory_compaction_settlement".to_owned(),
                        metadata: json!({"actual_credit_units":2,"source":"user"}),
                    },
                    ChargeHistoryEntry {
                        id: 11,
                        event_type: "ai_reserve".to_owned(),
                        metadata: json!({
                            "usage_tag":"memory_compaction:1:m2",
                            "charged_credit_units_total":107,
                            "billing_pending":true,
                            "payer_breakdown":[
                                {"scope":"chat","credit_units":100},
                                {"scope":"user","credit_units":7}
                            ]
                        }),
                    },
                    ChargeHistoryEntry {
                        id: 10,
                        event_type: "ai_settlement_result".to_owned(),
                        metadata: json!({
                            "charged_credit_units_total":8,
                            "payer_breakdown":[
                                {"scope":"user","credit_units":3},
                                {"scope":"chat","credit_units":5}
                            ]
                        }),
                    },
                ],
            }],
            has_newer: false,
            has_older: false,
            newer_cursor: Some(12),
            older_cursor: Some(12),
        };
        assert_eq!(
            render_charge_history_page(&page, 55, 10, 0, Locale::Es).0,
            "Gastos de IA\n\n26/08 17:00 | 1.17 cr (grupo 1.05, personal 0.12)\n  respuesta 0.08 cr\n  memoria 0.02 cr\n  memoria 1.07 cr (pendiente)"
        );
        let empty = ChargeHistoryPage {
            groups: Vec::new(),
            has_newer: false,
            has_older: false,
            newer_cursor: None,
            older_cursor: None,
        };
        assert_eq!(
            render_charge_history_page(&empty, 55, 10, 0, Locale::En).0,
            "You have no recent AI spending"
        );
    }

    #[test]
    fn callback_plan_validates_bounds_direction_and_owner() {
        assert_eq!(
            plan_charge_history_callback(Some("cb-1"), "chg:55:2:o:29:-180", Some(55), Locale::Es,),
            ChargeHistoryCallbackPlan::Load {
                owner_id: 55,
                limit: 2,
                direction: ChargeHistoryDirection::Older,
                cursor_id: 29,
                timezone_minutes: -180,
            }
        );
        assert!(matches!(
            plan_charge_history_callback(Some("cb-1"), "chg:55:20:n:30:840", Some(55), Locale::En,),
            ChargeHistoryCallbackPlan::Load {
                direction: ChargeHistoryDirection::Newer,
                ..
            }
        ));
        for (data, requester, expected) in [
            ("chg:55:0:o:29:-180", Some(55), "This button expired"),
            ("chg:55:21:o:29:-180", Some(55), "This button expired"),
            ("chg:55:2:o:0:-180", Some(55), "This button expired"),
            ("chg:55:2:o:-29:-180", Some(55), "This button expired"),
            ("chg:55:2:o:29:841", Some(55), "This button expired"),
            ("chg:55:2:o:29:-841", Some(55), "This button expired"),
            ("chg:55:2:x:29:-180", Some(55), "This button expired"),
            ("chg:55:2:o:29:-180", Some(99), "This history is not yours"),
        ] {
            assert_eq!(
                callback_alert(plan_charge_history_callback(
                    Some("cb"),
                    data,
                    requester,
                    Locale::En
                )),
                Some((expected.to_owned(), true))
            );
        }
        assert_eq!(
            plan_charge_history_callback(None, "broken", None, Locale::Es),
            ChargeHistoryCallbackPlan::Answer(None)
        );
    }

    #[test]
    fn command_plan_rejects_other_commands_missing_billing_users_and_bad_counts() {
        assert_eq!(
            plan_charges_command("/start", "", context(Locale::En)),
            ChargesCommandPlan::NotHandled
        );
        let unavailable = ChargesCommandContext {
            billing_available: false,
            ..context(Locale::En)
        };
        assert_eq!(
            reply_text(plan_charges_command("/charges", "", unavailable)).as_deref(),
            Some("AI credits are unavailable right now. Try again later or tell the admin")
        );
        for (locale, expected) in [
            (
                Locale::Es,
                "No pude identificar tu usuario para ver tus gastos",
            ),
            (
                Locale::En,
                "I could not identify your user to load your spending",
            ),
        ] {
            let anonymous = ChargesCommandContext {
                user_id: None,
                ..context(locale)
            };
            assert_eq!(
                reply_text(plan_charges_command("/charges", "", anonymous)).as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            reply_text(plan_charges_command("/charges 0", "", context(Locale::En))).as_deref(),
            Some("Usage: /charges [count]")
        );
        assert_eq!(
            reply_text(plan_charges_command(
                "/gastos muchos",
                "",
                context(Locale::Es)
            ))
            .as_deref(),
            Some("Mandalo así: /charges [cantidad]")
        );
        // A load plan is not a reply.
        assert_eq!(
            reply_text(plan_charges_command("/charges", "", context(Locale::En))),
            None
        );
    }

    #[test]
    fn callback_helpers_localize_ownership_and_build_answers() {
        assert_eq!(ChargeHistoryDirection::Older.as_str(), "older");
        assert_eq!(ChargeHistoryDirection::Newer.as_str(), "newer");
        assert_eq!(
            callback_alert(plan_charge_history_callback(
                Some("cb"),
                "chg:55:2:o:29:-180",
                Some(1),
                Locale::Es
            )),
            Some(("Este historial no es tuyo".to_owned(), true))
        );
        assert_eq!(
            callback_alert(plan_charge_history_callback(
                Some("cb"),
                "chg:55:2:o:29:-180",
                Some(55),
                Locale::Es
            )),
            None
        );
        assert_eq!(
            charge_callback_answer(Some("cb-9"), Some("Listo"), false),
            Some(TelegramAction::AnswerCallback {
                callback_id: "cb-9".to_owned(),
                text: Some("Listo".to_owned()),
                show_alert: false,
            })
        );
        assert_eq!(charge_callback_answer(None, Some("Listo"), true), None);
        assert_eq!(label(Locale::En, "unknown"), "");
    }

    fn single_entry_group(
        cursor_id: i64,
        created_at: &str,
        event_type: &str,
        metadata: serde_json::Value,
    ) -> ChargeHistoryGroup {
        ChargeHistoryGroup {
            cursor_id,
            created_at: created_at.to_owned(),
            entries: vec![ChargeHistoryEntry {
                id: cursor_id,
                event_type: event_type.to_owned(),
                metadata,
            }],
        }
    }

    #[test]
    fn derives_charged_units_from_reserves_settlements_and_legacy_fields() {
        let page = ChargeHistoryPage {
            groups: vec![
                single_entry_group(
                    5,
                    "2026-08-26T17:00:00Z",
                    "ai_reserve",
                    json!({"reserved_credits": "25"}),
                ),
                single_entry_group(
                    4,
                    "2026-08-26T17:00:00-03:00",
                    "ai_settlement_result",
                    json!({
                        "usage_tag": "youtube_transcript:1",
                        "reserved_credit_units_total": 100,
                        "refunded_credit_units": 30,
                        "extra_charged_credits": 5,
                        "debt_applied_credit_units": 2
                    }),
                ),
                single_entry_group(
                    3,
                    "2026-08-26T17:00:00+05:30",
                    "ai_settlement_result",
                    json!({"usage_tag": "image_generation", "settled_credits": 12}),
                ),
                single_entry_group(
                    2,
                    "2026-08-26T17:00",
                    "ai_settlement_result",
                    json!({"reserved_credits": 10, "refunded_credits": 50}),
                ),
                single_entry_group(
                    1,
                    "2026-08-26T17:00",
                    "memory_compaction_settlement",
                    json!({"actual_credit_units": 3}),
                ),
            ],
            has_newer: true,
            has_older: false,
            newer_cursor: Some(40),
            older_cursor: None,
        };
        let (text, keyboard) = render_charge_history_page(&page, 55, 3, 0, Locale::En);
        assert_eq!(
            text,
            "AI spending\n\n\
             26/08 17:00 | response: 0.25 cr (pending)\n\n\
             26/08 20:00 | transcript: 0.77 cr\n\n\
             26/08 11:30 | image: 0.12 cr\n\n\
             26/08 17:00 | response: 0.00 cr\n\n\
             26/08 17:00 | memory: 0.03 cr"
        );
        let rows = keyboard.map(|keyboard| keyboard.inline_keyboard);
        let first_row = rows.as_ref().and_then(|rows| rows.first());
        assert_eq!(
            first_row.map(|row| (row[0].text.as_str(), row[0].callback_data.as_deref())),
            Some(("‹ Newer", Some("chg:55:3:n:40:0")))
        );
        assert_eq!(rows.map(|rows| rows.len()), Some(2));
    }

    #[test]
    fn allocates_rounded_components_and_ranks_them() {
        let metadata = json!({
            "charged_credit_units_total": 10,
            "model_breakdown": [
                {"kind": "chat", "usd_micros": 10},
                {"kind": "chat", "usd_micros": 10},
                {"kind": "transcribe", "usd_micros": 10},
                {"kind": "vision", "usd_micros": 10}
            ],
            "tool_breakdown": [
                {"tool": "calculator", "count": 1, "usd_micros": 10},
                {"tool": "web_search", "count": 1, "usd_micros": 10}
            ]
        });
        let page = ChargeHistoryPage {
            groups: vec![single_entry_group(
                9,
                "2026-08-26T17:00:00+00:00",
                "ai_settlement_result",
                metadata,
            )],
            has_newer: false,
            has_older: false,
            newer_cursor: None,
            older_cursor: None,
        };
        // Largest remainders receive the leftover units in their original order.
        assert_eq!(
            render_charge_history_page(&page, 55, 10, 0, Locale::En).0,
            "AI spending\n\n26/08 17:00 | 0.10 cr\n  response 0.03 cr\n  audio 0.02 cr\n  image 0.02 cr\n  web 0.01 cr\n  tool 0.02 cr"
        );
        assert_eq!(
            render_charge_history_page(&page, 55, 10, 0, Locale::Es).0,
            "Gastos de IA\n\n26/08 17:00 | 0.10 cr\n  respuesta 0.03 cr\n  audio 0.02 cr\n  imagen 0.02 cr\n  web 0.01 cr\n  herramienta 0.02 cr"
        );
    }

    #[test]
    fn memory_compaction_is_listed_after_tools_and_transcripts() {
        // The compaction entry comes first in the group, so only its rank can move it last.
        let page = ChargeHistoryPage {
            groups: vec![ChargeHistoryGroup {
                cursor_id: 8,
                created_at: "2026-08-26T17:00:00+00:00".to_owned(),
                entries: vec![
                    ChargeHistoryEntry {
                        id: 8,
                        event_type: "memory_compaction_settlement".to_owned(),
                        metadata: json!({"actual_credit_units": 2}),
                    },
                    ChargeHistoryEntry {
                        id: 7,
                        event_type: "ai_settlement_result".to_owned(),
                        metadata: json!({
                            "charged_credit_units_total": 9,
                            "model_breakdown": [{"kind": "chat", "usd_micros": 10}],
                            "tool_breakdown": [
                                {"tool": "calculator", "count": 1, "usd_micros": 10},
                                {"tool": "youtube_transcript", "count": 1, "usd_micros": 10}
                            ]
                        }),
                    },
                ],
            }],
            has_newer: false,
            has_older: false,
            newer_cursor: None,
            older_cursor: None,
        };
        assert_eq!(
            render_charge_history_page(&page, 55, 10, 0, Locale::En).0,
            "AI spending\n\n26/08 17:00 | 0.11 cr\n  response 0.03 cr\n  tool 0.03 cr\n  transcript 0.03 cr\n  memory 0.02 cr"
        );
        assert_eq!(
            render_charge_history_page(&page, 55, 10, 0, Locale::Es).0,
            "Gastos de IA\n\n26/08 17:00 | 0.11 cr\n  respuesta 0.03 cr\n  herramienta 0.03 cr\n  transcripción 0.03 cr\n  memoria 0.02 cr"
        );
    }

    #[test]
    fn invalid_or_missing_timestamps_render_without_a_date() {
        for (created_at, expected) in [
            ("short", None),
            ("2026-xx-26T17:00", None),
            ("2026-13-26T17:00", None),
            ("2026-04-31T17:00", None),
            ("2023-02-29T10:00", None),
            ("2024-02-29T10:00", Some("29/02 10:00")),
            ("2026-08-26T24:00", None),
            ("2026-08-26T23:60", None),
            ("1900-02-29T10:00", None),
            ("2000-02-29T10:00", Some("29/02 10:00")),
        ] {
            for (locale, fallback) in [(Locale::Es, "sin fecha"), (Locale::En, "no date")] {
                let page = ChargeHistoryPage {
                    groups: vec![single_entry_group(
                        1,
                        created_at,
                        "ai_settlement_result",
                        json!({"settled_credit_units": 1}),
                    )],
                    has_newer: false,
                    has_older: false,
                    newer_cursor: None,
                    older_cursor: None,
                };
                let text = render_charge_history_page(&page, 55, 10, 0, locale).0;
                let stamp = text
                    .lines()
                    .nth(2)
                    .and_then(|line| line.split(" | ").next())
                    .unwrap_or_default()
                    .to_owned();
                assert_eq!(stamp, expected.unwrap_or(fallback), "{created_at}");
            }
        }
    }

    #[test]
    fn page_buttons_need_both_a_flag_and_a_cursor() {
        let page = |has_newer: bool,
                    newer_cursor: Option<i64>,
                    has_older: bool,
                    older_cursor: Option<i64>| {
            ChargeHistoryPage {
                groups: vec![single_entry_group(
                    1,
                    "2026-08-26T17:00",
                    "ai_settlement_result",
                    json!({"settled_credit_units": 1}),
                )],
                has_newer,
                has_older,
                newer_cursor,
                older_cursor,
            }
        };
        let buttons = |page: ChargeHistoryPage| {
            format!(
                "{:?}",
                render_charge_history_page(&page, 55, 10, 0, Locale::En).1
            )
        };
        assert!(buttons(page(true, Some(3), true, Some(1))).contains(":n:3:"));
        assert!(buttons(page(true, Some(3), true, Some(1))).contains(":o:1:"));
        let without_cursors = buttons(page(true, None, true, None));
        assert!(!without_cursors.contains(":n:") && !without_cursors.contains(":o:"));
    }

    #[test]
    fn audio_seconds_and_usage_tags_pick_the_activity_label() {
        let page = ChargeHistoryPage {
            groups: vec![
                single_entry_group(
                    3,
                    "2026-08-26T17:00:00Z",
                    "ai_settlement_result",
                    json!({"usage_tag": "transcribe:1", "settled_credits": 1}),
                ),
                single_entry_group(
                    2,
                    "2026-08-26T17:00:00Z",
                    "ai_settlement_result",
                    json!({"usage_tag": "vision_question", "settled_credits": 1}),
                ),
                single_entry_group(
                    1,
                    "2026-08-26T17:00:00Z",
                    "ai_settlement_result",
                    json!({
                        "charged_credit_units_total": 2,
                        "model_breakdown": [
                            {"kind": "chat", "audio_seconds": 5, "usd_micros": 10},
                            {"kind": "chat", "usd_micros": 10}
                        ]
                    }),
                ),
            ],
            has_newer: false,
            has_older: false,
            newer_cursor: None,
            older_cursor: None,
        };
        assert_eq!(
            render_charge_history_page(&page, 55, 3, 0, Locale::En).0,
            "AI spending\n\n\
             26/08 17:00 | audio: 0.01 cr\n\n\
             26/08 17:00 | image: 0.01 cr\n\n\
             26/08 17:00 | 0.02 cr\n  response 0.01 cr\n  audio 0.01 cr"
        );
    }
}
