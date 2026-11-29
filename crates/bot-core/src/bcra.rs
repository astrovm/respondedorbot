//! BCRA market-variable normalization and deterministic command formatting.

use unicode_normalization::UnicodeNormalization;

use crate::calendar::{checked_days_from_civil, days_from_civil};
use crate::locale::Locale;
use crate::regex_cache::cached_regex;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BcraVariable {
    pub description: String,
    pub value: String,
    pub date: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BcraBands {
    pub lower: f64,
    pub upper: f64,
    pub date: String,
    pub lower_change: Option<f64>,
    pub upper_change: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ItcrmDetails {
    pub value: f64,
    pub date: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CountryRisk {
    pub value_bps: f64,
    pub delta_one_day: Option<f64>,
    pub valuation_label: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BcraSnapshot {
    pub variables: Vec<BcraVariable>,
    pub bands: Option<BcraBands>,
    pub itcrm: Option<ItcrmDetails>,
    pub country_risk: Option<CountryRisk>,
    pub stale: bool,
}

#[must_use]
pub fn classify_bcra_command(command: &str) -> bool {
    matches!(command, "/bcra" | "/variables")
}

fn normalized(value: &str) -> String {
    value
        .nfkd()
        .filter(char::is_ascii)
        .collect::<String>()
        .to_lowercase()
}

fn matches(value: &str, pattern: &'static str) -> bool {
    cached_regex(pattern).is_some_and(|regex| regex.is_match(&normalized(value)))
}

fn trimmed(value: f64, decimals: usize) -> String {
    let formatted = format!("{value:.decimals$}");
    // Whole numbers have no fractional zeros to drop: 700 must stay 700.
    if !formatted.contains('.') {
        return formatted;
    }
    formatted
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

/// Country risk shows one decimal below 100 bps and none from 100 up.
fn risk_decimals(bps: f64) -> usize {
    usize::from(bps.abs() < 100.0)
}

fn format_bcra_value(value: &str, percentage: bool) -> String {
    let normalized = if percentage {
        value.replace(',', ".")
    } else {
        value.replace('.', "").replace(',', ".")
    };
    let Ok(number) = normalized.parse::<f64>() else {
        return if percentage {
            format!("{value}%")
        } else {
            value.to_owned()
        };
    };
    if percentage {
        return if number >= 10.0 {
            format!("{number:.1}%")
        } else {
            format!("{number:.2}%")
        };
    }
    if number >= 1_000.0 {
        return grouped(number, 0);
    }
    format!("{number:.2}")
}

/// The BCRA publishes values as `1.250,75`; show them as `1,250.75`.
fn source_number(value: &str) -> String {
    crate::output_format::readable_number(&value.replace('.', "").replace(',', "."))
}

fn grouped(value: f64, decimals: usize) -> String {
    let rendered = format!("{value:.decimals$}");
    let (whole, fractional) = rendered.split_once('.').unwrap_or((&rendered, ""));
    let negative = whole.starts_with('-');
    let digits = whole.trim_start_matches('-');
    let mut output = String::new();
    if negative {
        output.push('-');
    }
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            output.push(',');
        }
        output.push(character);
    }
    if !fractional.is_empty() {
        output.push('.');
        output.push_str(fractional);
    }
    output
}

/// Sources write the same day as `24/09/26` or `24/09/2026`.
fn same_day(date: &str, common_date: Option<&str>) -> bool {
    common_date.is_some_and(|common| short_year(date) == short_year(common))
}

/// Shorten `dd/mm/yyyy` dates to `dd/mm/yy` to keep lines compact.
fn short_year(date: &str) -> String {
    match date.rsplit_once('/') {
        Some((prefix, year)) if year.len() == 4 && year.starts_with("20") => {
            format!("{prefix}/{}", &year[2..])
        }
        _ => date.to_owned(),
    }
}

fn variable_line(
    variable: &BcraVariable,
    locale: Locale,
    common_date: Option<&str>,
) -> Option<String> {
    let description = variable.description.as_str();
    let value = variable.value.as_str();
    let line = if matches(description, r"base\s*monetaria") {
        match locale {
            Locale::Es => format!(
                "Base monetaria: ${} millones",
                format_bcra_value(value, false)
            ),
            Locale::En => format!(
                "Monetary base: ${} million",
                format_bcra_value(value, false)
            ),
        }
    } else if matches(
        description,
        r"variacion.*mensual.*indice.*precios.*consumidor|inflacion.*mensual",
    ) {
        match locale {
            Locale::Es => format!("Inflación mensual: {}", format_bcra_value(value, true)),
            Locale::En => format!("Monthly inflation: {}", format_bcra_value(value, true)),
        }
    } else if matches(
        description,
        r"mediana.*variacion.*interanual.*(12|doce).*meses.*(relevamiento.*expectativas.*mercado|rem)|inflacion.*esperada",
    ) {
        match locale {
            Locale::Es => format!("Inflación esperada: {}", format_bcra_value(value, true)),
            Locale::En => format!("Expected inflation: {}", format_bcra_value(value, true)),
        }
    } else if matches(
        description,
        r"variacion.*interanual.*indice.*precios.*consumidor|inflacion.*interanual",
    ) {
        match locale {
            Locale::Es => format!("Inflación interanual: {}", format_bcra_value(value, true)),
            Locale::En => format!("Yearly inflation: {}", format_bcra_value(value, true)),
        }
    } else if matches(description, "tamar") {
        format!("TAMAR: {}", format_bcra_value(value, true))
    } else if matches(description, "badlar") {
        format!("BADLAR: {}", format_bcra_value(value, true))
    } else if matches(
        description,
        r"tipo.*cambio.*minorista|minorista.*promedio.*vendedor",
    ) {
        match locale {
            Locale::Es => format!("Dólar minorista: ${}", source_number(value)),
            Locale::En => format!("Retail dollar: ${}", source_number(value)),
        }
    } else if matches(description, r"tipo.*cambio.*mayorista") {
        match locale {
            Locale::Es => format!("Dólar mayorista: ${}", source_number(value)),
            Locale::En => format!("Wholesale dollar: ${}", source_number(value)),
        }
    } else if matches(description, r"unidad.*valor.*adquisitivo|\buva\b") {
        format!("UVA: ${}", source_number(value))
    } else if matches(
        description,
        r"coeficiente.*estabilizacion.*referencia|\bcer\b",
    ) {
        format!("CER: {}", source_number(value))
    } else if matches(description, r"reservas.*internacionales") {
        match locale {
            Locale::Es => format!("Reservas: USD {} millones", format_bcra_value(value, false)),
            Locale::En => format!("Reserves: USD {} million", format_bcra_value(value, false)),
        }
    } else {
        return None;
    };
    if variable.date.is_empty()
        || variable.date == variable.value
        || same_day(&variable.date, common_date)
    {
        Some(line)
    } else {
        Some(format!("{line} ({})", short_year(&variable.date)))
    }
}

fn parse_date(value: &str) -> Option<(i64, i64, i64)> {
    let first = value.split_whitespace().next()?;
    if let Some((year, rest)) = first.split_once('-') {
        let (month, day) = rest.split_once('-')?;
        return existing((year.parse().ok()?, month.parse().ok()?, day.parse().ok()?));
    }
    let mut parts = first.split('/');
    let day = parts.next()?.parse().ok()?;
    let month = parts.next()?.parse().ok()?;
    let raw_year: i64 = parts.next()?.parse().ok()?;
    let year = if raw_year < 100 {
        2_000 + raw_year
    } else {
        raw_year
    };
    existing((year, month, day))
}

/// Keeps only a date that exists, so a bad date from the API is skipped instead of counted.
fn existing(date: (i64, i64, i64)) -> Option<(i64, i64, i64)> {
    checked_days_from_civil(date.0, date.1, date.2).map(|_| date)
}

#[must_use]
pub fn render_bcra(snapshot: &BcraSnapshot, locale: Locale, today_days: i64) -> String {
    if snapshot.variables.is_empty() {
        return match locale {
            Locale::Es => "No pude conseguir las variables del BCRA. Probá más tarde".to_owned(),
            Locale::En => "I could not load the BCRA variables. Try again later".to_owned(),
        };
    }
    let mut latest_days = None;
    const PATTERNS: [&str; 11] = [
        r"base\s*monetaria",
        r"variacion.*mensual.*indice.*precios.*consumidor|inflacion.*mensual",
        r"variacion.*interanual.*indice.*precios.*consumidor|inflacion.*interanual",
        r"mediana.*variacion.*interanual.*(12|doce).*meses.*(relevamiento.*expectativas.*mercado|rem)|inflacion.*esperada",
        "tamar",
        "badlar",
        r"tipo.*cambio.*minorista|minorista.*promedio.*vendedor",
        r"tipo.*cambio.*mayorista",
        r"unidad.*valor.*adquisitivo|\buva\b",
        r"coeficiente.*estabilizacion.*referencia|\bcer\b",
        r"reservas.*internacionales",
    ];
    // A series can match more than one pattern (the REM expectation also reads
    // as year-over-year inflation); list each series once.
    // Match the specific expectation pattern (index 3) before the broader
    // year-over-year one (index 2), then show lines in the usual order.
    let mut matched = Vec::<(usize, &BcraVariable)>::new();
    for index in [0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10] {
        if let Some(variable) = snapshot.variables.iter().find(|variable| {
            matches(&variable.description, PATTERNS[index])
                && !matched
                    .iter()
                    .any(|(_, known)| std::ptr::eq(*known, *variable))
        }) {
            matched.push((index, variable));
        }
    }
    matched.sort_by_key(|(index, _)| *index);
    let shown = matched
        .into_iter()
        .map(|(_, variable)| variable)
        .collect::<Vec<_>>();
    // Most indicators share one publication date; state it once in the title.
    // Count days in one spelling, since sources mix `24/09/26` and `24/09/2026`.
    // Only a day most indicators share becomes the title date.
    let dated = shown
        .iter()
        .filter(|variable| !variable.date.is_empty())
        .count();
    let common_day = shown
        .iter()
        .map(|variable| short_year(&variable.date))
        .filter(|date| !date.is_empty())
        .fold(Vec::<(String, usize)>::new(), |mut counts, date| {
            match counts.iter_mut().find(|(known, _)| *known == date) {
                Some((_, count)) => *count += 1,
                None => counts.push((date, 1)),
            }
            counts
        })
        .into_iter()
        .filter(|(_, count)| *count > 1 && *count * 2 > dated)
        .max_by_key(|(_, count)| *count)
        .map(|(date, _)| date);
    let common_date = common_day.as_deref();
    let mut lines = vec![
        match (locale, common_date) {
            (Locale::Es, Some(date)) => format!("Indicadores del BCRA al {date}"),
            (Locale::En, Some(date)) => format!("BCRA indicators as of {date}"),
            (Locale::Es, None) => "Indicadores del BCRA".to_owned(),
            (Locale::En, None) => "BCRA indicators".to_owned(),
        },
        String::new(),
    ];
    for variable in shown {
        // Every shown variable matched a pattern, so it always has a line.
        lines.extend(variable_line(variable, locale, common_date));
        if let Some((year, month, day)) = parse_date(&variable.date) {
            let candidate = days_from_civil(year, month, day);
            latest_days = Some(latest_days.map_or(candidate, |latest: i64| latest.max(candidate)));
        }
    }
    if let Some(risk) = &snapshot.country_risk {
        let decimals = risk_decimals(risk.value_bps);
        let value = trimmed(risk.value_bps, decimals);
        let mut details = risk.valuation_label.iter().cloned().collect::<Vec<_>>();
        if let Some(delta) = risk.delta_one_day.filter(|delta| delta.abs() >= 0.05) {
            let decimals = risk_decimals(delta);
            // The filter above keeps only nonzero changes.
            let sign = if delta.is_sign_negative() { "-" } else { "+" };
            let change = format!("{sign}{}", trimmed(delta.abs(), decimals));
            details.push(match locale {
                Locale::Es => format!("{change} bps vs ayer"),
                Locale::En => format!("{change} bps from yesterday"),
            });
        }
        let mut line = match locale {
            Locale::Es => format!("Riesgo país: {value} bps"),
            Locale::En => format!("Country risk: {value} bps"),
        };
        if !details.is_empty() {
            line.push_str(&format!(" ({})", details.join(" | ")));
        }
        lines.push(line);
    }
    if let Some(bands) = &snapshot.bands {
        let lower = crate::output_format::readable_number(&trimmed(bands.lower, 2));
        let upper = crate::output_format::readable_number(&trimmed(bands.upper, 2));
        let mut line = match locale {
            Locale::Es => format!("Bandas cambiarias: piso ${lower} / techo ${upper}"),
            Locale::En => format!("Exchange-rate bands: floor ${lower} / ceiling ${upper}"),
        };
        if !bands.date.is_empty() && !same_day(&bands.date, common_date) {
            line.push_str(&format!(" ({})", bands.date));
        }
        lines.push(line);
    }
    if let Some(itcrm) = &snapshot.itcrm {
        let suffix = if itcrm.date.is_empty() || same_day(&itcrm.date, common_date) {
            String::new()
        } else {
            format!(" ({})", itcrm.date)
        };
        lines.push(format!(
            "TCRM: {}{suffix}",
            crate::output_format::readable_number(&trimmed(itcrm.value, 2))
        ));
    }
    let notes_start = lines.len();
    if snapshot.stale {
        lines.push(
            match locale {
                Locale::Es => "No hay actualización nueva del BCRA; te muestro lo último que tengo",
                Locale::En => "There is no new BCRA update; showing the latest data",
            }
            .to_owned(),
        );
    }
    if let Some(latest_days) = latest_days {
        let age = today_days - latest_days;
        if age >= 3 {
            lines.push(match locale {
                Locale::Es => {
                    format!("Los datos del BCRA tienen {age} días de atraso. Chequeá más tarde")
                }
                Locale::En => format!("BCRA data is {age} days old. Check again later"),
            });
        }
    }
    if lines.len() > notes_start {
        lines.insert(notes_start, String::new());
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{
        BcraBands, BcraSnapshot, BcraVariable, CountryRisk, ItcrmDetails, classify_bcra_command,
        render_bcra,
    };
    use crate::calendar::days_from_civil;
    use crate::locale::Locale;

    #[test]
    fn two_digit_years_are_in_this_century() {
        assert_eq!(super::parse_date("15/01/99"), Some((2_099, 1, 15)));
        assert_eq!(super::parse_date("15/01/100"), Some((100, 1, 15)));
        assert_eq!(super::parse_date("2025-01-15"), Some((2_025, 1, 15)));
    }

    #[test]
    fn the_title_date_needs_more_than_half_of_the_variables() {
        let snapshot = |dates: &[&str]| BcraSnapshot {
            variables: [
                "Base monetaria",
                "Tasa TAMAR",
                "Tasa BADLAR",
                "Reservas internacionales",
                "Tipo de cambio mayorista",
            ]
            .iter()
            .zip(dates)
            .map(|(description, date)| BcraVariable {
                description: (*description).to_owned(),
                value: "1,0".to_owned(),
                date: (*date).to_owned(),
            })
            .collect(),
            bands: None,
            itcrm: None,
            country_risk: None,
            stale: false,
        };
        let today = days_from_civil(2025, 1, 20);
        let half = snapshot(&["15/01/2025", "15/01/2025", "16/01/2025", "16/01/2025"]);
        assert!(render_bcra(&half, Locale::En, today).starts_with("BCRA indicators\n\n"));
        // One dated variable is not a shared date.
        let single = snapshot(&["15/01/2025"]);
        assert!(render_bcra(&single, Locale::En, today).starts_with("BCRA indicators\n\n"));
        let most = snapshot(&["15/01/2025", "15/01/2025", "15/01/2025", "16/01/2025"]);
        assert!(
            render_bcra(&most, Locale::En, today).starts_with("BCRA indicators as of 15/01/25\n\n")
        );
        // 3 of 5 is more than half.
        let three_of_five = snapshot(&[
            "15/01/2025",
            "15/01/2025",
            "15/01/2025",
            "16/01/2025",
            "17/01/2025",
        ]);
        assert!(
            render_bcra(&three_of_five, Locale::En, today)
                .starts_with("BCRA indicators as of 15/01/25\n\n")
        );
    }

    #[test]
    fn recognizes_public_aliases() {
        assert!(classify_bcra_command("/bcra"));
        assert!(classify_bcra_command("/variables"));
        assert!(!classify_bcra_command("/variable"));
    }

    #[test]
    fn renders_every_indicator_family_enrichment_and_staleness() {
        let variables = [
            ("Base monetaria", "46.998.823,00"),
            ("Inflación mensual", "5,2"),
            ("Inflación interanual", "150,5"),
            ("Inflación esperada", "3,1"),
            ("Tasa TAMAR", "45,0"),
            ("Tasa BADLAR", "40,5"),
            ("Tipo de cambio minorista promedio vendedor", "1.250,75"),
            ("Tipo de cambio mayorista de referencia", "1.180,25"),
            ("Unidad de Valor Adquisitivo UVA", "500,75"),
            ("Coeficiente de Estabilización de Referencia CER", "0,45"),
            ("Reservas internacionales", "25.000"),
        ]
        .into_iter()
        .map(|(description, value)| BcraVariable {
            description: description.to_owned(),
            value: value.to_owned(),
            // Monthly inflation is published on a different day than the rest.
            date: if description == "Inflación mensual" {
                "31/12/2024".to_owned()
            } else {
                "15/01/2025".to_owned()
            },
        })
        .collect();
        let snapshot = BcraSnapshot {
            variables,
            bands: Some(BcraBands {
                lower: 950.12,
                upper: 1_460.34,
                date: "15/09/25".to_owned(),
                lower_change: Some(1.0),
                upper_change: Some(2.0),
            }),
            itcrm: Some(ItcrmDetails {
                value: 123.45,
                date: "01/02/25".to_owned(),
            }),
            country_risk: Some(CountryRisk {
                value_bps: 685.21,
                delta_one_day: Some(-12.3),
                valuation_label: Some("29/10 12:34".to_owned()),
            }),
            stale: true,
        };
        let text = render_bcra(&snapshot, Locale::Es, days_from_civil(2025, 1, 20));
        for expected in [
            "Indicadores del BCRA al 15/01/25\n\n",
            "Base monetaria: $46,998,823 millones\n",
            "Inflación mensual: 5.20% (31/12/24)",
            "Inflación interanual: 150.5%",
            "Inflación esperada: 3.10%",
            "TAMAR: 45.0%",
            "Dólar minorista: $1,250.75",
            "Reservas: USD 25,000 millones",
            "Riesgo país: 685 bps (29/10 12:34 | -12.3 bps vs ayer)",
            "Bandas cambiarias: piso $950.12 / techo $1,460.34 (15/09/25)",
            "TCRM: 123.45 (01/02/25)",
            "\n\nNo hay actualización nueva del BCRA",
            "Los datos del BCRA tienen 5 días de atraso",
        ] {
            assert!(text.contains(expected), "missing {expected} in {text}");
        }
    }

    #[test]
    fn lists_each_series_once_even_when_it_matches_two_patterns() {
        let variable = |description: &str, value: &str| BcraVariable {
            description: description.to_owned(),
            value: value.to_owned(),
            date: "19/09/25".to_owned(),
        };
        let snapshot = BcraSnapshot {
            variables: vec![
                variable(
                    "Mediana de la variación interanual esperada del índice de precios al consumidor para los próximos 12 meses (REM)",
                    "21,8",
                ),
                variable(
                    "Variación interanual del índice de precios al consumidor",
                    "33,6",
                ),
            ],
            bands: None,
            itcrm: None,
            country_risk: None,
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::Es, 0);
        assert_eq!(text.matches("Inflación esperada: 21.8%").count(), 1);
        assert!(text.contains("Inflación interanual: 33.6%"));
    }

    #[test]
    fn counts_the_same_day_across_both_date_spellings() {
        let variable = |description: &str, date: &str| BcraVariable {
            description: description.to_owned(),
            value: "10,0".to_owned(),
            date: date.to_owned(),
        };
        let snapshot = BcraSnapshot {
            variables: vec![
                variable("Tasa BADLAR", "24/09/26"),
                variable("Tasa TAMAR", "24/09/2026"),
            ],
            bands: None,
            itcrm: None,
            country_risk: None,
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::Es, 0);
        assert!(text.starts_with("Indicadores del BCRA al 24/09/26\n\n"));
        assert!(text.contains("TAMAR: 10.0%\nBADLAR: 10.0%"));
    }

    #[test]
    fn keeps_per_line_dates_when_no_day_has_a_majority() {
        let variable = |description: &str, date: &str| BcraVariable {
            description: description.to_owned(),
            value: "10,0".to_owned(),
            date: date.to_owned(),
        };
        let snapshot = BcraSnapshot {
            variables: vec![
                variable("Tasa TAMAR", "31/08/26"),
                variable("Tasa BADLAR", "31/08/26"),
                variable("Tipo de cambio mayorista de referencia", "20/09/26"),
                variable("Reservas internacionales", "24/09/26"),
            ],
            bands: None,
            itcrm: None,
            country_risk: None,
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::En, 0);
        assert!(text.starts_with("BCRA indicators\n\n"));
        assert!(text.contains("TAMAR: 10.0% (31/08/26)"));
        assert!(text.contains("(24/09/26)"));
    }

    #[test]
    fn shortens_any_four_digit_year() {
        assert_eq!(super::short_year("15/01/2026"), "15/01/26");
        assert_eq!(super::short_year("15/01/26"), "15/01/26");
        assert_eq!(super::short_year("2026-01-15"), "2026-01-15");
        assert!(super::same_day("24/09/26", Some("24/09/2026")));
        assert!(!super::same_day("25/09/26", Some("24/09/2026")));
        assert!(!super::same_day("24/09/26", None));
    }

    #[test]
    fn empty_and_english_snapshots_are_localized() {
        let empty = BcraSnapshot {
            variables: Vec::new(),
            bands: None,
            itcrm: None,
            country_risk: None,
            stale: false,
        };
        assert_eq!(
            render_bcra(&empty, Locale::En, 0),
            "I could not load the BCRA variables. Try again later"
        );
        let snapshot = BcraSnapshot {
            variables: vec![BcraVariable {
                description: "Reservas internacionales".to_owned(),
                value: "25000".to_owned(),
                date: String::new(),
            }],
            bands: None,
            itcrm: None,
            country_risk: Some(CountryRisk {
                value_bps: 55.5,
                delta_one_day: Some(0.01),
                valuation_label: None,
            }),
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::En, 0);
        assert!(text.contains("Reserves: USD 25,000 million"));
        assert!(text.contains("Country risk: 55.5 bps"));
        assert!(!text.contains("yesterday"));
    }

    #[test]
    fn renders_every_english_indicator_with_iso_dates_and_notes() {
        let variables = [
            ("Base monetaria", "46.998.823,00"),
            ("Inflación mensual", "5,2"),
            ("Inflación interanual", "150,5"),
            ("Inflación esperada", "3,1"),
            ("Tipo de cambio minorista promedio vendedor", "1.250,75"),
            ("Tipo de cambio mayorista de referencia", "1.180,25"),
        ]
        .into_iter()
        .map(|(description, value)| BcraVariable {
            description: description.to_owned(),
            value: value.to_owned(),
            date: "2025-01-15".to_owned(),
        })
        .collect();
        let snapshot = BcraSnapshot {
            variables,
            bands: Some(BcraBands {
                lower: 950.0,
                upper: 1_460.5,
                date: String::new(),
                lower_change: None,
                upper_change: None,
            }),
            itcrm: Some(ItcrmDetails {
                value: 99.5,
                date: String::new(),
            }),
            country_risk: Some(CountryRisk {
                value_bps: 700.0,
                delta_one_day: Some(150.0),
                valuation_label: None,
            }),
            stale: true,
        };
        let text = render_bcra(&snapshot, Locale::En, days_from_civil(2025, 1, 25));
        assert_eq!(
            text,
            "BCRA indicators as of 2025-01-15\n\n\
             Monetary base: $46,998,823 million\n\
             Monthly inflation: 5.20%\n\
             Yearly inflation: 150.5%\n\
             Expected inflation: 3.10%\n\
             Retail dollar: $1,250.75\n\
             Wholesale dollar: $1,180.25\n\
             Country risk: 700 bps (+150 bps from yesterday)\n\
             Exchange-rate bands: floor $950 / ceiling $1,460.5\n\
             TCRM: 99.5\n\n\
             There is no new BCRA update; showing the latest data\n\
             BCRA data is 10 days old. Check again later"
        );
    }

    #[test]
    fn spanish_titles_without_a_shared_day_and_unparsable_values_stay_verbatim() {
        let variable = |description: &str, value: &str, date: &str| BcraVariable {
            description: description.to_owned(),
            value: value.to_owned(),
            date: date.to_owned(),
        };
        let snapshot = BcraSnapshot {
            variables: vec![
                variable("Base monetaria", "s/d", "sin fecha"),
                variable("Tasa TAMAR", "n/a", "15/01/2025"),
                variable("Reservas internacionales", "1.500", "2025-01"),
            ],
            bands: None,
            itcrm: Some(ItcrmDetails {
                value: 101.0,
                date: "15/01/25".to_owned(),
            }),
            country_risk: None,
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::Es, 0);
        assert_eq!(
            text,
            "Indicadores del BCRA\n\n\
             Base monetaria: $s/d millones (sin fecha)\n\
             TAMAR: n/a% (15/01/25)\n\
             Reservas: USD 1,500 millones (2025-01)\n\
             TCRM: 101 (15/01/25)"
        );
        let empty = BcraSnapshot {
            variables: Vec::new(),
            ..snapshot
        };
        assert_eq!(
            render_bcra(&empty, Locale::Es, 0),
            "No pude conseguir las variables del BCRA. Probá más tarde"
        );
    }

    #[test]
    fn helpers_group_signed_decimals_and_ignore_unknown_series() {
        assert_eq!(super::grouped(-1_234_567.25, 2), "-1,234,567.25");
        assert_eq!(super::grouped(999.0, 0), "999");
        assert_eq!(
            super::variable_line(
                &BcraVariable {
                    description: "Serie desconocida".to_owned(),
                    value: "1".to_owned(),
                    date: String::new(),
                },
                Locale::En,
                None,
            ),
            None
        );
        assert_eq!(super::parse_date("2025-01"), None);
        assert_eq!(super::parse_date("2025-01-15 10:00"), Some((2025, 1, 15)));
        assert_eq!(super::parse_date("15/01/25"), Some((2025, 1, 15)));
        // Dates that do not exist are skipped.
        for date in [
            "31/02/2025",
            "15/13/2025",
            "2025-00-15",
            "15/9223372036854775807/2025",
        ] {
            assert_eq!(super::parse_date(date), None, "{date}");
        }
    }

    #[test]
    fn dates_matching_the_title_or_the_value_are_not_repeated() {
        let variable = |description: &str, value: &str, date: &str| BcraVariable {
            description: description.to_owned(),
            value: value.to_owned(),
            date: date.to_owned(),
        };
        let snapshot = BcraSnapshot {
            variables: vec![
                variable("Tasa BADLAR", "10,0", "24/09/26"),
                variable("Tasa TAMAR", "10,0", "24/09/2026"),
                // Some sources repeat the value in the date field.
                variable("Reservas internacionales", "25.000", "25.000"),
            ],
            bands: Some(BcraBands {
                lower: 950.0,
                upper: 1_460.0,
                date: "24/09/2026".to_owned(),
                lower_change: None,
                upper_change: None,
            }),
            itcrm: Some(ItcrmDetails {
                value: 123.45,
                date: "24/09/26".to_owned(),
            }),
            country_risk: None,
            stale: false,
        };
        let text = render_bcra(&snapshot, Locale::En, 0);
        assert!(text.starts_with("BCRA indicators as of 24/09/26\n\n"));
        assert!(text.contains("Reserves: USD 25,000 million\n"));
        assert!(text.contains("ceiling $1,460\n"));
        assert!(text.contains("TCRM: 123.45"));
        assert!(!text.contains("(24/09"));
    }

    #[test]
    fn old_four_digit_years_stay_verbatim() {
        assert_eq!(super::short_year("15/01/1999"), "15/01/1999");
    }
}
