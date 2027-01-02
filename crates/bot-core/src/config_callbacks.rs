//! Pure chat-configuration callback state transitions.

use num_bigint::BigInt;

use crate::chat_config::ChatConfig;
use crate::chat_model::ChatModel;
use crate::config_command::{TIMEZONE_OFFSET_MAX, TIMEZONE_OFFSET_MIN};
use crate::image_model::{StandardImageModel, UncensoredImageModel};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfigCallbackInput {
    pub action: String,
    pub value: String,
    pub current_toggle: Option<bool>,
    pub current_creditless_limit: Option<i64>,
    pub numeric_value: Option<i64>,
    pub timezone_min: i64,
    pub timezone_max: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToggleField {
    RandomReplies,
    CommandFollowups,
    AnswerLinkReplies,
    AnswerMediaReplies,
    GroupPaysTasks,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigCallbackEvaluation {
    NoChange,
    GuardCurrent,
    InvalidTimezone,
    InvalidCreditlessLimit,
    SetLanguage(String),
    SetLinkMode(String),
    SetToggle { field: ToggleField, value: bool },
    SetTimezone(i64),
    SetCreditlessLimit(i64),
    SetGroupPaysFirst(bool),
    SetModel(ChatModel),
    SetStandardImageModel(StandardImageModel),
    SetUncensoredImageModel(UncensoredImageModel),
}

pub enum ConfigCallbackDiagnostic {
    InvalidTimezone,
    InvalidCreditlessLimit,
}

pub enum ConfigCallbackOutcome {
    NotHandled,
    Guard,
    Render {
        changed: bool,
        diagnostic: Option<ConfigCallbackDiagnostic>,
    },
}

fn toggle_field(action: &str) -> Option<ToggleField> {
    match action {
        "random" => Some(ToggleField::RandomReplies),
        "followups" => Some(ToggleField::CommandFollowups),
        "answerlinks" => Some(ToggleField::AnswerLinkReplies),
        "answermedia" => Some(ToggleField::AnswerMediaReplies),
        "grouptasks" => Some(ToggleField::GroupPaysTasks),
        _ => None,
    }
}

fn evaluate_creditless(input: &ConfigCallbackInput) -> ConfigCallbackEvaluation {
    if input.value == "current" {
        return ConfigCallbackEvaluation::GuardCurrent;
    }
    let current = input.current_creditless_limit;
    let limit = match input.value.as_str() {
        "none" => Some(0),
        // A negative limit means unlimited and stays as it is; 0 cannot go lower.
        "decrease" => current.map(|value| if value > 0 { value - 1 } else { value }),
        "increase" => current.map(|value| {
            if value < 0 {
                value
            } else {
                value.saturating_add(1)
            }
        }),
        "unlimited" => Some(-1),
        _ => input.numeric_value.filter(|value| *value >= -1),
    };
    limit.map_or(
        ConfigCallbackEvaluation::InvalidCreditlessLimit,
        ConfigCallbackEvaluation::SetCreditlessLimit,
    )
}

/// Evaluate one `cfg:*` callback without executing persistence or Telegram I/O.
#[must_use]
pub fn evaluate_config_callback(input: &ConfigCallbackInput) -> ConfigCallbackEvaluation {
    match (input.action.as_str(), input.value.as_str()) {
        ("language", value @ ("es" | "en" | "auto")) => {
            ConfigCallbackEvaluation::SetLanguage(value.to_owned())
        }
        ("link", value @ ("reply" | "delete" | "off")) => {
            ConfigCallbackEvaluation::SetLinkMode(value.to_owned())
        }
        ("timezone", "current") => ConfigCallbackEvaluation::GuardCurrent,
        ("timezone", _) => {
            input
                .numeric_value
                .map_or(ConfigCallbackEvaluation::InvalidTimezone, |value| {
                    ConfigCallbackEvaluation::SetTimezone(
                        value.clamp(input.timezone_min, input.timezone_max),
                    )
                })
        }
        ("creditless", _) => evaluate_creditless(input),
        ("payer", "group") => ConfigCallbackEvaluation::SetGroupPaysFirst(true),
        ("payer", "members") => ConfigCallbackEvaluation::SetGroupPaysFirst(false),
        ("model", key) => ChatModel::from_key(key).map_or(
            ConfigCallbackEvaluation::NoChange,
            ConfigCallbackEvaluation::SetModel,
        ),
        ("image", value) => {
            if let Some(key) = value.strip_prefix("standard:") {
                StandardImageModel::from_key(key).map_or(
                    ConfigCallbackEvaluation::NoChange,
                    ConfigCallbackEvaluation::SetStandardImageModel,
                )
            } else if let Some(key) = value.strip_prefix("uncensored:") {
                UncensoredImageModel::from_key(key).map_or(
                    ConfigCallbackEvaluation::NoChange,
                    ConfigCallbackEvaluation::SetUncensoredImageModel,
                )
            } else {
                ConfigCallbackEvaluation::NoChange
            }
        }
        (action, value) => toggle_field(action).zip(input.current_toggle).map_or(
            ConfigCallbackEvaluation::NoChange,
            |(field, current)| ConfigCallbackEvaluation::SetToggle {
                field,
                value: match value {
                    "on" => true,
                    "off" => false,
                    // Messages rendered before explicit on/off buttons still flip.
                    _ => !current,
                },
            },
        ),
    }
}

fn parsed_timezone(value: &str) -> Option<i64> {
    let parsed = value.parse::<BigInt>().ok()?;
    let minimum = BigInt::from(TIMEZONE_OFFSET_MIN);
    let maximum = BigInt::from(TIMEZONE_OFFSET_MAX);
    if parsed < minimum {
        Some(TIMEZONE_OFFSET_MIN)
    } else if parsed > maximum {
        Some(TIMEZONE_OFFSET_MAX)
    } else {
        parsed.try_into().ok()
    }
}

/// Plan a complete `cfg:*` transition while preserving Python integer behavior.
#[must_use]
pub fn plan_config_callback(
    data: &str,
    current: &ChatConfig,
) -> (ConfigCallbackOutcome, ChatConfig) {
    let Some(payload) = data.strip_prefix("cfg:") else {
        return (ConfigCallbackOutcome::NotHandled, current.clone());
    };
    let Some((action, value)) = payload.split_once(':') else {
        return (ConfigCallbackOutcome::Guard, current.clone());
    };
    let current_toggle = match action {
        "random" => Some(current.ai_random_replies),
        "followups" => Some(current.ai_command_followups),
        "answerlinks" => Some(!current.ignore_link_fix_followups),
        "answermedia" => Some(!current.ignore_media_replies),
        "grouptasks" => Some(current.group_pays_tasks),
        _ => None,
    };
    if action == "creditless"
        && ((value == "increase" && current.creditless_user_hourly_limit == i64::MAX)
            || (!matches!(
                value,
                "none" | "decrease" | "increase" | "unlimited" | "current"
            ) && value.parse::<BigInt>().is_ok()
                && value.parse::<i64>().is_err()))
    {
        return (ConfigCallbackOutcome::Guard, current.clone());
    }
    let numeric_value = if action == "timezone" {
        parsed_timezone(value)
    } else {
        value.parse().ok()
    };
    let evaluation = evaluate_config_callback(&ConfigCallbackInput {
        action: action.to_owned(),
        value: value.to_owned(),
        current_toggle,
        current_creditless_limit: (action == "creditless")
            .then_some(current.creditless_user_hourly_limit),
        numeric_value,
        timezone_min: TIMEZONE_OFFSET_MIN,
        timezone_max: TIMEZONE_OFFSET_MAX,
    });
    let mut config = current.clone();
    let mut changed = true;
    let diagnostic = match evaluation {
        ConfigCallbackEvaluation::NoChange => {
            changed = false;
            None
        }
        ConfigCallbackEvaluation::GuardCurrent => {
            return (ConfigCallbackOutcome::Guard, current.clone());
        }
        ConfigCallbackEvaluation::InvalidTimezone => {
            changed = false;
            Some(ConfigCallbackDiagnostic::InvalidTimezone)
        }
        ConfigCallbackEvaluation::InvalidCreditlessLimit => {
            changed = false;
            Some(ConfigCallbackDiagnostic::InvalidCreditlessLimit)
        }
        ConfigCallbackEvaluation::SetLanguage(value) => {
            config.language = value;
            None
        }
        ConfigCallbackEvaluation::SetLinkMode(value) => {
            config.link_mode = value;
            None
        }
        ConfigCallbackEvaluation::SetToggle { field, value } => {
            match field {
                ToggleField::RandomReplies => config.ai_random_replies = value,
                ToggleField::CommandFollowups => config.ai_command_followups = value,
                // The stored keys say "ignore", the menu says "answer".
                ToggleField::AnswerLinkReplies => config.ignore_link_fix_followups = !value,
                ToggleField::AnswerMediaReplies => config.ignore_media_replies = !value,
                ToggleField::GroupPaysTasks => config.group_pays_tasks = value,
            }
            None
        }
        ConfigCallbackEvaluation::SetTimezone(value) => {
            config.timezone_offset = value;
            None
        }
        ConfigCallbackEvaluation::SetCreditlessLimit(value) => {
            config.creditless_user_hourly_limit = value;
            None
        }
        ConfigCallbackEvaluation::SetGroupPaysFirst(value) => {
            config.group_pays_first = value;
            None
        }
        ConfigCallbackEvaluation::SetModel(value) => {
            config.ai_model = value;
            None
        }
        ConfigCallbackEvaluation::SetStandardImageModel(value) => {
            config.image_model = value;
            None
        }
        ConfigCallbackEvaluation::SetUncensoredImageModel(value) => {
            config.uncensored_image_model = value;
            None
        }
    };
    (
        ConfigCallbackOutcome::Render {
            changed,
            diagnostic,
        },
        config,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        ConfigCallbackDiagnostic, ConfigCallbackEvaluation, ConfigCallbackInput,
        ConfigCallbackOutcome, ToggleField, evaluate_config_callback, plan_config_callback,
    };
    use crate::chat_config::ChatConfig;
    use crate::chat_model::ChatModel;
    use crate::config_command::TIMEZONE_OFFSET_MAX;

    fn input(action: &str, value: &str) -> ConfigCallbackInput {
        ConfigCallbackInput {
            action: action.to_owned(),
            value: value.to_owned(),
            current_toggle: Some(true),
            current_creditless_limit: Some(5),
            numeric_value: None,
            timezone_min: -12,
            timezone_max: 14,
        }
    }

    fn diagnostic_name(diagnostic: Option<ConfigCallbackDiagnostic>) -> Option<&'static str> {
        diagnostic.map(|diagnostic| match diagnostic {
            ConfigCallbackDiagnostic::InvalidTimezone => "timezone",
            ConfigCallbackDiagnostic::InvalidCreditlessLimit => "creditless",
        })
    }

    fn render_matches(
        plan: (ConfigCallbackOutcome, ChatConfig),
        expected: &ChatConfig,
        expected_changed: bool,
        expected_diagnostic: Option<&str>,
    ) -> bool {
        match plan {
            (
                ConfigCallbackOutcome::Render {
                    changed,
                    diagnostic,
                },
                config,
            ) => {
                config == *expected
                    && changed == expected_changed
                    && diagnostic_name(diagnostic) == expected_diagnostic
            }
            (ConfigCallbackOutcome::NotHandled | ConfigCallbackOutcome::Guard, _) => false,
        }
    }

    #[test]
    fn selects_language_link_and_toggle_updates() {
        assert_eq!(
            evaluate_config_callback(&input("language", "en")),
            ConfigCallbackEvaluation::SetLanguage("en".to_owned())
        );
        assert_eq!(
            evaluate_config_callback(&input("link", "delete")),
            ConfigCallbackEvaluation::SetLinkMode("delete".to_owned())
        );
        assert_eq!(
            evaluate_config_callback(&input("random", "toggle")),
            ConfigCallbackEvaluation::SetToggle {
                field: ToggleField::RandomReplies,
                value: false,
            }
        );
        let mut missing_current = input("followups", "toggle");
        missing_current.current_toggle = None;
        assert_eq!(
            evaluate_config_callback(&missing_current),
            ConfigCallbackEvaluation::NoChange
        );
    }

    #[test]
    fn clamps_timezones_and_distinguishes_current_from_invalid() {
        let mut timezone = input("timezone", "99");
        timezone.numeric_value = Some(99);
        assert_eq!(
            evaluate_config_callback(&timezone),
            ConfigCallbackEvaluation::SetTimezone(14)
        );
        assert_eq!(
            evaluate_config_callback(&input("timezone", "current")),
            ConfigCallbackEvaluation::GuardCurrent
        );
        assert_eq!(
            evaluate_config_callback(&input("timezone", "invalid")),
            ConfigCallbackEvaluation::InvalidTimezone
        );
    }

    #[test]
    fn evaluates_every_creditless_stepper_operation() {
        for (value, expected) in [
            ("none", ConfigCallbackEvaluation::SetCreditlessLimit(0)),
            ("decrease", ConfigCallbackEvaluation::SetCreditlessLimit(4)),
            ("increase", ConfigCallbackEvaluation::SetCreditlessLimit(6)),
            (
                "unlimited",
                ConfigCallbackEvaluation::SetCreditlessLimit(-1),
            ),
            ("current", ConfigCallbackEvaluation::GuardCurrent),
            ("invalid", ConfigCallbackEvaluation::InvalidCreditlessLimit),
        ] {
            assert_eq!(
                evaluate_config_callback(&input("creditless", value)),
                expected
            );
        }

        let mut unlimited = input("creditless", "increase");
        unlimited.current_creditless_limit = Some(-1);
        assert_eq!(
            evaluate_config_callback(&unlimited),
            ConfigCallbackEvaluation::SetCreditlessLimit(-1)
        );
        let mut explicit = input("creditless", "12");
        explicit.numeric_value = Some(12);
        assert_eq!(
            evaluate_config_callback(&explicit),
            ConfigCallbackEvaluation::SetCreditlessLimit(12)
        );
        explicit.numeric_value = Some(-2);
        assert_eq!(
            evaluate_config_callback(&explicit),
            ConfigCallbackEvaluation::InvalidCreditlessLimit
        );
    }

    #[test]
    fn explicit_on_and_off_set_toggles_regardless_of_current_value() {
        for (value, expected) in [("on", true), ("off", false)] {
            for current in [true, false] {
                let mut request = input("random", value);
                request.current_toggle = Some(current);
                assert_eq!(
                    evaluate_config_callback(&request),
                    ConfigCallbackEvaluation::SetToggle {
                        field: ToggleField::RandomReplies,
                        value: expected,
                    }
                );
            }
        }
    }

    #[test]
    fn unknown_or_invalid_choices_do_not_mutate_config() {
        assert_eq!(
            evaluate_config_callback(&input("language", "fr")),
            ConfigCallbackEvaluation::NoChange
        );
        assert_eq!(
            evaluate_config_callback(&input("unknown", "value")),
            ConfigCallbackEvaluation::NoChange
        );
    }

    #[test]
    fn complete_plan_mutates_typed_config_and_preserves_guard_behavior() {
        let current = ChatConfig::default();
        assert!(render_matches(
            plan_config_callback("cfg:random:toggle", &current),
            &ChatConfig {
                ai_random_replies: false,
                ..current.clone()
            },
            true,
            None,
        ));
        assert!(matches!(
            plan_config_callback("cfg:timezone:current", &current),
            (ConfigCallbackOutcome::Guard, _)
        ));
        assert!(matches!(
            plan_config_callback("cfg:broken", &current),
            (ConfigCallbackOutcome::Guard, _)
        ));
        assert!(matches!(
            plan_config_callback("other", &current),
            (ConfigCallbackOutcome::NotHandled, _)
        ));
    }

    #[test]
    fn complete_plan_clamps_arbitrary_timezone_and_defers_unrepresentable_limits() {
        let current = ChatConfig::default();
        assert!(render_matches(
            plan_config_callback(
                "cfg:timezone:999999999999999999999999999999999999",
                &current,
            ),
            &ChatConfig {
                timezone_offset: TIMEZONE_OFFSET_MAX,
                ..current.clone()
            },
            true,
            None,
        ));
        assert!(matches!(
            plan_config_callback(
                "cfg:creditless:999999999999999999999999999999999999",
                &current,
            ),
            (ConfigCallbackOutcome::Guard, _)
        ));
    }

    #[test]
    fn complete_plan_reports_invalid_values_but_still_renders_current_config() {
        let current = ChatConfig::default();
        assert!(render_matches(
            plan_config_callback("cfg:timezone:later", &current),
            &current,
            false,
            Some("timezone"),
        ));
        assert!(render_matches(
            plan_config_callback("cfg:creditless:-2", &current),
            &current,
            false,
            Some("creditless"),
        ));
    }

    #[test]
    fn complete_plan_applies_every_supported_field_transition() {
        let current = ChatConfig::default();
        for (data, expected) in [
            (
                "cfg:language:en",
                ChatConfig {
                    language: "en".to_owned(),
                    ..current.clone()
                },
            ),
            (
                "cfg:link:delete",
                ChatConfig {
                    link_mode: "delete".to_owned(),
                    ..current.clone()
                },
            ),
            (
                "cfg:followups:any-value",
                ChatConfig {
                    ai_command_followups: false,
                    ..current.clone()
                },
            ),
            (
                "cfg:answerlinks:toggle",
                ChatConfig {
                    ignore_link_fix_followups: false,
                    ..current.clone()
                },
            ),
            (
                "cfg:answermedia:off",
                ChatConfig {
                    ignore_media_replies: true,
                    ..current.clone()
                },
            ),
            (
                "cfg:answermedia:toggle",
                ChatConfig {
                    ignore_media_replies: true,
                    ..current.clone()
                },
            ),
            (
                "cfg:grouptasks:off",
                ChatConfig {
                    group_pays_tasks: false,
                    ..current.clone()
                },
            ),
            (
                "cfg:timezone:-999999999999999999999999999999999999",
                ChatConfig {
                    timezone_offset: super::TIMEZONE_OFFSET_MIN,
                    ..current.clone()
                },
            ),
            (
                "cfg:timezone:2",
                ChatConfig {
                    timezone_offset: 2,
                    ..current.clone()
                },
            ),
            (
                "cfg:creditless:increase",
                ChatConfig {
                    creditless_user_hourly_limit: current.creditless_user_hourly_limit + 1,
                    ..current.clone()
                },
            ),
            (
                "cfg:creditless:unlimited",
                ChatConfig {
                    creditless_user_hourly_limit: -1,
                    ..current.clone()
                },
            ),
        ] {
            assert!(render_matches(
                plan_config_callback(data, &current),
                &expected,
                true,
                None,
            ));
        }

        let maximum = ChatConfig {
            creditless_user_hourly_limit: i64::MAX,
            ..current
        };
        assert!(matches!(
            plan_config_callback("cfg:creditless:increase", &maximum),
            (ConfigCallbackOutcome::Guard, _)
        ));
    }

    #[test]
    fn payer_callbacks_switch_who_pays_first_and_ignore_unknown_values() {
        let members = ChatConfig::default();
        let (outcome, group) = plan_config_callback("cfg:payer:group", &members);
        assert!(matches!(
            outcome,
            ConfigCallbackOutcome::Render {
                changed: true,
                diagnostic: None
            }
        ));
        assert!(group.group_pays_first);
        let (_, back) = plan_config_callback("cfg:payer:members", &group);
        assert!(!back.group_pays_first);
        let (outcome, unchanged) = plan_config_callback("cfg:payer:everyone", &group);
        assert!(matches!(
            outcome,
            ConfigCallbackOutcome::Render { changed: false, .. }
        ));
        assert_eq!(unchanged, group);
    }

    #[test]
    fn model_callbacks_pick_a_model_and_ignore_unknown_ones() {
        let standard = ChatConfig::default();
        let uncensored = ChatConfig {
            ai_model: ChatModel::Uncensored,
            ..standard.clone()
        };
        for (data, current, expected, changed) in [
            ("cfg:model:uncensored", &standard, &uncensored, true),
            ("cfg:model:standard", &uncensored, &standard, true),
            ("cfg:model:other", &uncensored, &uncensored, false),
            ("cfg:model:toggle", &standard, &standard, false),
        ] {
            assert!(
                render_matches(plan_config_callback(data, current), expected, changed, None),
                "{data}"
            );
        }

        let flux = ChatConfig {
            image_model: crate::image_model::StandardImageModel::Flux,
            ..standard.clone()
        };
        let uncensored_seedream = ChatConfig {
            uncensored_image_model: crate::image_model::UncensoredImageModel::Seedream,
            ..standard.clone()
        };
        let lustify = ChatConfig {
            uncensored_image_model: crate::image_model::UncensoredImageModel::Lustify,
            ..standard.clone()
        };
        let uncensored_flux = ChatConfig {
            uncensored_image_model: crate::image_model::UncensoredImageModel::Flux,
            ..standard.clone()
        };
        for (data, current, expected, changed) in [
            ("cfg:image:standard:flux", &standard, &flux, true),
            ("cfg:image:standard:seedream", &flux, &standard, true),
            ("cfg:image:standard:auto", &flux, &flux, false),
            ("cfg:image:standard:other", &flux, &flux, false),
            ("cfg:image:uncensored:lustify", &standard, &lustify, true),
            (
                "cfg:image:uncensored:flux",
                &lustify,
                &uncensored_flux,
                true,
            ),
            (
                "cfg:image:uncensored:seedream",
                &uncensored_flux,
                &uncensored_seedream,
                true,
            ),
            (
                "cfg:image:uncensored:auto",
                &uncensored_seedream,
                &standard,
                true,
            ),
            ("cfg:image:uncensored:qwen", &lustify, &lustify, false),
            ("cfg:image:uncensored:other", &lustify, &lustify, false),
            ("cfg:image:other", &standard, &standard, false),
        ] {
            assert!(
                render_matches(plan_config_callback(data, current), expected, changed, None),
                "{data}"
            );
        }
    }

    #[test]
    fn derived_traits_cover_every_callback_outcome_shape() {
        let input = input("random", "toggle");
        assert_eq!(input.clone(), input);
        assert!(!format!("{input:?}").is_empty());

        let evaluations = [
            ConfigCallbackEvaluation::NoChange,
            ConfigCallbackEvaluation::GuardCurrent,
            ConfigCallbackEvaluation::InvalidTimezone,
            ConfigCallbackEvaluation::InvalidCreditlessLimit,
            ConfigCallbackEvaluation::SetLanguage("en".to_owned()),
            ConfigCallbackEvaluation::SetLinkMode("off".to_owned()),
            ConfigCallbackEvaluation::SetToggle {
                field: ToggleField::CommandFollowups,
                value: false,
            },
            ConfigCallbackEvaluation::SetTimezone(2),
            ConfigCallbackEvaluation::SetCreditlessLimit(7),
            ConfigCallbackEvaluation::SetGroupPaysFirst(true),
            ConfigCallbackEvaluation::SetModel(ChatModel::Uncensored),
            ConfigCallbackEvaluation::SetStandardImageModel(
                crate::image_model::StandardImageModel::GptImage,
            ),
            ConfigCallbackEvaluation::SetUncensoredImageModel(
                crate::image_model::UncensoredImageModel::Anime,
            ),
        ];
        for evaluation in evaluations {
            assert_eq!(evaluation.clone(), evaluation);
            assert!(!format!("{evaluation:?}").is_empty());
        }
    }

    #[test]
    fn non_render_outcomes_never_match_a_rendered_config() {
        let config = ChatConfig::default();
        assert!(!render_matches(
            (ConfigCallbackOutcome::Guard, config.clone()),
            &config,
            false,
            None
        ));
    }

    #[test]
    fn a_creditless_limit_of_zero_increases_to_1_and_does_not_go_below_0() {
        for (value, expected) in [("increase", 1), ("decrease", 0)] {
            let mut zero = input("creditless", value);
            zero.current_creditless_limit = Some(0);
            assert_eq!(
                evaluate_config_callback(&zero),
                ConfigCallbackEvaluation::SetCreditlessLimit(expected),
                "{value}"
            );
        }
        for number in [0, -1] {
            let mut explicit = input("creditless", "n");
            explicit.numeric_value = Some(number);
            assert_eq!(
                evaluate_config_callback(&explicit),
                ConfigCallbackEvaluation::SetCreditlessLimit(number)
            );
        }
    }

    #[test]
    fn decreasing_an_unlimited_creditless_limit_keeps_it_unlimited() {
        let mut unlimited = input("creditless", "decrease");
        unlimited.current_creditless_limit = Some(-1);
        assert_eq!(
            evaluate_config_callback(&unlimited),
            ConfigCallbackEvaluation::SetCreditlessLimit(-1)
        );
    }

    #[test]
    fn non_numeric_creditless_values_are_reported_as_invalid() {
        let current = ChatConfig::default();
        assert!(render_matches(
            plan_config_callback("cfg:creditless:abc", &current),
            &current,
            false,
            Some("creditless"),
        ));
    }
}
