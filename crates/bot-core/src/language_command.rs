//! Pure planning for the `/language` and `/idioma` commands.

use crate::chat_config::ChatConfig;
use crate::command_parsing::parse_command;
use crate::locale::Locale;
use crate::telegram_actions::{SendMessage, TelegramAction};
use crate::telegram_input::{ChatId, MessageId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LanguageCommandPlan {
    NotHandled,
    GroupAuthorizationRequired,
    Action {
        action: Box<TelegramAction>,
        updated_config: Option<ChatConfig>,
    },
}

#[must_use]
pub fn plan_language_command(
    chat_id: ChatId,
    message_id: MessageId,
    message_text: &str,
    bot_name: &str,
    locale: Locale,
    config: &ChatConfig,
    is_group: bool,
) -> LanguageCommandPlan {
    let parsed = parse_command(message_text, bot_name);
    if !matches!(parsed.command.as_str(), "/language" | "/idioma") {
        return LanguageCommandPlan::NotHandled;
    }
    if is_group {
        return LanguageCommandPlan::GroupAuthorizationRequired;
    }

    let requested = parsed.message_text.trim().to_lowercase();
    let (text, updated_config) = if requested.is_empty() {
        let language = match locale {
            Locale::Es => "Español",
            Locale::En => "English",
        };
        let text = match locale {
            Locale::Es => format!("Idioma actual: {language}"),
            Locale::En => format!("Current language: {language}"),
        };
        (text, None)
    } else if !matches!(requested.as_str(), "es" | "en") {
        let text = match locale {
            Locale::Es => "Mandalo así: /language [es|en]",
            Locale::En => "Usage: /language [es|en]",
        };
        (text.to_owned(), None)
    } else {
        let mut updated = config.clone();
        updated.language.clone_from(&requested);
        let text = if requested == "es" {
            "Listo, ahora hablo en español"
        } else {
            "Done, I will speak English now"
        };
        (text.to_owned(), Some(updated))
    };
    let mut message = SendMessage::new(chat_id, &text);
    message.reply_to_message_id = Some(message_id);
    let effective_config = updated_config.as_ref().unwrap_or(config);
    let effective_locale = if effective_config.language == "en" {
        Locale::En
    } else if effective_config.language == "es" {
        Locale::Es
    } else {
        locale
    };
    message.reply_markup = Some(
        crate::config_command::render_config_page(
            effective_config,
            effective_locale,
            // The language page is the same in every menu.
            crate::config_command::ConfigMenu {
                is_group: false,
                uncensored_model: false,
            },
            "language",
        )
        .1,
    );
    LanguageCommandPlan::Action {
        action: Box::new(TelegramAction::SendMessage(message)),
        updated_config,
    }
}

#[cfg(test)]
mod tests {
    use super::{LanguageCommandPlan, plan_language_command};
    use crate::{
        chat_config::ChatConfig,
        locale::Locale,
        telegram_actions::TelegramAction,
        telegram_input::{ChatId, MessageId},
    };

    fn plan(text: &str, locale: Locale, is_group: bool) -> LanguageCommandPlan {
        plan_language_command(
            ChatId(1),
            MessageId(2),
            text,
            "@mybot",
            locale,
            &ChatConfig::default(),
            is_group,
        )
    }

    fn sent_message(
        planned: LanguageCommandPlan,
    ) -> (crate::telegram_actions::SendMessage, Option<ChatConfig>) {
        if let LanguageCommandPlan::Action {
            action,
            updated_config,
        } = planned
            && let TelegramAction::SendMessage(message) = *action
        {
            return (message, updated_config);
        }
        (
            crate::telegram_actions::SendMessage::new(ChatId(0), ""),
            None,
        )
    }

    #[test]
    fn plans_current_usage_and_persisted_language_changes() {
        let cases = [
            ("/language", Locale::Es, "Idioma actual: Español", None),
            ("/idioma nope", Locale::En, "Usage: /language [es|en]", None),
            (
                "/language@mybot en",
                Locale::Es,
                "Done, I will speak English now",
                Some("en"),
            ),
            (
                "/idioma ES",
                Locale::En,
                "Listo, ahora hablo en español",
                Some("es"),
            ),
        ];
        for (input, locale, expected_text, expected_update) in cases {
            let planned = plan(input, locale, false);
            let (message, updated_config) = sent_message(planned);
            assert_eq!(message.text, expected_text);
            assert_eq!(
                updated_config
                    .as_ref()
                    .map(|config| config.language.as_str()),
                expected_update
            );
            assert_eq!(
                message
                    .reply_markup
                    .as_ref()
                    .and_then(|markup| markup.inline_keyboard.first())
                    .map(Vec::len),
                Some(3)
            );
        }
    }

    #[test]
    fn settings_buttons_follow_the_language_just_chosen() {
        let last_row = |input: &str, locale: Locale| {
            let (message, _) = sent_message(plan(input, locale, false));
            message
                .reply_markup
                .and_then(|markup| markup.inline_keyboard.last().cloned())
                .map(|row| {
                    row.into_iter()
                        .map(|button| button.text)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };
        assert_eq!(last_row("/idioma ES", Locale::En), ["‹ Volver", "Cerrar"]);
        assert_eq!(last_row("/language en", Locale::Es), ["‹ Back", "Close"]);
        // Without a change, the chat keeps its own language.
        assert_eq!(last_row("/language", Locale::Es), ["‹ Volver", "Cerrar"]);
        assert_eq!(last_row("/language nope", Locale::En), ["‹ Back", "Close"]);
    }

    #[test]
    fn leaves_groups_and_other_commands_for_their_owners() {
        assert_eq!(
            plan("/language en", Locale::Es, true),
            LanguageCommandPlan::GroupAuthorizationRequired
        );
        assert_eq!(
            plan("/other", Locale::Es, false),
            LanguageCommandPlan::NotHandled
        );
    }

    #[test]
    fn english_current_language_and_spanish_usage_are_localized() {
        let text = |planned: LanguageCommandPlan| sent_message(planned).0.text;
        assert_eq!(
            text(plan("/language", Locale::En, false)),
            "Current language: English"
        );
        assert_eq!(
            text(plan("/idioma xx", Locale::Es, false)),
            "Mandalo así: /language [es|en]"
        );
        assert_eq!(text(plan("/other", Locale::Es, false)), "");
    }
}
