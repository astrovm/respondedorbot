//! Typed outbound Telegram actions produced by application logic.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::media_reply::MediaKind;
use crate::telegram_commands::TelegramCommand;
use crate::telegram_input::{ChatId, MessageId};

pub const MAX_TELEGRAM_TEXT_LENGTH: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ParseMode {
    #[serde(rename = "HTML")]
    Html,
    #[serde(rename = "MarkdownV2")]
    MarkdownV2,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineKeyboardButton {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub callback_data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_text: Option<CopyTextButton>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyTextButton {
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineKeyboardMarkup {
    pub inline_keyboard: Vec<Vec<InlineKeyboardButton>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SendMessage {
    pub chat_id: ChatId,
    pub text: String,
    pub reply_to_message_id: Option<MessageId>,
    pub parse_mode: Option<ParseMode>,
    pub disable_web_page_preview: bool,
    pub reply_markup: Option<InlineKeyboardMarkup>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LabeledPrice {
    pub label: String,
    pub amount: i64,
}

/// Who sees a published command menu. Telegram prefers a chat's own menu,
/// then the all-groups menu, then the default one; within each scope it
/// prefers the menu matching the user's app language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandScope {
    Default,
    AllGroupChats,
    Chat(ChatId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TelegramAction {
    /// Restrict a text send, edit or delete to one Telegram user. The inner
    /// action must never be sent as a public fallback.
    Ephemeral {
        receiver_user_id: i64,
        /// Target for edit/delete only, never a reply target.
        ephemeral_message_id: Option<i64>,
        callback_query_id: Option<String>,
        reply_to_ephemeral_message_id: Option<i64>,
        action: Box<TelegramAction>,
    },
    SetCommands {
        commands: Vec<TelegramCommand>,
        language_code: Option<String>,
        scope: CommandScope,
    },
    SendMessage(SendMessage),
    SendDocument {
        chat_id: ChatId,
        document: Arc<[u8]>,
        file_name: String,
        reply_to_message_id: Option<MessageId>,
        caption: String,
    },
    SendAnimation {
        chat_id: ChatId,
        animation: String,
        reply_to_message_id: Option<MessageId>,
        caption: Option<String>,
    },
    SendVideo {
        chat_id: ChatId,
        video: Arc<[u8]>,
        reply_to_message_id: Option<MessageId>,
        caption: String,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    /// A file the AI chose to share, sent with the Bot API method its kind
    /// needs.
    SendMedia {
        chat_id: ChatId,
        kind: MediaKind,
        file: Arc<[u8]>,
        file_name: String,
        content_type: String,
        reply_to_message_id: Option<MessageId>,
        caption: String,
    },
    SendPhoto {
        chat_id: ChatId,
        photo: Arc<[u8]>,
        reply_to_message_id: Option<MessageId>,
        caption: String,
        parse_mode: Option<ParseMode>,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    EditMessagePhoto {
        chat_id: ChatId,
        message_id: MessageId,
        photo: Arc<[u8]>,
        caption: String,
        parse_mode: Option<ParseMode>,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    SendInvoice {
        chat_id: ChatId,
        title: String,
        description: String,
        payload: String,
        currency: String,
        prices: Vec<LabeledPrice>,
    },
    SendTyping {
        chat_id: ChatId,
    },
    EditMessage {
        chat_id: ChatId,
        message_id: MessageId,
        text: String,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    /// Edits a temporary AI draft without asking Telegram to generate link previews.
    EditMessageNoPreview {
        chat_id: ChatId,
        message_id: MessageId,
        text: String,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    /// Replaces only the buttons of a text or photo message; `None` removes
    /// them.
    EditMessageReplyMarkup {
        chat_id: ChatId,
        message_id: MessageId,
        reply_markup: Option<InlineKeyboardMarkup>,
    },
    DeleteMessage {
        chat_id: ChatId,
        message_id: MessageId,
    },
    AnswerCallback {
        callback_id: String,
        text: Option<String>,
        show_alert: bool,
    },
    AnswerPreCheckout {
        query_id: String,
        ok: bool,
        error_message: Option<String>,
    },
}

#[must_use]
pub fn truncate_text(text: &str) -> String {
    if text.chars().count() <= MAX_TELEGRAM_TEXT_LENGTH {
        return text.to_owned();
    }
    let mut truncated = text
        .chars()
        .take(MAX_TELEGRAM_TEXT_LENGTH - 3)
        .collect::<String>();
    let newline_threshold = MAX_TELEGRAM_TEXT_LENGTH * 4 / 5;
    if let Some(last_newline) = truncated.rfind('\n')
        && truncated[..last_newline].chars().count() > newline_threshold
    {
        truncated.truncate(last_newline);
    }
    truncated.push_str("...");
    truncated
}

impl SendMessage {
    #[must_use]
    pub fn new(chat_id: ChatId, text: &str) -> Self {
        Self {
            chat_id,
            text: truncate_text(text),
            reply_to_message_id: None,
            parse_mode: None,
            disable_web_page_preview: false,
            reply_markup: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        InlineKeyboardButton, InlineKeyboardMarkup, LabeledPrice, MAX_TELEGRAM_TEXT_LENGTH,
        SendMessage, TelegramAction, truncate_text,
    };
    use crate::telegram_input::ChatId;

    #[test]
    fn truncation_preserves_short_and_unicode_text() {
        assert_eq!(truncate_text("hola"), "hola");
        let text = "🦀".repeat(MAX_TELEGRAM_TEXT_LENGTH + 10);
        let actual = truncate_text(&text);
        assert_eq!(actual.chars().count(), MAX_TELEGRAM_TEXT_LENGTH);
        assert!(actual.ends_with("..."));
    }

    #[test]
    fn truncation_prefers_a_late_line_boundary() {
        let prefix = "a".repeat(MAX_TELEGRAM_TEXT_LENGTH * 4 / 5 + 1);
        let text = format!("{prefix}\n{}", "b".repeat(1000));
        assert_eq!(truncate_text(&text), format!("{prefix}..."));

        // A newline exactly four fifths of the way through is kept.
        let boundary = "á".repeat(3276);
        let text = format!("{boundary}\n{}", "b".repeat(1000));
        assert_eq!(
            truncate_text(&text),
            format!("{boundary}\n{}...", "b".repeat(816))
        );

        let middle = format!(
            "{}\n{}",
            "a".repeat(100),
            "b".repeat(MAX_TELEGRAM_TEXT_LENGTH)
        );
        assert_eq!(
            truncate_text(&middle).chars().count(),
            MAX_TELEGRAM_TEXT_LENGTH
        );

        let early = format!("line\n{}", "b".repeat(MAX_TELEGRAM_TEXT_LENGTH + 10));
        assert_eq!(
            truncate_text(&early).chars().count(),
            MAX_TELEGRAM_TEXT_LENGTH
        );
    }

    #[test]
    fn send_message_constructor_applies_safe_defaults() {
        assert_eq!(
            SendMessage::new(ChatId(42), "hello"),
            SendMessage {
                chat_id: ChatId(42),
                text: "hello".to_owned(),
                reply_to_message_id: None,
                parse_mode: None,
                disable_web_page_preview: false,
                reply_markup: None,
            }
        );
    }

    #[test]
    fn keyboard_types_serialize_without_untyped_maps() {
        let keyboard = InlineKeyboardMarkup {
            inline_keyboard: vec![vec![InlineKeyboardButton {
                text: "Open".to_owned(),
                url: Some("https://example.test".to_owned()),
                callback_data: None,
                copy_text: None,
            }]],
        };
        let actual = serde_json::to_value(keyboard);
        assert!(actual.is_ok());
        let actual = actual.unwrap_or(serde_json::Value::Null);
        assert_eq!(
            actual,
            serde_json::json!({
                "inline_keyboard":[[{"text":"Open","url":"https://example.test"}]]
            })
        );
    }

    #[test]
    fn invoice_action_keeps_typed_prices_and_identity() {
        assert_eq!(
            TelegramAction::SendInvoice {
                chat_id: ChatId(42),
                title: "50 credit pack".to_owned(),
                description: "Add credits".to_owned(),
                payload: "topup:p50:42:en".to_owned(),
                currency: "XTR".to_owned(),
                prices: vec![LabeledPrice {
                    label: "50 credits".to_owned(),
                    amount: 25,
                }],
            },
            TelegramAction::SendInvoice {
                chat_id: ChatId(42),
                title: "50 credit pack".to_owned(),
                description: "Add credits".to_owned(),
                payload: "topup:p50:42:en".to_owned(),
                currency: "XTR".to_owned(),
                prices: vec![LabeledPrice {
                    label: "50 credits".to_owned(),
                    amount: 25,
                }],
            }
        );
    }

    #[test]
    fn animation_action_keeps_media_and_reply_identity() {
        assert_eq!(
            TelegramAction::SendAnimation {
                chat_id: ChatId(42),
                animation: "https://example.test/greeting.gif".to_owned(),
                reply_to_message_id: Some(crate::telegram_input::MessageId(7)),
                caption: None,
            },
            TelegramAction::SendAnimation {
                chat_id: ChatId(42),
                animation: "https://example.test/greeting.gif".to_owned(),
                reply_to_message_id: Some(crate::telegram_input::MessageId(7)),
                caption: None,
            }
        );
    }
}
