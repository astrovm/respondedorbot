//! Typed rendering and action planning for chat configuration.

use crate::chat_config::ChatConfig;
use crate::chat_model::ChatModel;
use crate::command_parsing::parse_command;
use crate::image_model::{StandardImageModel, UncensoredImageModel};
use crate::locale::Locale;
use crate::menu_ui::{back, button, close, localized};
use crate::telegram_actions::{
    InlineKeyboardButton, InlineKeyboardMarkup, SendMessage, TelegramAction,
};
use crate::telegram_input::{ChatId, MessageId};

pub const TIMEZONE_OFFSET_MIN: i64 = -12;
pub const TIMEZONE_OFFSET_MAX: i64 = 14;

/// Where the settings menu is shown and what the bot can offer in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigMenu {
    pub is_group: bool,
    /// The bot can reach the uncensored model, so there is one to pick.
    pub uncensored_model: bool,
}

impl ConfigMenu {
    /// Whether this menu has the page at `index` of [`PAGES`].
    fn has_page(self, index: usize) -> bool {
        (self.is_group || index < PRIVATE_PAGES) && (self.uncensored_model || index != MODEL_PAGE)
    }

    fn shows_uncensored_images(self, config: &ChatConfig) -> bool {
        self.uncensored_model && config.ai_model == ChatModel::Uncensored
    }
}

#[must_use]
pub fn offset_text(offset: i64) -> String {
    match offset.cmp(&0) {
        std::cmp::Ordering::Equal => "UTC".to_owned(),
        std::cmp::Ordering::Greater => format!("UTC+{offset}"),
        std::cmp::Ordering::Less => format!("UTC{offset}"),
    }
}

fn selected_label(selected: bool, label: &str) -> String {
    if selected {
        format!("✓ {label}")
    } else {
        label.to_owned()
    }
}

fn on_off_text(enabled: bool, locale: Locale) -> &'static str {
    localized(
        locale,
        if enabled { "Activado" } else { "Desactivado" },
        if enabled { "On" } else { "Off" },
    )
}

/// Explicit on/off buttons, so the selected state never reads as an action.
fn toggle_buttons(action: &str, enabled: bool, locale: Locale) -> Vec<InlineKeyboardButton> {
    vec![
        button(
            selected_label(enabled, on_off_text(true, locale)),
            format!("cfg:{action}:on"),
        ),
        button(
            selected_label(!enabled, on_off_text(false, locale)),
            format!("cfg:{action}:off"),
        ),
    ]
}

fn link_mode_text(mode: &str, locale: Locale) -> &'static str {
    match mode {
        "delete" => localized(locale, "Reemplazar original", "Replace original"),
        "off" => on_off_text(false, locale),
        _ => localized(locale, "Responder con link", "Reply with link"),
    }
}

fn creditless_text(limit: i64) -> String {
    if limit < 0 {
        "∞".to_owned()
    } else {
        limit.to_string()
    }
}

fn payer_text(group_pays_first: bool, locale: Locale) -> &'static str {
    if group_pays_first {
        localized(locale, "Grupo", "Group")
    } else {
        localized(locale, "Cada uno", "Members")
    }
}

fn model_text(model: ChatModel, locale: Locale) -> &'static str {
    match model {
        ChatModel::Standard => localized(locale, "Normal", "Standard"),
        ChatModel::Uncensored => localized(locale, "Sin censura", "Uncensored"),
    }
}

fn image_model_text(config: &ChatConfig, menu: ConfigMenu) -> &'static str {
    if menu.shows_uncensored_images(config) {
        config.uncensored_image_model.label()
    } else {
        config.image_model.label()
    }
}

fn image_model_buttons(config: &ChatConfig, menu: ConfigMenu) -> Vec<InlineKeyboardButton> {
    if menu.shows_uncensored_images(config) {
        UncensoredImageModel::ALL
            .into_iter()
            .map(|model| {
                button(
                    selected_label(config.uncensored_image_model == model, model.label()),
                    format!("cfg:image:uncensored:{}", model.key()),
                )
            })
            .collect()
    } else {
        StandardImageModel::ALL
            .into_iter()
            .map(|model| {
                button(
                    selected_label(config.image_model == model, model.label()),
                    format!("cfg:image:standard:{}", model.key()),
                )
            })
            .collect()
    }
}

/// The options of every page, in the order of [`PAGES`].
fn render_config_keyboard(
    config: &ChatConfig,
    locale: Locale,
    menu: ConfigMenu,
) -> InlineKeyboardMarkup {
    let mut rows = vec![
        vec![
            button(
                selected_label(config.language == "es", "Español"),
                "cfg:language:es".to_owned(),
            ),
            button(
                selected_label(config.language == "en", "English"),
                "cfg:language:en".to_owned(),
            ),
            button(
                selected_label(
                    !matches!(config.language.as_str(), "es" | "en"),
                    localized(locale, "Automático", "Automatic"),
                ),
                "cfg:language:auto".to_owned(),
            ),
        ],
        ["reply", "delete", "off"]
            .into_iter()
            .map(|mode| {
                button(
                    selected_label(config.link_mode == mode, link_mode_text(mode, locale)),
                    format!("cfg:link:{mode}"),
                )
            })
            .collect(),
        toggle_buttons("followups", config.ai_command_followups, locale),
        toggle_buttons("answerlinks", !config.ignore_link_fix_followups, locale),
        vec![
            button(
                "-1 h".to_owned(),
                format!(
                    "cfg:timezone:{}",
                    config
                        .timezone_offset
                        .saturating_sub(1)
                        .max(TIMEZONE_OFFSET_MIN)
                ),
            ),
            button(
                offset_text(config.timezone_offset),
                "cfg:timezone:current".to_owned(),
            ),
            button(
                "+1 h".to_owned(),
                format!(
                    "cfg:timezone:{}",
                    config
                        .timezone_offset
                        .saturating_add(1)
                        .min(TIMEZONE_OFFSET_MAX)
                ),
            ),
        ],
        ChatModel::ALL
            .into_iter()
            .map(|model| {
                button(
                    selected_label(config.ai_model == model, model_text(model, locale)),
                    format!("cfg:model:{}", model.key()),
                )
            })
            .collect(),
        image_model_buttons(config, menu),
    ];
    if menu.is_group {
        rows.push(toggle_buttons("random", config.ai_random_replies, locale));
        rows.push(vec![
            button(
                selected_label(config.group_pays_first, payer_text(true, locale)),
                "cfg:payer:group".to_owned(),
            ),
            button(
                selected_label(!config.group_pays_first, payer_text(false, locale)),
                "cfg:payer:members".to_owned(),
            ),
        ]);
        rows.push(vec![
            button("0".to_owned(), "cfg:creditless:none".to_owned()),
            button("-1".to_owned(), "cfg:creditless:decrease".to_owned()),
            button(
                format!("{}/h", creditless_text(config.creditless_user_hourly_limit)),
                "cfg:creditless:current".to_owned(),
            ),
            button("+1".to_owned(), "cfg:creditless:increase".to_owned()),
            button("∞".to_owned(), "cfg:creditless:unlimited".to_owned()),
        ]);
        rows.push(toggle_buttons(
            "grouptasks",
            config.group_pays_tasks,
            locale,
        ));
        rows.push(toggle_buttons(
            "answermedia",
            !config.ignore_media_replies,
            locale,
        ));
    }
    InlineKeyboardMarkup {
        inline_keyboard: rows,
    }
}

/// The first `PRIVATE_PAGES` pages also exist in private chats.
const PRIVATE_PAGES: usize = 7;
const MODEL_PAGE: usize = 5;
const IMAGE_PAGE: usize = 6;

const PAGES: [&str; 12] = [
    "language",
    "link",
    "followups",
    "answerlinks",
    "timezone",
    "model",
    "image",
    "random",
    "payer",
    "creditless",
    "grouptasks",
    "answermedia",
];

fn titles(locale: Locale) -> [&'static str; 12] {
    match locale {
        Locale::Es => [
            "Idioma",
            "Links",
            "Seguir conversaciones",
            "Contestar replies a links",
            "Zona horaria",
            "Modelo de IA",
            "Modelo de imagen",
            "Respuestas random",
            "Quién paga primero",
            "Mensajes por hora con créditos del grupo",
            "Tareas con créditos del grupo",
            "Contestar replies con solo multimedia",
        ],
        Locale::En => [
            "Language",
            "Links",
            "Follow conversations",
            "Answer replies to links",
            "Timezone",
            "AI model",
            "Image model",
            "Random replies",
            "Who pays first",
            "Messages per hour on group credits",
            "Tasks on group credits",
            "Answer media-only replies",
        ],
    }
}

fn image_description(locale: Locale, uncensored: bool) -> &'static str {
    match (locale, uncensored) {
        (Locale::Es, false) => {
            "Qué modelo genera y edita imágenes en modo normal (OpenRouter, con filtro; cobra el costo real y devuelve lo que sobra de la reserva).\n\n• Seedream 5.5: rápido y económico (~7–9 créditos, reserva 10).\n• FLUX 3.1: realista y detallado (reserva 20 créditos).\n• Nano Banana 3: buenas ediciones y texto (reserva 50 créditos).\n• GPT Image 2.6: máxima calidad (reserva 80 créditos)."
        }
        (Locale::En, false) => {
            "Which model creates and edits pictures in standard mode (OpenRouter, filtered; billed at actual cost and unused hold is refunded).\n\n• Seedream 5.5: fast and affordable (~7–9 credits, 10 credit hold).\n• FLUX 3.1: photorealistic and detailed (20 credit hold).\n• Nano Banana 3: strong edits and text (50 credit hold).\n• GPT Image 2.6: top quality (80 credit hold)."
        }
        (Locale::Es, true) => {
            "Qué modelo genera y edita imágenes en modo sin censura.\n\n• Auto: el chat elige en cada pedido entre los modelos económicos — Seedream 5.5 (con filtro, hasta 10 créditos), Chroma (2 créditos, sin censura), Lustify v8 (2 créditos, sin censura) y Anime (WAI) (2 créditos, sin censura), además de Seedream o Qwen Edit (8 créditos) para editar fotos. Nunca elige automáticamente los más caros (FLUX, Nano Banana, GPT Image).\n\nCon filtro (OpenRouter, cobra el costo real y devuelve lo que sobra de la reserva):\n• Seedream 5.5: rápido y económico (~7–9 créditos, reserva 10).\n• FLUX 3.1: realista y detallado (reserva 20 créditos).\n• Nano Banana 3: buenas ediciones y texto (reserva 50 créditos).\n• GPT Image 2.6: máxima calidad (reserva 80 créditos).\n\nSin censura (servidores privados de Venice, precio fijo):\n• Chroma: fotos realistas (2 créditos).\n• Lustify v8: adulto realista (2 créditos).\n• Anime (WAI): estilo anime (2 créditos).\n\nEditar fotos con modelos de Venice usa Qwen Edit Unrestricted (8 créditos, sin censura). Las imágenes bloqueadas por Venice no se cobran."
        }
        (Locale::En, true) => {
            "Which model creates and edits pictures in uncensored mode.\n\n• Auto: the chat picks per request among the low-cost models — Seedream 5.5 (filtered, up to 10 credits), Chroma (2 credits, uncensored), Lustify v8 (2 credits, uncensored), and Anime (WAI) (2 credits, uncensored), plus Seedream or Qwen Edit (8 credits) for photo edits. Never auto-picks the pricier models (FLUX, Nano Banana, GPT Image).\n\nFiltered (OpenRouter, billed at actual cost; unused hold is refunded):\n• Seedream 5.5: fast and affordable (~7–9 credits, 10 credit hold).\n• FLUX 3.1: photorealistic and detailed (20 credit hold).\n• Nano Banana 3: strong edits and text (50 credit hold).\n• GPT Image 2.6: top quality (80 credit hold).\n\nUncensored (Venice private servers, fixed price):\n• Chroma: realistic photos (2 credits).\n• Lustify v8: adult photorealistic (2 credits).\n• Anime (WAI): anime style (2 credits).\n\nPhoto edits with Venice models use Qwen Edit Unrestricted (8 credits, uncensored). Images blocked by Venice are not charged."
        }
    }
}

fn descriptions(locale: Locale, uncensored_images: bool) -> [&'static str; 12] {
    match locale {
        Locale::Es => [
            "El idioma de mis mensajes, menús y respuestas.",
            "Qué hago cuando alguien manda un link de X, Bluesky, Instagram o Reddit.\n\n• Responder con link: contesto con el link arreglado.\n• Reemplazar original: borro el mensaje y lo vuelvo a mandar arreglado.\n• Desactivado: no toco los links.",
            "Si respondés a una respuesta mía de un comando, sigo la conversación sin que tengas que usar /ask.",
            "Si alguien responde a un link que arreglé, lo tomo como una pregunta para mí.\n\n• Activado: contesto.\n• Desactivado: lo ignoro.",
            "La hora que uso para tareas, recordatorios y fechas.",
            "Qué modelo escribe mis respuestas, los resúmenes y las tareas programadas.\n\n• Normal: DeepSeek vía OpenRouter (~0.04–0.15 créditos por mensaje típico; cobra el uso real).\n• Sin censura: DeepSeek sin filtros vía Venice (~0.07–0.35 créditos por mensaje típico; suele costar un poco más por menor caché). Puede decir o dibujar cosas ofensivas o para adultos.",
            image_description(locale, uncensored_images),
            "De vez en cuando me meto en la charla del grupo aunque nadie me llame.",
            "Quién paga los mensajes de IA de alguien que tiene créditos propios.\n\n• Grupo: paga el grupo hasta el límite por hora, después sus créditos.\n• Cada uno: paga con sus créditos, y el grupo cuando no le alcanzan.",
            "Cuántos mensajes de IA por hora puede usar cada persona con los créditos del grupo.\n\n0 = nadie, ∞ = sin límite",
            "Si está activado, las tareas programadas se pagan igual que un mensaje de IA de quien las creó: cuenta para su límite por hora y sigue la opción de quién paga primero. Si no, las tareas usan solo los créditos personales de quien las creó.",
            "Si alguien me responde solo con multimedia, como un sticker, GIF, foto, video o videomensaje, sin texto, le contesto.\n\n• Activado: contesto.\n• Desactivado: no contesto.\n\nLos audios y las notas de voz los sigo escuchando, y /describe y /transcribe andan igual.",
        ],
        Locale::En => [
            "The language of my messages, menus and replies.",
            "What I do when someone sends an X, Bluesky, Instagram or Reddit link.\n\n• Reply with link: I reply with the fixed link.\n• Replace original: I delete the message and send it again, fixed.\n• Off: I leave links alone.",
            "When you reply to one of my command answers, I keep the conversation going without /ask.",
            "When someone replies to a link I fixed, I treat it as a question for me.\n\n• On: I answer.\n• Off: I ignore it.",
            "The time I use for tasks, reminders and dates.",
            "Which model writes my replies, summaries and scheduled tasks.\n\n• Standard: DeepSeek via OpenRouter (~0.04–0.15 credits per typical reply; billed by actual usage).\n• Uncensored: DeepSeek without filters via Venice (~0.07–0.35 credits per typical reply; usually costs a bit more due to less caching). It may say or draw offensive or adult things.",
            image_description(locale, uncensored_images),
            "Every now and then I join the group conversation without being called.",
            "Who pays for the AI messages of someone with their own credits.\n\n• Group: the group pays up to the hourly limit, then their credits.\n• Members: they pay with their credits, and the group when theirs run out.",
            "How many AI messages per hour each person can use from the group credits.\n\n0 = nobody, ∞ = no limit",
            "When on, scheduled tasks are paid like an AI message from whoever created them: they count toward their hourly limit and follow the who pays first option. When off, tasks use only the personal credits of whoever created them.",
            "When someone replies to me with only media, like a sticker, GIF, photo, video or video message, and no text, I answer.\n\n• On: I answer.\n• Off: I don't answer.\n\nI still listen to audio and voice messages, and /describe and /transcribe keep working.",
        ],
    }
}

#[must_use]
pub fn render_config(
    config: &ChatConfig,
    locale: Locale,
    menu: ConfigMenu,
) -> (String, InlineKeyboardMarkup) {
    render_config_page(config, locale, menu, "home")
}

#[must_use]
pub fn render_config_page(
    config: &ChatConfig,
    locale: Locale,
    menu: ConfigMenu,
    page: &str,
) -> (String, InlineKeyboardMarkup) {
    if page == "help" {
        return (
            localized(
                locale,
                "Cómo funciona\n\nCada cambio se guarda al instante. En grupos, solo los admins pueden cambiar la configuración.\n\nUn mensaje típico de IA cuesta ~0.04–0.15 créditos en modo normal (cobra el uso real).",
                "How it works\n\nEvery change is saved right away. In groups, only admins can change settings.\n\nA typical AI reply costs ~0.04–0.15 credits in standard mode (billed by actual usage).",
            )
            .to_owned(),
            InlineKeyboardMarkup {
                inline_keyboard: vec![vec![
                    back(locale, "cfg:page:home"),
                    close(locale, "cfg:page:close"),
                ]],
            },
        );
    }
    let names = titles(locale);
    let index = PAGES
        .iter()
        .position(|name| *name == page)
        .filter(|index| menu.has_page(*index));
    if let Some(index) = index {
        let descriptions = descriptions(locale, menu.shows_uncensored_images(config));
        let options = render_config_keyboard(config, locale, menu)
            .inline_keyboard
            .remove(index);
        let mut rows = if matches!(index, 1 | IMAGE_PAGE) {
            options.into_iter().map(|b| vec![b]).collect::<Vec<_>>()
        } else {
            vec![options]
        };
        rows.push(vec![
            back(locale, "cfg:page:home"),
            close(locale, "cfg:page:close"),
        ]);
        return (
            format!("{}\n\n{}", names[index], descriptions[index]),
            InlineKeyboardMarkup {
                inline_keyboard: rows,
            },
        );
    }
    let language = match config.language.as_str() {
        "en" => "English",
        "es" => "Español",
        _ => localized(locale, "Automático", "Automatic"),
    };
    let values = [
        language.to_owned(),
        link_mode_text(&config.link_mode, locale).to_owned(),
        on_off_text(config.ai_command_followups, locale).to_owned(),
        on_off_text(!config.ignore_link_fix_followups, locale).to_owned(),
        offset_text(config.timezone_offset),
        model_text(config.ai_model, locale).to_owned(),
        image_model_text(config, menu).to_owned(),
        on_off_text(config.ai_random_replies, locale).to_owned(),
        payer_text(config.group_pays_first, locale).to_owned(),
        creditless_text(config.creditless_user_hourly_limit),
        on_off_text(config.group_pays_tasks, locale).to_owned(),
        on_off_text(!config.ignore_media_replies, locale).to_owned(),
    ];
    let mut rows = (0..PAGES.len())
        .filter(|index| menu.has_page(*index))
        .map(|i| {
            vec![button(
                format!("{}: {}", names[i], values[i]),
                format!("cfg:page:{}", PAGES[i]),
            )]
        })
        .collect::<Vec<_>>();
    rows.push(vec![
        button(localized(locale, "Ayuda", "Help"), "cfg:page:help"),
        close(locale, "cfg:page:close"),
    ]);
    (
        if menu.is_group {
            localized(locale, "Configuración del grupo", "Group settings")
        } else {
            localized(locale, "Configuración", "Settings")
        }
        .to_owned(),
        InlineKeyboardMarkup {
            inline_keyboard: rows,
        },
    )
}

#[must_use]
pub fn plan_config_command(
    chat_id: ChatId,
    message_id: MessageId,
    message_text: &str,
    bot_name: &str,
    locale: Locale,
    config: &ChatConfig,
    menu: ConfigMenu,
) -> Option<TelegramAction> {
    let parsed = parse_command(message_text, bot_name);
    if !matches!(
        parsed.command.as_str(),
        "/config" | "/configs" | "/settings"
    ) {
        return None;
    }
    let (text, reply_markup) = render_config(config, locale, menu);
    let mut message = SendMessage::new(chat_id, &text);
    message.reply_to_message_id = Some(message_id);
    message.reply_markup = Some(reply_markup);
    Some(TelegramAction::SendMessage(message))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUP: ConfigMenu = ConfigMenu {
        is_group: true,
        uncensored_model: false,
    };
    const PRIVATE: ConfigMenu = ConfigMenu {
        is_group: false,
        uncensored_model: false,
    };

    const fn with_models(menu: ConfigMenu) -> ConfigMenu {
        ConfigMenu {
            uncensored_model: true,
            ..menu
        }
    }

    #[test]
    fn home_is_compact_and_shows_current_values_only_in_buttons() {
        for locale in [Locale::Es, Locale::En] {
            for (menu, rows) in [
                (PRIVATE, 7),
                (GROUP, 12),
                (with_models(PRIVATE), 8),
                (with_models(GROUP), 13),
            ] {
                let (text, keyboard) = render_config(&ChatConfig::default(), locale, menu);
                assert!(text.lines().count() <= 3);
                assert!(!text.contains("UTC"));
                assert_eq!(keyboard.inline_keyboard.len(), rows);
                assert!(keyboard.inline_keyboard[4][0].text.contains("UTC-3"));
                assert_eq!(
                    keyboard.inline_keyboard[0][0].callback_data.as_deref(),
                    Some("cfg:page:language")
                );
                assert_eq!(
                    keyboard.inline_keyboard[keyboard.inline_keyboard.len() - 1][1]
                        .callback_data
                        .as_deref(),
                    Some("cfg:page:close")
                );
                for row in &keyboard.inline_keyboard[..rows - 1] {
                    let page = row[0]
                        .callback_data
                        .as_deref()
                        .and_then(|data| data.strip_prefix("cfg:page:"))
                        .unwrap_or_default();
                    let (detail, keyboard) =
                        render_config_page(&ChatConfig::default(), locale, menu, page);
                    let title = detail.lines().next().unwrap_or_default();
                    assert!(row[0].text.starts_with(&format!("{title}: ")), "{page}");
                    assert!(!detail.contains("Elegí"));
                    assert!(
                        keyboard
                            .inline_keyboard
                            .iter()
                            .flatten()
                            .any(|b| b.callback_data.as_deref() == Some("cfg:page:home"))
                    );
                }
            }
        }
    }

    #[test]
    fn link_modes_and_a_zero_creditless_limit_have_their_own_texts() {
        let texts = |markup: &InlineKeyboardMarkup| {
            markup
                .inline_keyboard
                .iter()
                .flatten()
                .map(|button| button.text.clone())
                .collect::<Vec<_>>()
        };
        for (mode, selected, summary) in [
            ("reply", "✓ Reply with link", "Reply with link"),
            ("delete", "✓ Replace original", "Replace original"),
            ("off", "✓ Off", "Off"),
        ] {
            let config = ChatConfig {
                link_mode: mode.to_owned(),
                creditless_user_hourly_limit: 0,
                ..ChatConfig::default()
            };
            let (_, page) = render_config_page(&config, Locale::En, GROUP, "link");
            assert!(
                texts(&page).iter().any(|text| text == selected),
                "{mode}: {:?}",
                texts(&page)
            );
            let (_, home) = render_config(&config, Locale::En, GROUP);
            assert!(
                home.inline_keyboard[1][0]
                    .text
                    .ends_with(&format!(": {summary}")),
                "{}",
                home.inline_keyboard[1][0].text
            );
            assert!(
                home.inline_keyboard[8][0].text.ends_with(": 0"),
                "{}",
                home.inline_keyboard[8][0].text
            );
        }
    }

    #[test]
    fn details_preserve_selected_options_and_timezone_bounds() {
        let config = ChatConfig {
            link_mode: "delete".to_owned(),
            timezone_offset: TIMEZONE_OFFSET_MAX,
            creditless_user_hourly_limit: -1,
            ..ChatConfig::default()
        };
        let (_, links) = render_config_page(&config, Locale::En, GROUP, "link");
        assert!(links.inline_keyboard[1][0].text.starts_with("✓"));
        let (_, timezone) = render_config_page(&config, Locale::En, GROUP, "timezone");
        assert_eq!(
            timezone.inline_keyboard[0][2].callback_data.as_deref(),
            Some("cfg:timezone:14")
        );
        let (_, home) = render_config(&config, Locale::En, GROUP);
        assert!(home.inline_keyboard[8][0].text.ends_with('∞'));
        let config = ChatConfig {
            timezone_offset: TIMEZONE_OFFSET_MIN,
            ..config
        };
        let (_, timezone) = render_config_page(&config, Locale::Es, PRIVATE, "timezone");
        assert_eq!(
            timezone.inline_keyboard[0][0].callback_data.as_deref(),
            Some("cfg:timezone:-12")
        );
    }

    #[test]
    fn payer_page_marks_who_pays_first() {
        for (group_pays_first, selected, es, en) in [
            (
                false,
                1,
                "Quién paga primero: Cada uno",
                "Who pays first: Members",
            ),
            (
                true,
                0,
                "Quién paga primero: Grupo",
                "Who pays first: Group",
            ),
        ] {
            let config = ChatConfig {
                group_pays_first,
                ..ChatConfig::default()
            };
            let (text, page) = render_config_page(&config, Locale::En, GROUP, "payer");
            assert_eq!(
                text,
                "Who pays first\n\nWho pays for the AI messages of someone with their own credits.\n\n• Group: the group pays up to the hourly limit, then their credits.\n• Members: they pay with their credits, and the group when theirs run out."
            );
            let (spanish, _) = render_config_page(&config, Locale::Es, GROUP, "payer");
            assert!(spanish.starts_with("Quién paga primero\n\nQuién paga los mensajes de IA"));
            let options = &page.inline_keyboard[0];
            assert_eq!(
                options
                    .iter()
                    .map(|b| b.callback_data.as_deref())
                    .collect::<Vec<_>>(),
                [Some("cfg:payer:group"), Some("cfg:payer:members")]
            );
            assert!(options[selected].text.starts_with('✓'));
            assert!(!options[1 - selected].text.starts_with('✓'));
            for (locale, label) in [(Locale::Es, es), (Locale::En, en)] {
                let (_, home) = render_config(&config, locale, GROUP);
                assert_eq!(home.inline_keyboard[7][0].text, label);
            }
        }
    }

    #[test]
    fn media_replies_page_shows_answering_not_ignoring() {
        for (ignore_media_replies, selected, es, en) in [
            (
                false,
                0,
                "Contestar replies con solo multimedia: Activado",
                "Answer media-only replies: On",
            ),
            (
                true,
                1,
                "Contestar replies con solo multimedia: Desactivado",
                "Answer media-only replies: Off",
            ),
        ] {
            let config = ChatConfig {
                ignore_media_replies,
                ..ChatConfig::default()
            };
            let (text, page) = render_config_page(&config, Locale::En, GROUP, "answermedia");
            assert!(text.starts_with("Answer media-only replies\n\nWhen someone replies to me"));
            let (spanish, _) = render_config_page(&config, Locale::Es, GROUP, "answermedia");
            assert!(spanish.starts_with("Contestar replies con solo multimedia\n\nSi alguien me"));
            let options = &page.inline_keyboard[0];
            assert_eq!(
                options
                    .iter()
                    .map(|b| b.callback_data.as_deref())
                    .collect::<Vec<_>>(),
                [Some("cfg:answermedia:on"), Some("cfg:answermedia:off")]
            );
            assert!(options[selected].text.starts_with('✓'));
            assert!(!options[1 - selected].text.starts_with('✓'));
            for (locale, label) in [(Locale::Es, es), (Locale::En, en)] {
                let (_, home) = render_config(&config, locale, GROUP);
                assert_eq!(home.inline_keyboard[10][0].text, label);
            }
        }
    }

    #[test]
    fn link_replies_page_shows_answering_not_ignoring() {
        for (ignore, selected, label) in [
            (true, 1, "Answer replies to links: Off"),
            (false, 0, "Answer replies to links: On"),
        ] {
            let config = ChatConfig {
                ignore_link_fix_followups: ignore,
                ..ChatConfig::default()
            };
            let (_, page) = render_config_page(&config, Locale::En, PRIVATE, "answerlinks");
            assert!(page.inline_keyboard[0][selected].text.starts_with('✓'));
            assert_eq!(
                page.inline_keyboard[0][0].callback_data.as_deref(),
                Some("cfg:answerlinks:on")
            );
            let (_, home) = render_config(&config, Locale::En, PRIVATE);
            assert_eq!(home.inline_keyboard[3][0].text, label);
        }
    }

    #[test]
    fn group_tasks_page_marks_whether_the_group_pays() {
        for (group_pays_tasks, selected, es, en) in [
            (
                true,
                0,
                "Tareas con créditos del grupo: Activado",
                "Tasks on group credits: On",
            ),
            (
                false,
                1,
                "Tareas con créditos del grupo: Desactivado",
                "Tasks on group credits: Off",
            ),
        ] {
            let config = ChatConfig {
                group_pays_tasks,
                ..ChatConfig::default()
            };
            let (text, page) = render_config_page(&config, Locale::En, GROUP, "grouptasks");
            assert!(text.starts_with("Tasks on group credits\n\nWhen on, scheduled tasks"));
            let (spanish, _) = render_config_page(&config, Locale::Es, GROUP, "grouptasks");
            assert!(spanish.starts_with("Tareas con créditos del grupo\n\nSi está activado"));
            let options = &page.inline_keyboard[0];
            assert_eq!(
                options
                    .iter()
                    .map(|b| b.callback_data.as_deref())
                    .collect::<Vec<_>>(),
                [Some("cfg:grouptasks:on"), Some("cfg:grouptasks:off")]
            );
            assert!(options[selected].text.starts_with('✓'));
            for (locale, label) in [(Locale::Es, es), (Locale::En, en)] {
                let (_, home) = render_config(&config, locale, GROUP);
                assert_eq!(home.inline_keyboard[9][0].text, label);
            }
        }
    }

    #[test]
    fn language_page_offers_automatic() {
        for (language, selected, home_label) in [
            ("auto", 2, "Idioma: Automático"),
            ("es", 0, "Idioma: Español"),
            ("en", 1, "Idioma: English"),
        ] {
            let config = ChatConfig {
                language: language.to_owned(),
                ..ChatConfig::default()
            };
            let (_, page) = render_config_page(&config, Locale::Es, PRIVATE, "language");
            let options = &page.inline_keyboard[0];
            assert_eq!(
                options[2].callback_data.as_deref(),
                Some("cfg:language:auto")
            );
            assert!(options[selected].text.starts_with('✓'));
            let (_, home) = render_config(&config, Locale::Es, PRIVATE);
            assert_eq!(home.inline_keyboard[0][0].text, home_label);
        }
        let (_, page) = render_config_page(&ChatConfig::default(), Locale::En, PRIVATE, "language");
        assert_eq!(page.inline_keyboard[0][2].text, "✓ Automatic");
    }

    #[test]
    fn model_page_marks_the_picked_model() {
        for (ai_model, selected, es, en) in [
            (
                ChatModel::Standard,
                0,
                "Modelo de IA: Normal",
                "AI model: Standard",
            ),
            (
                ChatModel::Uncensored,
                1,
                "Modelo de IA: Sin censura",
                "AI model: Uncensored",
            ),
        ] {
            let config = ChatConfig {
                ai_model,
                ..ChatConfig::default()
            };
            for menu in [with_models(PRIVATE), with_models(GROUP)] {
                let (text, page) = render_config_page(&config, Locale::En, menu, "model");
                assert_eq!(
                    text,
                    "AI model\n\nWhich model writes my replies, summaries and scheduled tasks.\n\n• Standard: DeepSeek via OpenRouter (~0.04–0.15 credits per typical reply; billed by actual usage).\n• Uncensored: DeepSeek without filters via Venice (~0.07–0.35 credits per typical reply; usually costs a bit more due to less caching). It may say or draw offensive or adult things."
                );
                let (spanish, _) = render_config_page(&config, Locale::Es, menu, "model");
                assert_eq!(
                    spanish,
                    "Modelo de IA\n\nQué modelo escribe mis respuestas, los resúmenes y las tareas programadas.\n\n• Normal: DeepSeek vía OpenRouter (~0.04–0.15 créditos por mensaje típico; cobra el uso real).\n• Sin censura: DeepSeek sin filtros vía Venice (~0.07–0.35 créditos por mensaje típico; suele costar un poco más por menor caché). Puede decir o dibujar cosas ofensivas o para adultos."
                );
                let options = &page.inline_keyboard[0];
                assert_eq!(
                    options
                        .iter()
                        .map(|b| b.callback_data.as_deref())
                        .collect::<Vec<_>>(),
                    [Some("cfg:model:standard"), Some("cfg:model:uncensored")]
                );
                assert!(options[selected].text.starts_with('✓'));
                assert!(!options[1 - selected].text.starts_with('✓'));
                for (locale, label) in [(Locale::Es, es), (Locale::En, en)] {
                    let (_, home) = render_config(&config, locale, menu);
                    assert_eq!(home.inline_keyboard[5][0].text, label);
                }
            }
        }
    }

    #[test]
    fn without_the_uncensored_model_there_is_no_model_page() {
        let config = ChatConfig {
            ai_model: ChatModel::Uncensored,
            ..ChatConfig::default()
        };
        for menu in [PRIVATE, GROUP] {
            let (text, home) = render_config(&config, Locale::En, menu);
            assert_eq!(
                render_config_page(&config, Locale::En, menu, "model"),
                (text, home.clone())
            );
            assert!(
                home.inline_keyboard
                    .iter()
                    .flatten()
                    .all(|button| button.callback_data.as_deref() != Some("cfg:page:model"))
            );
        }
    }

    #[test]
    fn image_page_shows_models_for_the_active_mode() {
        let standard_config = ChatConfig {
            image_model: StandardImageModel::Flux,
            uncensored_image_model: UncensoredImageModel::Lustify,
            ..ChatConfig::default()
        };
        for (locale, title, heading, cost_hint) in [
            (
                Locale::En,
                "Image model: FLUX 3.1",
                "Image model\n\nWhich model creates and edits pictures in standard mode (OpenRouter, filtered; billed at actual cost and unused hold is refunded).",
                "80 credit hold",
            ),
            (
                Locale::Es,
                "Modelo de imagen: FLUX 3.1",
                "Modelo de imagen\n\nQué modelo genera y edita imágenes en modo normal (OpenRouter, con filtro; cobra el costo real y devuelve lo que sobra de la reserva).",
                "reserva 80 créditos",
            ),
        ] {
            let (text, page) = render_config_page(&standard_config, locale, PRIVATE, "image");
            assert!(text.starts_with(heading), "{text}");
            assert!(text.contains(cost_hint), "{text}");
            let buttons = page.inline_keyboard[..4]
                .iter()
                .map(|row| (row[0].text.as_str(), row[0].callback_data.as_deref()))
                .collect::<Vec<_>>();
            assert_eq!(
                buttons,
                [
                    ("Seedream 5.5", Some("cfg:image:standard:seedream")),
                    ("✓ FLUX 3.1", Some("cfg:image:standard:flux")),
                    ("Nano Banana 3", Some("cfg:image:standard:nano_banana")),
                    ("GPT Image 2.6", Some("cfg:image:standard:gpt_image")),
                ]
            );
            let (_, home) = render_config(&standard_config, locale, PRIVATE);
            assert_eq!(home.inline_keyboard[5][0].text, title);
        }

        let default_uncensored = ChatConfig {
            ai_model: ChatModel::Uncensored,
            ..ChatConfig::default()
        };
        // Without Venice available, Auto falls back cleanly to Standard Seedream 5.5.
        let (_, default_fallback_home) = render_config(&default_uncensored, Locale::En, PRIVATE);
        assert_eq!(
            default_fallback_home.inline_keyboard[5][0].text,
            "Image model: Seedream 5.5"
        );
        for (locale, title, auto_hint, no_pricier_hint) in [
            (
                Locale::En,
                "Image model: Auto",
                "• Auto: the chat picks per request among the low-cost models",
                "Never auto-picks the pricier models (FLUX, Nano Banana, GPT Image).",
            ),
            (
                Locale::Es,
                "Modelo de imagen: Auto",
                "• Auto: el chat elige en cada pedido entre los modelos económicos",
                "Nunca elige automáticamente los más caros (FLUX, Nano Banana, GPT Image).",
            ),
        ] {
            let (text, page) =
                render_config_page(&default_uncensored, locale, with_models(PRIVATE), "image");
            assert!(text.contains(auto_hint), "{text}");
            assert!(text.contains(no_pricier_hint), "{text}");
            assert_eq!(
                (
                    page.inline_keyboard[0][0].text.as_str(),
                    page.inline_keyboard[0][0].callback_data.as_deref()
                ),
                ("✓ Auto", Some("cfg:image:uncensored:auto"))
            );
            let (_, home) = render_config(&default_uncensored, locale, with_models(PRIVATE));
            assert_eq!(home.inline_keyboard[6][0].text, title);
        }

        let uncensored_config = ChatConfig {
            ai_model: ChatModel::Uncensored,
            ..standard_config
        };
        // Without Venice available, even a chat with ai_model=Uncensored sees
        // the standard image models.
        let (_, fallback_home) = render_config(&uncensored_config, Locale::En, PRIVATE);
        assert_eq!(
            fallback_home.inline_keyboard[5][0].text,
            "Image model: FLUX 3.1"
        );

        for (locale, title, heading, filtered_hint, uncensored_hint) in [
            (
                Locale::En,
                "Image model: Lustify v8",
                "Image model\n\nWhich model creates and edits pictures in uncensored mode.",
                "Filtered (OpenRouter",
                "Uncensored (Venice private servers",
            ),
            (
                Locale::Es,
                "Modelo de imagen: Lustify v8",
                "Modelo de imagen\n\nQué modelo genera y edita imágenes en modo sin censura.",
                "Con filtro (OpenRouter",
                "Sin censura (servidores privados de Venice",
            ),
        ] {
            let (text, page) =
                render_config_page(&uncensored_config, locale, with_models(PRIVATE), "image");
            assert!(text.starts_with(heading), "{text}");
            assert!(text.contains(filtered_hint), "{text}");
            assert!(text.contains(uncensored_hint), "{text}");
            let buttons = page.inline_keyboard[..8]
                .iter()
                .map(|row| (row[0].text.as_str(), row[0].callback_data.as_deref()))
                .collect::<Vec<_>>();
            assert_eq!(
                buttons,
                [
                    ("Auto", Some("cfg:image:uncensored:auto")),
                    ("Seedream 5.5", Some("cfg:image:uncensored:seedream")),
                    ("FLUX 3.1", Some("cfg:image:uncensored:flux")),
                    ("Nano Banana 3", Some("cfg:image:uncensored:nano_banana")),
                    ("GPT Image 2.6", Some("cfg:image:uncensored:gpt_image")),
                    ("Chroma", Some("cfg:image:uncensored:chroma")),
                    ("✓ Lustify v8", Some("cfg:image:uncensored:lustify")),
                    ("Anime (WAI)", Some("cfg:image:uncensored:anime")),
                ]
            );
            let (_, home) = render_config(&uncensored_config, locale, with_models(PRIVATE));
            assert_eq!(home.inline_keyboard[6][0].text, title);
        }
    }

    #[test]
    fn unavailable_group_pages_return_home() {
        let config = ChatConfig::default();
        for page in [
            "random",
            "payer",
            "creditless",
            "grouptasks",
            "answermedia",
            "unknown",
        ] {
            assert_eq!(
                render_config_page(&config, Locale::En, PRIVATE, page),
                render_config(&config, Locale::En, PRIVATE)
            );
        }
    }

    #[test]
    fn command_aliases_reply_to_original_message() {
        for command in ["/config", "/configs", "/settings@mybot"] {
            let plan = plan_config_command(
                ChatId(1),
                MessageId(2),
                command,
                "@mybot",
                Locale::Es,
                &ChatConfig::default(),
                GROUP,
            );
            assert!(
                matches!(
                    &plan,
                    Some(TelegramAction::SendMessage(message))
                        if message.reply_to_message_id == Some(MessageId(2))
                            && message.reply_markup.is_some()
                ),
                "{plan:?}"
            );
        }
        assert!(
            plan_config_command(
                ChatId(1),
                MessageId(2),
                "/other",
                "@mybot",
                Locale::Es,
                &ChatConfig::default(),
                GROUP
            )
            .is_none()
        );
    }

    #[test]
    fn help_page_explains_saving_and_links_back_home() {
        let config = ChatConfig::default();
        for (locale, heading, cost_hint, back_label) in [
            (
                Locale::Es,
                "Cómo funciona\n\nCada cambio se guarda al instante.",
                "~0.04–0.15 créditos",
                "‹ Volver",
            ),
            (
                Locale::En,
                "How it works\n\nEvery change is saved right away.",
                "~0.04–0.15 credits",
                "‹ Back",
            ),
        ] {
            let (text, keyboard) = render_config_page(&config, locale, GROUP, "help");
            assert!(text.starts_with(heading), "{text}");
            assert!(text.contains(cost_hint), "{text}");
            let buttons = keyboard
                .inline_keyboard
                .concat()
                .into_iter()
                .map(|button| (button.text, button.callback_data))
                .collect::<Vec<_>>();
            assert_eq!(buttons.len(), 2);
            assert_eq!(
                buttons[0],
                (back_label.to_owned(), Some("cfg:page:home".to_owned()))
            );
            assert_eq!(buttons[1].1.as_deref(), Some("cfg:page:close"));
        }
    }
}
