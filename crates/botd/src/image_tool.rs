//! The `generate_image` tool: makes a picture, or edits the photo in the
//! message, with the chat's chosen image model and sends it to the chat.
//!
//! The picture is paid like the rest of the reply. The tool holds the
//! model's highest price from the payer's balance before the call, and the
//! reply's settlement charges what OpenRouter reports, or Venice's published
//! price, and gives back the rest.

use bot_adapters::openrouter_chat::{OpenRouterChatError, ReqwestOpenRouterTransport};
use bot_adapters::openrouter_image::{
    GeneratedImage, ImageRequest, SourceImage, generate_image_with,
};
use bot_adapters::venice_image::generate_venice_image_with;
use bot_core::ai_reserve::credit_units_from_usd_micros;
use bot_core::image_model::{AutoImageModel, ResolvedImageModel};
use bot_core::locale::Locale;
use bot_core::media_reply::classify_media;
use bot_core::provider_pricing::{
    ImageModel, OPENROUTER_PROVIDER, SEEDREAM_IMAGE_MODEL, VENICE_PROVIDER,
};
use serde_json::{Map, Value, json};

use crate::chat_tool_loop::ToolExecutionResult;
use crate::conversation::CreditHold;
use crate::media::MediaFileSource;
use crate::media_tools::{
    Delivery, MediaBudget, MediaSender, MediaToolContext, budget_spent_message, deliver,
    rejection_message,
};
use crate::tool_output;
use crate::tool_requests::{ExternalToolExecutor, ExternalToolRequest};
use crate::venice::VeniceOptions;

const TOOL: &str = "generate_image";
/// The reservation kind and the billing segment kind of a picture.
const USAGE_KIND: &str = "image_generation";
/// The formats the image models take as a starting picture.
const EDITABLE_TYPES: &[&str] = &["image/jpeg", "image/png", "image/webp"];

pub trait ImageGenerator {
    fn generate(&self, request: &ImageRequest<'_>) -> Result<GeneratedImage, OpenRouterChatError>;
}

/// Sends each request to the provider that runs its model.
pub struct ProviderImageGenerator<Transport = ReqwestOpenRouterTransport> {
    transport: Transport,
    api_key: String,
    base_url: String,
    venice: Option<VeniceOptions>,
}

impl<Transport> ProviderImageGenerator<Transport> {
    /// `api_key` and `base_url` are OpenRouter's.
    #[must_use]
    pub fn new(
        transport: Transport,
        api_key: &str,
        base_url: &str,
        venice: Option<&VeniceOptions>,
    ) -> Self {
        Self {
            transport,
            api_key: api_key.to_owned(),
            base_url: base_url.to_owned(),
            venice: venice.cloned(),
        }
    }
}

impl<Transport: bot_adapters::openrouter_chat::OpenRouterTransport> ImageGenerator
    for ProviderImageGenerator<Transport>
{
    fn generate(&self, request: &ImageRequest<'_>) -> Result<GeneratedImage, OpenRouterChatError> {
        if request.model.provider == VENICE_PROVIDER {
            let venice = self
                .venice
                .as_ref()
                .ok_or(OpenRouterChatError::MissingApiKey)?;
            return generate_venice_image_with(
                &self.transport,
                &venice.api_key,
                &venice.base_url,
                request,
            );
        }
        generate_image_with(&self.transport, &self.api_key, &self.base_url, request)
    }
}

/// Shared by the argument check before a task records an action and by
/// the executor before it downloads a photo or holds credits.
pub(crate) fn checked_image_model(
    selection: ResolvedImageModel,
    choice: Option<AutoImageModel>,
    edit_photo: bool,
    prompt: &str,
    locale: Locale,
) -> Result<ImageModel, String> {
    let (generate_model, edit_model) = selection.models_for(choice);
    let model = if edit_photo {
        edit_model
    } else {
        generate_model
    };
    if prompt.chars().count() > model.max_prompt_chars {
        return Err(match locale {
            Locale::Es => format!(
                "la descripción para {} puede tener hasta {} caracteres",
                model.id, model.max_prompt_chars
            ),
            Locale::En => format!(
                "the prompt for {} can have at most {} characters",
                model.id, model.max_prompt_chars
            ),
        });
    }
    Ok(model)
}

/// What one `generate_image` call asks for.
struct ImageAsk<'a> {
    prompt: &'a str,
    aspect_ratio: Option<&'a str>,
    edit_photo: bool,
    caption: &'a str,
    model: Option<AutoImageModel>,
    tool_call_id: &'a str,
}

pub struct ImageTool<Generator, Photos, Credits, Sender> {
    generator: Generator,
    photos: Photos,
    /// The photo, sticker or GIF in the message or the message it replies to.
    photo_file_id: Option<String>,
    credits: Credits,
    sender: Sender,
    context: MediaToolContext,
    budget: MediaBudget,
    selection: ResolvedImageModel,
}

impl<Generator, Photos, Credits, Sender> ImageTool<Generator, Photos, Credits, Sender> {
    /// `photo` is where to download the picture to edit, and its file id.
    #[must_use]
    pub fn new(
        generator: Generator,
        photo: (Photos, Option<String>),
        credits: Credits,
        sender: Sender,
        context: MediaToolContext,
        budget: MediaBudget,
    ) -> Self {
        let (photos, photo_file_id) = photo;
        Self {
            generator,
            photos,
            photo_file_id,
            credits,
            sender,
            context,
            budget,
            selection: ResolvedImageModel::Fixed(SEEDREAM_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL),
        }
    }

    /// Sets the image model selection (fixed pair or Auto) for this chat's
    /// image calls.
    #[must_use]
    pub const fn with_selection(mut self, selection: ResolvedImageModel) -> Self {
        self.selection = selection;
        self
    }
}

impl<Generator, Photos, Credits, Sender> ImageTool<Generator, Photos, Credits, Sender>
where
    Generator: ImageGenerator,
    Photos: MediaFileSource,
    Credits: CreditHold,
    Sender: MediaSender,
{
    fn generate(&mut self, ask: &ImageAsk<'_>) -> ToolExecutionResult {
        let locale = self.context.locale;
        // A picture that cannot be sent would still be paid for.
        if self.budget.spent() {
            return ToolExecutionResult::output(budget_spent_message(locale));
        }
        let model = match checked_image_model(
            self.selection,
            ask.model,
            ask.edit_photo,
            ask.prompt,
            locale,
        ) {
            Ok(model) => model,
            Err(error) => return ToolExecutionResult::output(error),
        };
        let source = if ask.edit_photo {
            match self.source_photo() {
                Ok(source) => Some(source),
                Err(result) => return result,
            }
        } else {
            None
        };
        if let Some(refusal) = self.hold_credits(model) {
            return refusal;
        }
        let generated = match self.generator.generate(&ImageRequest {
            model,
            prompt: ask.prompt,
            aspect_ratio: ask.aspect_ratio,
            source: source.as_ref().map(|(content_type, bytes)| SourceImage {
                content_type,
                bytes,
            }),
        }) {
            Ok(generated) => generated,
            Err(error) => {
                return ToolExecutionResult::with_diagnostics(
                    match (locale, &error) {
                        (Locale::Es, OpenRouterChatError::Http { message, .. }) => {
                            format!("el modelo de imágenes no hizo la imagen: {message}")
                        }
                        (Locale::En, OpenRouterChatError::Http { message, .. }) => {
                            format!("the image model did not make the picture: {message}")
                        }
                        (Locale::Es, _) => "no pude hacer la imagen".to_owned(),
                        (Locale::En, _) => "could not make the picture".to_owned(),
                    },
                    vec![format!("{TOOL} with {} failed: {error:?}", model.id)],
                );
            }
        };
        let segment = billing_segment(model, &generated, ask.tool_call_id);
        let mut result = match generated.picture {
            None if generated.content_violation => ToolExecutionResult::output(match locale {
                Locale::Es => {
                    "Venice bloqueó la imagen por su política de contenido (no se cobró)".to_owned()
                }
                Locale::En => {
                    "Venice blocked the image under its content policy (not charged)".to_owned()
                }
            }),
            None => ToolExecutionResult::output(match (locale, generated.text.as_str()) {
                (Locale::Es, "") => "el modelo no devolvió ninguna imagen".to_owned(),
                (Locale::En, "") => "the model returned no picture".to_owned(),
                (Locale::Es, text) => format!("el modelo no hizo la imagen y dijo: {text}"),
                (Locale::En, text) => format!("the model made no picture and said: {text}"),
            }),
            Some(picture) => {
                match classify_media(&picture.content_type, &picture.bytes, "/image") {
                    Ok(media) => deliver(
                        &mut self.sender,
                        self.context,
                        &self.budget,
                        Delivery {
                            tool: TOOL,
                            file: picture.bytes.into(),
                            media,
                            caption: ask.caption,
                        },
                    ),
                    Err(rejection) => {
                        ToolExecutionResult::output(rejection_message(locale, rejection))
                    }
                }
            }
        };
        result.billing_segment = Some(segment);
        result
    }

    /// The picture to edit, with its content type, or the reply that says
    /// why there is none.
    fn source_photo(&mut self) -> Result<(String, Vec<u8>), ToolExecutionResult> {
        let locale = self.context.locale;
        let Some(file_id) = self.photo_file_id.as_deref() else {
            return Err(ToolExecutionResult::output(match locale {
                Locale::Es => {
                    "no hay foto para editar: tiene que venir en el mensaje o en el mensaje al que responde"
                }
                Locale::En => {
                    "there is no photo to edit: it must be in the message or in the message it replies to"
                }
            }));
        };
        let unreadable = match locale {
            Locale::Es => "no pude bajar la foto para editarla",
            Locale::En => "could not download the photo to edit",
        };
        let bytes = match self.photos.download(file_id) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Err(ToolExecutionResult::output(unreadable)),
            Err(error) => {
                return Err(ToolExecutionResult::with_diagnostics(
                    unreadable,
                    vec![format!("{TOOL} photo download failed: {error}")],
                ));
            }
        };
        match classify_media("", &bytes, "") {
            Ok(media) if EDITABLE_TYPES.contains(&media.content_type.as_str()) => {
                Ok((media.content_type, bytes))
            }
            _ => Err(ToolExecutionResult::output(match locale {
                Locale::Es => {
                    "solo puedo editar fotos JPEG, PNG o WebP, no GIFs ni stickers animados"
                }
                Locale::En => {
                    "I can only edit JPEG, PNG or WebP photos, not GIFs or animated stickers"
                }
            })),
        }
    }

    /// Holds the model's highest price, or returns the reply that says why
    /// the picture cannot be paid for.
    fn hold_credits(&mut self, model: ImageModel) -> Option<ToolExecutionResult> {
        let locale = self.context.locale;
        // The prices are small constants. If one ever overflowed, holding
        // the most possible makes billing refuse it instead of holding less.
        let amount = credit_units_from_usd_micros(model.max_usd_micros).unwrap_or(i64::MAX);
        let held = self.credits.hold(USAGE_KIND, amount);
        match held {
            Ok(decision) if decision.authorized => None,
            Ok(_) => Some(ToolExecutionResult::output(match locale {
                Locale::Es => "no alcanzan los créditos para hacer la imagen; cargá con /topup",
                Locale::En => {
                    "there are not enough credits to make the picture; top up with /topup"
                }
            })),
            Err(error) => Some(ToolExecutionResult::with_diagnostics(
                tool_output::failed(locale, TOOL),
                vec![format!("{TOOL} credit hold failed: {error}")],
            )),
        }
    }
}

/// The picture's cost for the reply's settlement, in the shape of a chat
/// round. Without a reported cost, the reconciler reads it later from
/// OpenRouter's generation id. Venice has no such lookup.
fn billing_segment(model: ImageModel, generated: &GeneratedImage, tool_call_id: &str) -> Value {
    let mut metadata = Map::from_iter([("provider".to_owned(), json!(model.provider))]);
    if !tool_call_id.is_empty() {
        metadata.insert("tool_call_id".to_owned(), json!(tool_call_id));
    }
    if generated.model != model.id {
        metadata.insert("requested_model".to_owned(), json!(model.id));
    }
    if let Some(id) = &generated.generation_id {
        metadata.insert("provider_generation_id".to_owned(), json!(id));
    }
    if let Some(provider) = &generated.upstream_provider {
        metadata.insert("upstream_provider".to_owned(), json!(provider));
    }
    if generated.usage.is_empty() && model.provider == OPENROUTER_PROVIDER {
        metadata.insert("provider_usage_pending".to_owned(), json!(true));
    }
    json!({
        "kind": USAGE_KIND,
        "model": generated.model,
        "usage": generated.usage,
        "source": model.provider,
        "metadata": metadata,
    })
}

impl<Generator, Photos, Credits, Sender> ExternalToolExecutor
    for ImageTool<Generator, Photos, Credits, Sender>
where
    Generator: ImageGenerator,
    Photos: MediaFileSource,
    Credits: CreditHold,
    Sender: MediaSender,
{
    fn execute(&mut self, request: ExternalToolRequest, tool_call_id: &str) -> ToolExecutionResult {
        match request {
            ExternalToolRequest::GenerateImage {
                prompt,
                aspect_ratio,
                edit_photo,
                caption,
                model,
            } => self.generate(&ImageAsk {
                prompt: &prompt,
                aspect_ratio: aspect_ratio.as_deref(),
                edit_photo,
                caption: &caption,
                model,
                tool_call_id,
            }),
            _ => ToolExecutionResult::output(tool_output::incompatible(self.context.locale, TOOL)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};

    use bot_adapters::openrouter_chat::{
        BinaryHttpResponse, HttpRequest, HttpResponse, OpenRouterTransport,
    };
    use bot_adapters::openrouter_image::Picture;
    use bot_adapters::telegram_actions::{ActionError, ActionOutcome};
    use bot_core::ai_usage::stable_provider_segment_id;
    use bot_core::media_reply::MediaKind;
    use bot_core::telegram_actions::TelegramAction;
    use bot_core::telegram_input::{ChatId, MessageId};

    use bot_core::provider_pricing::{
        FLUX_IMAGE_MODEL, GPT_IMAGE_MODEL, VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL,
        VENICE_LUSTIFY_IMAGE_MODEL, VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
    };

    use super::*;
    use crate::conversation::ReserveDecision;

    type TestResult = Result<(), Box<dyn std::error::Error>>;
    type Asked = (String, String, Option<String>, Option<(String, Vec<u8>)>);
    /// The photo's file id, its download, the English and Spanish answers,
    /// and whether the failure is logged.
    type PhotoCase<'a> = (
        Option<&'a str>,
        Result<Option<Vec<u8>>, String>,
        &'a str,
        &'a str,
        bool,
    );

    const WEBP: &[u8] = b"RIFF\0\0\0\0WEBPVP8 ";
    const JPEG: &[u8] = b"\xFF\xD8\xFF\xE0photo";

    struct Generator {
        reply: Result<GeneratedImage, OpenRouterChatError>,
        asked: RefCell<Vec<Asked>>,
    }

    impl ImageGenerator for Generator {
        fn generate(
            &self,
            request: &ImageRequest<'_>,
        ) -> Result<GeneratedImage, OpenRouterChatError> {
            self.asked.borrow_mut().push((
                request.model.id.to_owned(),
                request.prompt.to_owned(),
                request.aspect_ratio.map(str::to_owned),
                request
                    .source
                    .map(|source| (source.content_type.to_owned(), source.bytes.to_vec())),
            ));
            self.reply.clone()
        }
    }

    struct Photos {
        reply: Result<Option<Vec<u8>>, String>,
        asked: Vec<String>,
    }

    impl MediaFileSource for Photos {
        fn download(&mut self, file_id: &str) -> Result<Option<Vec<u8>>, String> {
            self.asked.push(file_id.to_owned());
            self.reply.clone()
        }
    }

    struct Credits {
        reply: Result<bool, String>,
        held: Vec<(String, i64)>,
    }

    impl CreditHold for Credits {
        fn hold(&mut self, kind: &str, amount: i64) -> Result<ReserveDecision, String> {
            self.held.push((kind.to_owned(), amount));
            self.reply.clone().map(|authorized| ReserveDecision {
                authorized,
                user_balance: 0,
                chat_balance: 0,
                source: None,
                denial: None,
            })
        }
    }

    #[derive(Default)]
    struct Sender {
        replies: VecDeque<Result<ActionOutcome, ActionError>>,
        sent: Vec<TelegramAction>,
    }

    impl MediaSender for Sender {
        fn send(&mut self, action: TelegramAction) -> Result<ActionOutcome, ActionError> {
            self.sent.push(action);
            self.replies
                .pop_front()
                .unwrap_or(Ok(ActionOutcome::Completed {
                    message_id: Some(9),
                }))
        }
    }

    type Tool = ImageTool<Generator, Photos, Credits, Sender>;

    fn made(picture: Option<(&str, &[u8])>, text: &str) -> GeneratedImage {
        GeneratedImage {
            picture: picture.map(|(content_type, bytes)| Picture {
                content_type: content_type.to_owned(),
                bytes: bytes.to_vec(),
            }),
            text: text.to_owned(),
            content_violation: false,
            generation_id: Some("gen-1".to_owned()),
            model: SEEDREAM_IMAGE_MODEL.id.to_owned(),
            upstream_provider: Some("ByteDance".to_owned()),
            usage: Map::from_iter([("cost".to_owned(), json!(0.02))]),
        }
    }

    fn tool(
        reply: Result<GeneratedImage, OpenRouterChatError>,
        photo: (Option<&str>, Result<Option<Vec<u8>>, String>),
        credits: Result<bool, String>,
        locale: Locale,
    ) -> Tool {
        ImageTool::new(
            Generator {
                reply,
                asked: RefCell::new(Vec::new()),
            },
            (
                Photos {
                    reply: photo.1,
                    asked: Vec::new(),
                },
                photo.0.map(str::to_owned),
            ),
            Credits {
                reply: credits,
                held: Vec::new(),
            },
            Sender::default(),
            MediaToolContext {
                chat_id: -100,
                reply_to_message_id: Some(7),
                locale,
            },
            MediaBudget::default(),
        )
    }

    fn new_picture(reply: Result<GeneratedImage, OpenRouterChatError>, locale: Locale) -> Tool {
        tool(reply, (None, Ok(None)), Ok(true), locale)
    }

    fn ask(edit_photo: bool) -> ExternalToolRequest {
        ask_with_model(edit_photo, None)
    }

    fn ask_with_model(edit_photo: bool, model: Option<AutoImageModel>) -> ExternalToolRequest {
        ExternalToolRequest::GenerateImage {
            prompt: "a red cube".to_owned(),
            aspect_ratio: Some("16:9".to_owned()),
            edit_photo,
            caption: "Cube".to_owned(),
            model,
        }
    }

    #[test]
    fn a_new_picture_is_paid_for_made_and_sent_with_its_cost() {
        let mut tool = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), Locale::En);
        let result = tool.execute(ask(false), "call");
        assert_eq!(
            result.output,
            "Sent the image to the chat. People can see it: do not paste the link or describe it again unless asked"
        );
        assert_eq!(
            result.failure_fallback.as_deref(),
            Some("Here is the image.")
        );
        assert_eq!(
            result.billing_segment,
            Some(json!({
                "kind": "image_generation",
                "model": "bytedance-seed/seedream-5-5",
                "usage": {"cost": 0.02},
                "source": "openrouter",
                "metadata": {
                    "provider": "openrouter",
                    "tool_call_id": "call",
                    "provider_generation_id": "gen-1",
                    "upstream_provider": "ByteDance",
                },
            }))
        );
        assert_eq!(tool.credits.held, [("image_generation".to_owned(), 1_000)]);
        assert_eq!(
            *tool.generator.asked.borrow(),
            [(
                "bytedance-seed/seedream-5-5".to_owned(),
                "a red cube".to_owned(),
                Some("16:9".to_owned()),
                None
            )]
        );
        assert!(tool.photos.asked.is_empty());
        assert!(matches!(
            &tool.sender.sent[..],
            [TelegramAction::SendMedia {
                chat_id: ChatId(-100),
                kind: MediaKind::Photo,
                file,
                file_name,
                content_type,
                reply_to_message_id: Some(MessageId(7)),
                caption,
            }] if **file == *WEBP
                && file_name == "image.webp"
                && content_type == "image/webp"
                && caption == "Cube"
        ));
    }

    #[test]
    fn an_edit_sends_the_photo_from_the_message_to_the_best_model() {
        // Seedream labels its PNG pictures image/jpeg, so the bytes decide.
        let mut generated = made(Some(("image/jpeg", b"\x89PNG\r\n\x1A\nimage")), "");
        generated.model = "openai/gpt-image-2.6-sunburst-20261101".to_owned();
        generated.generation_id = None;
        generated.upstream_provider = None;
        generated.usage = Map::new();
        let mut tool = tool(
            Ok(generated),
            (Some("photo-1"), Ok(Some(JPEG.to_vec()))),
            Ok(true),
            Locale::Es,
        )
        .with_selection(ResolvedImageModel::Fixed(GPT_IMAGE_MODEL, GPT_IMAGE_MODEL));
        let result = tool.execute(ask(true), "call");
        assert!(result.output.starts_with("Mandé la imagen al chat"));
        assert_eq!(
            result.billing_segment,
            Some(json!({
                "kind": "image_generation",
                "model": "openai/gpt-image-2.6-sunburst-20261101",
                "usage": {},
                "source": "openrouter",
                "metadata": {
                    "provider": "openrouter",
                    "tool_call_id": "call",
                    "requested_model": "openai/gpt-image-2.6-sunburst",
                    "provider_usage_pending": true,
                },
            }))
        );
        assert_eq!(tool.photos.asked, ["photo-1"]);
        assert_eq!(tool.credits.held, [("image_generation".to_owned(), 8_000)]);
        assert_eq!(
            tool.generator.asked.borrow()[0].3,
            Some(("image/jpeg".to_owned(), JPEG.to_vec()))
        );
        assert_eq!(tool.generator.asked.borrow()[0].0, GPT_IMAGE_MODEL.id);
        assert!(matches!(
            &tool.sender.sent[..],
            [TelegramAction::SendMedia { content_type, file_name, .. }]
                if content_type == "image/png" && file_name == "image.png"
        ));
    }

    #[test]
    fn each_chat_uses_its_configured_generate_and_edit_models() {
        for (selection, model_arg, edit_photo, expected_model, held) in [
            (
                ResolvedImageModel::Fixed(
                    VENICE_CHROMA_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ),
                None,
                false,
                VENICE_CHROMA_IMAGE_MODEL,
                200,
            ),
            (
                ResolvedImageModel::Fixed(
                    VENICE_LUSTIFY_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ),
                Some(AutoImageModel::Seedream),
                false,
                VENICE_LUSTIFY_IMAGE_MODEL,
                200,
            ),
            (
                ResolvedImageModel::Fixed(
                    VENICE_CHROMA_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ),
                Some(AutoImageModel::Seedream),
                true,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                800,
            ),
            (
                ResolvedImageModel::Fixed(FLUX_IMAGE_MODEL, FLUX_IMAGE_MODEL),
                Some(AutoImageModel::Chroma),
                false,
                FLUX_IMAGE_MODEL,
                2_000,
            ),
            (
                ResolvedImageModel::Fixed(FLUX_IMAGE_MODEL, FLUX_IMAGE_MODEL),
                None,
                true,
                FLUX_IMAGE_MODEL,
                2_000,
            ),
            (
                ResolvedImageModel::Auto,
                None,
                false,
                SEEDREAM_IMAGE_MODEL,
                1_000,
            ),
            (
                ResolvedImageModel::Auto,
                None,
                true,
                SEEDREAM_IMAGE_MODEL,
                1_000,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Seedream),
                false,
                SEEDREAM_IMAGE_MODEL,
                1_000,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Seedream),
                true,
                SEEDREAM_IMAGE_MODEL,
                1_000,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Chroma),
                false,
                VENICE_CHROMA_IMAGE_MODEL,
                200,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Chroma),
                true,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                800,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Lustify),
                false,
                VENICE_LUSTIFY_IMAGE_MODEL,
                200,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Lustify),
                true,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                800,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Anime),
                false,
                VENICE_ANIME_IMAGE_MODEL,
                200,
            ),
            (
                ResolvedImageModel::Auto,
                Some(AutoImageModel::Anime),
                true,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                800,
            ),
        ] {
            let mut tool = tool(
                Ok(made(Some(("image/jpeg", JPEG)), "")),
                (Some("photo-1"), Ok(Some(JPEG.to_vec()))),
                Ok(true),
                Locale::En,
            )
            .with_selection(selection);
            let segment = tool
                .execute(ask_with_model(edit_photo, model_arg), "call")
                .billing_segment
                .unwrap_or_default();
            assert_eq!(tool.generator.asked.borrow()[0].0, expected_model.id);
            assert_eq!(tool.credits.held, [("image_generation".to_owned(), held)]);
            assert_eq!(segment["source"], expected_model.provider);
            assert_eq!(segment["metadata"]["provider"], expected_model.provider);
            assert_eq!(tool.sender.sent.len(), 1);
        }
    }

    #[test]
    fn a_venice_call_without_a_cost_waits_for_no_lookup_and_keeps_per_call_identity() {
        let mut generated = made(None, "");
        generated.model = VENICE_CHROMA_IMAGE_MODEL.id.to_owned();
        generated.upstream_provider = None;
        generated.usage = Map::new();
        let result = new_picture(Ok(generated), Locale::En)
            .with_selection(ResolvedImageModel::Fixed(
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ))
            .execute(ask(false), "");
        assert_eq!(
            result.billing_segment,
            Some(json!({
                "kind": "image_generation",
                "model": "chroma",
                "usage": {},
                "source": "venice",
                "metadata": {"provider": "venice", "provider_generation_id": "gen-1"},
            }))
        );

        let mut edit = made(Some(("image/jpeg", JPEG)), "");
        edit.model = VENICE_QWEN_UNRESTRICTED_EDIT_MODEL.id.to_owned();
        edit.generation_id = None;
        edit.upstream_provider = None;
        edit.usage = Map::from_iter([("cost".to_owned(), json!("0.040000"))]);
        let mut edit_tool = tool(
            Ok(edit),
            (Some("photo-1"), Ok(Some(JPEG.to_vec()))),
            Ok(true),
            Locale::En,
        )
        .with_selection(ResolvedImageModel::Fixed(
            VENICE_CHROMA_IMAGE_MODEL,
            VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
        ));
        let omit_ratio = ExternalToolRequest::GenerateImage {
            prompt: "make it blue".to_owned(),
            aspect_ratio: None,
            edit_photo: true,
            caption: String::new(),
            model: None,
        };
        let first = edit_tool
            .execute(omit_ratio.clone(), "edit-1")
            .billing_segment
            .unwrap_or_default();
        let second = edit_tool
            .execute(omit_ratio.clone(), "edit-2")
            .billing_segment
            .unwrap_or_default();
        let replay = edit_tool
            .execute(omit_ratio, "edit-1")
            .billing_segment
            .unwrap_or_default();
        assert_eq!(edit_tool.generator.asked.borrow()[0].2, None);
        assert_ne!(
            stable_provider_segment_id(&first),
            stable_provider_segment_id(&second)
        );
        assert_eq!(
            stable_provider_segment_id(&first),
            stable_provider_segment_id(&replay)
        );
    }

    #[test]
    fn an_edit_needs_a_photo_it_can_read() {
        let cases: [PhotoCase<'_>; 4] = [
            (
                None,
                Ok(None),
                "there is no photo to edit: it must be in the message or in the message it replies to",
                "no hay foto para editar: tiene que venir en el mensaje o en el mensaje al que responde",
                false,
            ),
            (
                Some("photo-1"),
                Ok(None),
                "could not download the photo to edit",
                "no pude bajar la foto para editarla",
                false,
            ),
            (
                Some("photo-1"),
                Err("getFile failed".to_owned()),
                "could not download the photo to edit",
                "no pude bajar la foto para editarla",
                true,
            ),
            (
                Some("sticker-1"),
                Ok(Some(b"GIF89a....".to_vec())),
                "I can only edit JPEG, PNG or WebP photos, not GIFs or animated stickers",
                "solo puedo editar fotos JPEG, PNG o WebP, no GIFs ni stickers animados",
                false,
            ),
        ];
        for (file_id, download, english, spanish, logged) in cases {
            for (locale, expected) in [(Locale::En, english), (Locale::Es, spanish)] {
                let mut tool = tool(
                    Ok(made(Some(("image/webp", WEBP)), "")),
                    (file_id, download.clone()),
                    Ok(true),
                    locale,
                );
                let result = tool.execute(ask(true), "call");
                assert_eq!(result.output, expected);
                assert_eq!(result.diagnostics.len(), usize::from(logged));
                assert!(tool.credits.held.is_empty());
                assert!(tool.generator.asked.borrow().is_empty());
                assert!(tool.sender.sent.is_empty());
            }
        }
    }

    #[test]
    fn nothing_is_made_without_credits_or_room_in_the_reply() {
        let cases = [
            (
                Locale::En,
                "there are not enough credits to make the picture; top up with /topup",
            ),
            (
                Locale::Es,
                "no alcanzan los créditos para hacer la imagen; cargá con /topup",
            ),
        ];
        for (locale, expected) in cases {
            let mut tool = tool(
                Ok(made(Some(("image/webp", WEBP)), "")),
                (None, Ok(None)),
                Ok(false),
                locale,
            );
            assert_eq!(tool.execute(ask(false), "call").output, expected);
            assert!(tool.generator.asked.borrow().is_empty());
        }

        let mut broken = tool(
            Ok(made(Some(("image/webp", WEBP)), "")),
            (None, Ok(None)),
            Err("database down".to_owned()),
            Locale::En,
        );
        let result = broken.execute(ask(false), "call");
        assert_eq!(result.output, "tool 'generate_image' failed");
        assert_eq!(
            result.diagnostics,
            ["generate_image credit hold failed: database down"]
        );
        assert!(broken.generator.asked.borrow().is_empty());

        let mut tool = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), Locale::En);
        for _ in 0..crate::media_tools::MAX_MEDIA_PER_REPLY {
            tool.execute(ask(false), "call");
        }
        let result = tool.execute(ask(false), "call");
        assert_eq!(
            result.output,
            "already sent 10 files in this reply; no more can be sent"
        );
        assert_eq!(result.billing_segment, None);
        assert_eq!(tool.credits.held.len(), 10);
        assert_eq!(tool.generator.asked.borrow().len(), 10);
    }

    #[test]
    fn failed_and_declined_pictures_say_what_happened() {
        let refused = OpenRouterChatError::Http {
            status_code: 400,
            message: "prompt flagged".to_owned(),
        };
        let reset = OpenRouterChatError::Transport("reset".to_owned());
        let failures = [
            (
                Locale::En,
                refused.clone(),
                "the image model did not make the picture: prompt flagged",
            ),
            (
                Locale::Es,
                refused,
                "el modelo de imágenes no hizo la imagen: prompt flagged",
            ),
            (Locale::En, reset.clone(), "could not make the picture"),
            (Locale::Es, reset, "no pude hacer la imagen"),
        ];
        for (locale, error, expected) in failures {
            let result = new_picture(Err(error), locale).execute(ask(false), "call");
            assert_eq!(result.output, expected);
            assert_eq!(result.billing_segment, None);
            assert!(
                result.diagnostics[0]
                    .starts_with("generate_image with bytedance-seed/seedream-5-5 failed")
            );
        }

        let declines = [
            (Locale::En, "", "the model returned no picture"),
            (Locale::Es, "", "el modelo no devolvió ninguna imagen"),
            (Locale::En, "No.", "the model made no picture and said: No."),
            (Locale::Es, "No.", "el modelo no hizo la imagen y dijo: No."),
        ];
        for (locale, text, expected) in declines {
            let mut tool = new_picture(Ok(made(None, text)), locale);
            let result = tool.execute(ask(false), "call");
            assert_eq!(result.output, expected);
            // The call can still cost money, so the reply pays for it.
            assert!(result.billing_segment.is_some());
            assert!(tool.sender.sent.is_empty());
        }

        let mut page = new_picture(Ok(made(Some(("text/html", b"<html>")), "")), Locale::En);
        let result = page.execute(ask(false), "call");
        assert!(result.output.starts_with("that link is a web page"));
        assert!(result.billing_segment.is_some());
        assert!(page.sender.sent.is_empty());

        let mut unsent = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), Locale::En);
        unsent.sender.replies.push_back(Ok(ActionOutcome::Failed {
            status_code: Some(403),
            description: "bot was blocked".to_owned(),
        }));
        let result = unsent.execute(ask(false), "call");
        assert_eq!(
            result.output,
            "Telegram did not accept the file: bot was blocked"
        );
        assert!(result.billing_segment.is_some());
    }

    #[test]
    fn other_requests_are_refused() {
        let result = new_picture(Ok(made(None, "")), Locale::En)
            .execute(ExternalToolRequest::BotCapabilities, "call");
        assert_eq!(
            result.output,
            "tool 'generate_image' received an incompatible request"
        );
    }

    /// Minimal valid 1x1 PNG bytes for decoded-image provider tests.
    const TINY_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2,
        0, 0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 0,
        3, 1, 1, 0, 201, 254, 146, 239, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    const TINY_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    struct Transport(RefCell<Vec<HttpRequest>>);

    impl OpenRouterTransport for Transport {
        fn post(&self, request: &HttpRequest) -> Result<HttpResponse, OpenRouterChatError> {
            self.0.borrow_mut().push(request.clone());
            Ok(HttpResponse {
                status_code: 200,
                body: json!({
                    "images": [TINY_PNG_BASE64],
                    "choices": [{
                        "message": {
                            "images": [{
                                "image_url": {"url": format!("data:image/png;base64,{TINY_PNG_BASE64}")}
                            }]
                        }
                    }]
                })
                .to_string(),
                headers: BTreeMap::new(),
            })
        }

        fn post_bytes(
            &self,
            request: &HttpRequest,
        ) -> Result<BinaryHttpResponse, OpenRouterChatError> {
            self.0.borrow_mut().push(request.clone());
            Ok(BinaryHttpResponse {
                status_code: 200,
                body: TINY_PNG.to_vec(),
                headers: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn each_provider_gets_its_own_models_and_key() -> TestResult {
        let venice = VeniceOptions {
            api_key: "venice-key".to_owned(),
            base_url: "https://venice.test/api/v1".to_owned(),
        };
        let generator = |venice| {
            ProviderImageGenerator::new(
                Transport(RefCell::new(Vec::new())),
                "key",
                "https://openrouter.test/api/v1",
                venice,
            )
        };
        let request = |model, source| ImageRequest {
            model,
            prompt: "a red cube",
            aspect_ratio: Some("1:1"),
            source,
        };
        let source = SourceImage {
            content_type: "image/jpeg",
            bytes: JPEG,
        };
        for (model, source, url, key) in [
            (
                SEEDREAM_IMAGE_MODEL,
                None,
                "https://openrouter.test/api/v1/chat/completions",
                "key",
            ),
            (
                VENICE_CHROMA_IMAGE_MODEL,
                None,
                "https://venice.test/api/v1/image/generate",
                "venice-key",
            ),
            (
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                Some(source),
                "https://venice.test/api/v1/image/edit",
                "venice-key",
            ),
        ] {
            let generator = generator(Some(&venice));
            let image = generator.generate(&request(model, source))?;
            assert!(image.picture.is_some());
            let sent = generator.transport.0.borrow();
            assert_eq!(sent.len(), 1);
            assert_eq!(sent[0].url, url);
            assert_eq!(sent[0].bearer_token, key);
        }

        let keyless = generator(None);
        assert_eq!(
            keyless.generate(&request(VENICE_CHROMA_IMAGE_MODEL, None)),
            Err(OpenRouterChatError::MissingApiKey)
        );
        assert_eq!(
            keyless.generate(&request(VENICE_QWEN_UNRESTRICTED_EDIT_MODEL, Some(source))),
            Err(OpenRouterChatError::MissingApiKey)
        );
        assert!(keyless.transport.0.borrow().is_empty());
        Ok(())
    }

    struct RawVeniceTransport {
        body: Vec<u8>,
        headers: BTreeMap<String, String>,
    }

    impl OpenRouterTransport for RawVeniceTransport {
        fn post(&self, _request: &HttpRequest) -> Result<HttpResponse, OpenRouterChatError> {
            Ok(HttpResponse {
                status_code: 200,
                body: String::from_utf8_lossy(&self.body).into_owned(),
                headers: self.headers.clone(),
            })
        }

        fn post_bytes(
            &self,
            _request: &HttpRequest,
        ) -> Result<BinaryHttpResponse, OpenRouterChatError> {
            Ok(BinaryHttpResponse {
                status_code: 200,
                body: self.body.clone(),
                headers: self.headers.clone(),
            })
        }
    }

    #[test]
    fn non_image_and_blocked_venice_replies_are_not_sent_or_charged() {
        let venice = VeniceOptions {
            api_key: "venice-key".to_owned(),
            base_url: "https://venice.test/api/v1".to_owned(),
        };
        let run = |body: &[u8], headers: &[(&str, &str)], edit_photo: bool, locale: Locale| {
            let transport = RawVeniceTransport {
                body: body.to_vec(),
                headers: headers
                    .iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                    .collect(),
            };
            let mut image_tool = ImageTool::new(
                ProviderImageGenerator::new(
                    transport,
                    "openrouter-key",
                    "https://openrouter.test/api/v1",
                    Some(&venice),
                ),
                (
                    Photos {
                        reply: Ok(Some(JPEG.to_vec())),
                        asked: Vec::new(),
                    },
                    Some("photo-1".to_owned()),
                ),
                Credits {
                    reply: Ok(true),
                    held: Vec::new(),
                },
                Sender::default(),
                MediaToolContext {
                    chat_id: -100,
                    reply_to_message_id: Some(7),
                    locale,
                },
                MediaBudget::default(),
            )
            .with_selection(ResolvedImageModel::Fixed(
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ));
            let result = image_tool.execute(ask(edit_photo), "call-1");
            (result, image_tool.sender.sent)
        };

        let (non_image, sent) = run(
            br#"{"error":"unavailable"}"#,
            &[("content-type", "application/json")],
            true,
            Locale::En,
        );
        assert!(sent.is_empty());
        assert_eq!(non_image.output, "the model returned no picture");
        assert_eq!(
            non_image
                .billing_segment
                .as_ref()
                .and_then(|s| s.get("usage")),
            Some(&json!({}))
        );

        let blocked_body = json!({"id": "gen-blk", "images": [TINY_PNG_BASE64]}).to_string();
        for (locale, expected) in [
            (
                Locale::En,
                "Venice blocked the image under its content policy (not charged)",
            ),
            (
                Locale::Es,
                "Venice bloqueó la imagen por su política de contenido (no se cobró)",
            ),
        ] {
            let (blocked, sent) = run(
                blocked_body.as_bytes(),
                &[("x-venice-is-content-violation", "true")],
                false,
                locale,
            );
            assert!(sent.is_empty());
            assert_eq!(blocked.output, expected);
            assert_eq!(
                blocked
                    .billing_segment
                    .as_ref()
                    .and_then(|s| s.get("usage")),
                Some(&json!({}))
            );
        }
    }

    #[test]
    fn chroma_prompts_allow_7500_characters_only_for_new_pictures() {
        for (selection, model) in [
            (
                ResolvedImageModel::Fixed(
                    VENICE_CHROMA_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ),
                None,
            ),
            (ResolvedImageModel::Auto, Some(AutoImageModel::Chroma)),
        ] {
            let mut image = tool(
                Ok(made(Some(("image/jpeg", JPEG)), "")),
                (Some("photo"), Ok(Some(JPEG.to_vec()))),
                Ok(true),
                Locale::En,
            )
            .with_selection(selection);
            let request = |length, edit_photo| ExternalToolRequest::GenerateImage {
                prompt: "á".repeat(length),
                aspect_ratio: None,
                edit_photo,
                caption: String::new(),
                model,
            };
            for (length, edit, expected) in [
                (
                    7_501,
                    false,
                    "the prompt for chroma can have at most 7500 characters",
                ),
                (
                    1_501,
                    true,
                    "the prompt for qwen-edit-uncensored can have at most 1500 characters",
                ),
            ] {
                let result = image.execute(request(length, edit), "over-limit");
                assert_eq!(result.output, expected);
                assert_eq!(result.billing_segment, None);
                assert!(image.credits.held.is_empty());
                assert!(image.photos.asked.is_empty());
                assert!(image.generator.asked.borrow().is_empty());
            }
            let result = image.execute(request(7_500, false), "at-limit");
            assert!(result.billing_segment.is_some());
            assert_eq!(image.credits.held, [("image_generation".to_owned(), 200)]);
            let calls = image.generator.asked.borrow();
            assert_eq!(calls[0].0, "chroma");
            assert_eq!(calls[0].1, "á".repeat(7_500));
        }
    }

    #[test]
    fn prompts_past_the_selected_models_limit_are_rejected_without_holding_credits() {
        for (locale, expected) in [
            (
                Locale::En,
                "the prompt for lustify-v8 can have at most 1500 characters",
            ),
            (
                Locale::Es,
                "la descripción para lustify-v8 puede tener hasta 1500 caracteres",
            ),
        ] {
            let mut image_tool = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), locale)
                .with_selection(ResolvedImageModel::Fixed(
                    VENICE_LUSTIFY_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ));
            let too_long = ExternalToolRequest::GenerateImage {
                prompt: "á".repeat(1_501),
                aspect_ratio: None,
                edit_photo: false,
                caption: String::new(),
                model: None,
            };
            let result = image_tool.execute(too_long, "call-long");
            assert_eq!(result.output, expected);
            assert_eq!(result.billing_segment, None);
            assert!(image_tool.credits.held.is_empty());
            assert!(image_tool.generator.asked.borrow().is_empty());

            // 1,500 multi-byte characters (3,000 UTF-8 bytes) stays within the limit.
            let at_limit = ExternalToolRequest::GenerateImage {
                prompt: "á".repeat(1_500),
                aspect_ratio: None,
                edit_photo: false,
                caption: String::new(),
                model: None,
            };
            let ok = image_tool.execute(at_limit, "call-exact");
            assert!(ok.billing_segment.is_some());
            assert_eq!(image_tool.credits.held.len(), 1);
            assert_eq!(image_tool.generator.asked.borrow().len(), 1);
        }

        // Photo edits enforce the edit model's limit (1,500 for Qwen Edit)
        // rather than the generate model's (7,500 for Chroma), without
        // downloading the photo or holding credits.
        let mut edit_tool = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), Locale::En)
            .with_selection(ResolvedImageModel::Fixed(
                VENICE_CHROMA_IMAGE_MODEL,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            ));
        let edit_too_long = ExternalToolRequest::GenerateImage {
            prompt: "b".repeat(1_501),
            aspect_ratio: None,
            edit_photo: true,
            caption: String::new(),
            model: None,
        };
        let rejected = edit_tool.execute(edit_too_long, "call-edit-long");
        assert_eq!(
            rejected.output,
            "the prompt for qwen-edit-uncensored can have at most 1500 characters"
        );
        assert_eq!(rejected.billing_segment, None);
        assert!(edit_tool.credits.held.is_empty());
        assert!(edit_tool.generator.asked.borrow().is_empty());

        // Through `ValidatedNativeToolPorts`, prompts over 4,000 chars still
        // reach `ImageTool` and report the selected model's actual limit
        // (including per-call Auto selections).
        for (selection, arguments, expected) in [
            (
                ResolvedImageModel::Fixed(
                    VENICE_LUSTIFY_IMAGE_MODEL,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                ),
                json!({"prompt": "a".repeat(4_001)}),
                "the prompt for lustify-v8 can have at most 1500 characters",
            ),
            (
                ResolvedImageModel::Fixed(SEEDREAM_IMAGE_MODEL, SEEDREAM_IMAGE_MODEL),
                json!({"prompt": "a".repeat(4_001)}),
                "the prompt for bytedance-seed/seedream-5-5 can have at most 4000 characters",
            ),
            (
                ResolvedImageModel::Auto,
                json!({"prompt": "a".repeat(1_501), "model": "anime"}),
                "the prompt for wai-Illustrious can have at most 1500 characters",
            ),
        ] {
            let tool = new_picture(Ok(made(Some(("image/webp", WEBP)), "")), Locale::En)
                .with_selection(selection);
            let toolbox = crate::tool_requests::ExternalToolbox::new(Locale::En).with_executor(
                crate::native_tools::NativeTool::GenerateImage,
                Box::new(tool),
            );
            let mut ports =
                crate::tool_requests::ValidatedNativeToolPorts::new(toolbox, Locale::En);
            let result = crate::native_tools::NativeToolPorts::execute_external(
                &mut ports,
                crate::native_tools::NativeTool::GenerateImage,
                &arguments,
                "call-dispatched-long",
            );
            assert_eq!(result.output, expected);
            assert_eq!(result.billing_segment, None);
        }
    }
}
