//! Picture generation and photo editing through Venice's image API.
//! `/image/generate` returns base64 in `images`; `/image/edit` returns the
//! edited image bytes directly. Neither reply says what it cost, so a picture
//! costs the model's published price.

use std::collections::BTreeMap;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bot_core::provider_pricing::ImageModel;
use serde_json::{Map, Value, json};

use crate::openrouter_chat::{
    HttpRequest, OpenRouterChatError, OpenRouterTransport, endpoint_url, http_error, invalid_json,
    request_json_error,
};
use crate::openrouter_image::{GeneratedImage, ImageRequest, Picture, SourceImage};

/// Makes a new picture from text (`/image/generate`) or edits a source photo
/// (`/image/edit`), without Venice's blur for adult content.
pub fn generate_venice_image_with<T: OpenRouterTransport>(
    transport: &T,
    api_key: &str,
    base_url: &str,
    request: &ImageRequest<'_>,
) -> Result<GeneratedImage, OpenRouterChatError> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return Err(OpenRouterChatError::MissingApiKey);
    }
    if let Some(source) = request.source {
        return edit_venice_image_with(transport, api_key, base_url, request, source);
    }
    let mut payload = Map::from_iter([
        ("model".to_owned(), json!(request.model.id)),
        ("prompt".to_owned(), json!(request.prompt)),
        ("format".to_owned(), json!("jpeg")),
        ("safe_mode".to_owned(), json!(false)),
        ("hide_watermark".to_owned(), json!(true)),
    ]);
    if let Some(resolution) = request.model.resolution {
        payload.insert(
            "aspect_ratio".to_owned(),
            json!(venice_aspect_ratio(request.model, request.aspect_ratio)),
        );
        payload.insert("resolution".to_owned(), json!(resolution));
    } else {
        let (width, height) = canvas_dimensions(request.aspect_ratio);
        payload.insert("width".to_owned(), json!(width));
        payload.insert("height".to_owned(), json!(height));
    }
    let body = serde_json::to_string(&payload).map_err(request_json_error)?;
    let response = transport.post(&HttpRequest {
        url: endpoint_url(base_url, "image/generate")?,
        bearer_token: api_key.to_owned(),
        body,
    })?;
    if response.status_code >= 400 {
        return Err(http_error(
            response.status_code,
            &response.body,
            &response.headers,
        ));
    }
    let envelope = serde_json::from_str::<Value>(&response.body).map_err(invalid_json)?;
    let picture = envelope
        .get("images")
        .and_then(Value::as_array)
        .ok_or(OpenRouterChatError::MalformedResponse)?
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|data| BASE64_STANDARD.decode(data.trim()).ok())
        .find(|bytes| !bytes.is_empty());
    let usage = published_usage(picture.is_some(), request.model.max_usd_micros);
    Ok(GeneratedImage {
        picture: picture.map(|bytes| Picture {
            content_type: "image/jpeg".to_owned(),
            bytes,
        }),
        text: String::new(),
        generation_id: envelope
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        model: request.model.id.to_owned(),
        upstream_provider: None,
        usage,
    })
}

fn edit_venice_image_with<T: OpenRouterTransport>(
    transport: &T,
    api_key: &str,
    base_url: &str,
    request: &ImageRequest<'_>,
    source: SourceImage<'_>,
) -> Result<GeneratedImage, OpenRouterChatError> {
    let mut payload = Map::from_iter([
        ("model".to_owned(), json!(request.model.id)),
        ("prompt".to_owned(), json!(request.prompt)),
        (
            "image".to_owned(),
            json!(BASE64_STANDARD.encode(source.bytes)),
        ),
        (
            "aspect_ratio".to_owned(),
            json!(venice_aspect_ratio(request.model, request.aspect_ratio)),
        ),
        ("output_format".to_owned(), json!("jpeg")),
        ("safe_mode".to_owned(), json!(false)),
    ]);
    if let Some(resolution) = request.model.resolution {
        payload.insert("resolution".to_owned(), json!(resolution));
    }
    let body = serde_json::to_string(&payload).map_err(request_json_error)?;
    let response = transport.post_bytes(&HttpRequest {
        url: endpoint_url(base_url, "image/edit")?,
        bearer_token: api_key.to_owned(),
        body,
    })?;
    if response.status_code >= 400 {
        let body = String::from_utf8_lossy(&response.body);
        return Err(http_error(response.status_code, &body, &response.headers));
    }
    let content_type = response_content_type(&response.headers);
    let generation_id = header_value(&response.headers, "x-inference-request-id")
        .or_else(|| header_value(&response.headers, "x-request-id"));
    let model = header_value(&response.headers, "x-venice-model-id")
        .unwrap_or_else(|| request.model.id.to_owned());
    let picture = (!response.body.is_empty()).then_some(Picture {
        content_type,
        bytes: response.body,
    });
    let usage = published_usage(picture.is_some(), request.model.max_usd_micros);
    Ok(GeneratedImage {
        picture,
        text: String::new(),
        generation_id,
        model,
        upstream_provider: None,
        usage,
    })
}

fn venice_aspect_ratio(model: ImageModel, requested: &str) -> &str {
    if requested == "4:3" {
        model.fallback_4_3.unwrap_or(requested)
    } else {
        requested
    }
}

/// Exact-canvas pixel sizes divisible by 16 with max side 1280, matching
/// Venice's constraints for private diffusion models (`chroma`, `lustify-v8`,
/// `wai-Illustrious`).
const fn canvas_dimensions(aspect_ratio: &str) -> (u32, u32) {
    match aspect_ratio.as_bytes() {
        b"4:3" => (1152, 864),
        b"3:4" => (864, 1152),
        b"16:9" => (1280, 720),
        b"9:16" => (720, 1280),
        _ => (1024, 1024),
    }
}

fn published_usage(has_picture: bool, usd_micros: i128) -> Map<String, Value> {
    has_picture
        .then(|| ("cost".to_owned(), json!(dollars(usd_micros))))
        .into_iter()
        .collect()
}

fn header_value(headers: &BTreeMap<String, String>, name: &str) -> Option<String> {
    headers
        .get(name)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn response_content_type(headers: &BTreeMap<String, String>) -> String {
    headers
        .get("content-type")
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "image/jpeg".to_owned())
}

/// Micro-dollars as an exact decimal number of dollars.
fn dollars(usd_micros: i128) -> String {
    format!("{}.{:06}", usd_micros / 1_000_000, usd_micros % 1_000_000)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use bot_core::provider_pricing::{
        ImageModel, VENICE_CHROMA_IMAGE_MODEL, VENICE_QWEN_EDIT_MODEL, VENICE_QWEN_IMAGE_MODEL,
        VENICE_QWEN_UNRESTRICTED_EDIT_MODEL, VENICE_SEEDREAM_EDIT_MODEL,
        VENICE_SEEDREAM_IMAGE_MODEL,
    };

    use super::*;
    use crate::openrouter_chat::{BinaryHttpResponse, HttpResponse};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    struct Transport {
        reply: Result<HttpResponse, OpenRouterChatError>,
        binary_reply: Result<BinaryHttpResponse, OpenRouterChatError>,
        sent: RefCell<Vec<HttpRequest>>,
    }

    impl OpenRouterTransport for Transport {
        fn post(&self, request: &HttpRequest) -> Result<HttpResponse, OpenRouterChatError> {
            self.sent.borrow_mut().push(request.clone());
            self.reply.clone()
        }

        fn post_bytes(
            &self,
            request: &HttpRequest,
        ) -> Result<BinaryHttpResponse, OpenRouterChatError> {
            self.sent.borrow_mut().push(request.clone());
            self.binary_reply.clone()
        }
    }

    fn replying(status_code: u16, body: &str) -> Transport {
        Transport {
            reply: Ok(HttpResponse {
                status_code,
                body: body.to_owned(),
                headers: BTreeMap::new(),
            }),
            binary_reply: Ok(BinaryHttpResponse {
                status_code,
                body: body.as_bytes().to_vec(),
                headers: BTreeMap::new(),
            }),
            sent: RefCell::new(Vec::new()),
        }
    }

    fn replying_bytes(status_code: u16, body: &[u8], headers: &[(&str, &str)]) -> Transport {
        Transport {
            reply: Ok(HttpResponse {
                status_code,
                body: String::new(),
                headers: BTreeMap::new(),
            }),
            binary_reply: Ok(BinaryHttpResponse {
                status_code,
                body: body.to_vec(),
                headers: headers
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                    .collect(),
            }),
            sent: RefCell::new(Vec::new()),
        }
    }

    fn failing(error: OpenRouterChatError) -> Transport {
        Transport {
            reply: Err(error.clone()),
            binary_reply: Err(error),
            sent: RefCell::new(Vec::new()),
        }
    }

    fn generate(
        transport: &Transport,
        api_key: &str,
        base_url: &str,
    ) -> Result<GeneratedImage, OpenRouterChatError> {
        generate_with(
            transport,
            api_key,
            base_url,
            VENICE_SEEDREAM_IMAGE_MODEL,
            "16:9",
        )
    }

    fn generate_with(
        transport: &Transport,
        api_key: &str,
        base_url: &str,
        model: ImageModel,
        aspect_ratio: &str,
    ) -> Result<GeneratedImage, OpenRouterChatError> {
        generate_venice_image_with(
            transport,
            api_key,
            base_url,
            &ImageRequest {
                model,
                prompt: "a red cube on a white table",
                aspect_ratio,
                source: None,
            },
        )
    }

    fn edit_with(
        transport: &Transport,
        api_key: &str,
        base_url: &str,
        model: ImageModel,
        aspect_ratio: &str,
    ) -> Result<GeneratedImage, OpenRouterChatError> {
        generate_venice_image_with(
            transport,
            api_key,
            base_url,
            &ImageRequest {
                model,
                prompt: "make the cube blue",
                aspect_ratio,
                source: Some(SourceImage {
                    content_type: "image/jpeg",
                    bytes: b"\xFF\xD8\xFF\xE0src",
                }),
            },
        )
    }

    const BASE: &str = "https://venice.test/api/v1/";
    /// Venice's documented reply, with a tiny picture.
    const REPLY: &str = r#"{"id": "generate-image-1", "images": ["/9j/4A=="], "request": null,
        "timing": {"inferenceDuration": 1, "inferencePreprocessingTime": 1,
            "inferenceQueueTime": 1, "total": 3}}"#;

    #[test]
    fn a_picture_comes_back_decoded_at_the_published_price() -> TestResult {
        let transport = replying(200, REPLY);
        assert_eq!(
            generate(&transport, " key ", BASE)?,
            GeneratedImage {
                picture: Some(Picture {
                    content_type: "image/jpeg".to_owned(),
                    bytes: b"\xFF\xD8\xFF\xE0".to_vec(),
                }),
                text: String::new(),
                generation_id: Some("generate-image-1".to_owned()),
                model: "seedream-v5-5".to_owned(),
                upstream_provider: None,
                usage: Map::from_iter([("cost".to_owned(), json!("0.030000"))]),
            }
        );
        let sent = transport.sent.borrow();
        assert_eq!(sent[0].url, "https://venice.test/api/v1/image/generate");
        assert_eq!(sent[0].bearer_token, "key");
        assert_eq!(
            serde_json::from_str::<Value>(&sent[0].body)?,
            json!({
                "model": "seedream-v5-5",
                "prompt": "a red cube on a white table",
                "aspect_ratio": "16:9",
                "resolution": "1K",
                "format": "jpeg",
                "safe_mode": false,
                "hide_watermark": true,
            })
        );
        Ok(())
    }

    #[test]
    fn exact_canvas_and_fallback_aspect_ratio_models_send_valid_venice_payloads() -> TestResult {
        // Models without 4:3 support map 4:3 to their configured fallback.
        let qwen_transport = replying(200, REPLY);
        let qwen = generate_with(&qwen_transport, "key", BASE, VENICE_QWEN_IMAGE_MODEL, "4:3")?;
        assert_eq!(qwen.model, "qwen-image-3-5");
        assert_eq!(qwen.usage.get("cost"), Some(&json!("0.020000")));
        let body = serde_json::from_str::<Value>(&qwen_transport.sent.borrow()[0].body)?;
        assert_eq!(body["aspect_ratio"], "3:2");
        assert_eq!(body["resolution"], "1K");

        // Models with 4:3 support keep 4:3 unchanged.
        let seedream_4_3 = replying(200, REPLY);
        generate_with(
            &seedream_4_3,
            "key",
            BASE,
            VENICE_SEEDREAM_IMAGE_MODEL,
            "4:3",
        )?;
        let body = serde_json::from_str::<Value>(&seedream_4_3.sent.borrow()[0].body)?;
        assert_eq!(body["aspect_ratio"], "4:3");

        // Exact-canvas private models send pixel width and height, never resolution.
        for (ratio, width, height) in [
            ("1:1", 1024, 1024),
            ("4:3", 1152, 864),
            ("3:4", 864, 1152),
            ("16:9", 1280, 720),
            ("9:16", 720, 1280),
        ] {
            let transport = replying(200, REPLY);
            let image = generate_with(&transport, "key", BASE, VENICE_CHROMA_IMAGE_MODEL, ratio)?;
            assert_eq!(image.model, "chroma");
            assert_eq!(image.usage.get("cost"), Some(&json!("0.010000")));
            let body = serde_json::from_str::<Value>(&transport.sent.borrow()[0].body)?;
            assert_eq!(
                body,
                json!({
                    "model": "chroma",
                    "prompt": "a red cube on a white table",
                    "width": width,
                    "height": height,
                    "format": "jpeg",
                    "safe_mode": false,
                    "hide_watermark": true,
                })
            );
        }
        Ok(())
    }

    #[test]
    fn an_edit_posts_base64_and_returns_raw_image_bytes_at_its_published_price() -> TestResult {
        let raw_png = b"\x89PNG\r\n\x1A\n\xFF\xFEedited";
        let transport = replying_bytes(
            200,
            raw_png,
            &[
                ("content-type", "IMAGE/PNG; charset=binary"),
                ("x-inference-request-id", " inf-1 "),
                ("x-request-id", "req-fallback"),
                ("x-venice-model-id", " seedream-v5-5-edit "),
            ],
        );
        assert_eq!(
            edit_with(&transport, " key ", BASE, VENICE_SEEDREAM_EDIT_MODEL, "4:3",)?,
            GeneratedImage {
                picture: Some(Picture {
                    content_type: "image/png".to_owned(),
                    bytes: raw_png.to_vec(),
                }),
                text: String::new(),
                generation_id: Some("inf-1".to_owned()),
                model: "seedream-v5-5-edit".to_owned(),
                upstream_provider: None,
                usage: Map::from_iter([("cost".to_owned(), json!("0.042000"))]),
            }
        );
        let sent = transport.sent.borrow();
        assert_eq!(sent[0].url, "https://venice.test/api/v1/image/edit");
        assert_eq!(sent[0].bearer_token, "key");
        assert_eq!(
            serde_json::from_str::<Value>(&sent[0].body)?,
            json!({
                "model": "seedream-v5-5-edit",
                "prompt": "make the cube blue",
                "image": BASE64_STANDARD.encode(b"\xFF\xD8\xFF\xE0src"),
                "aspect_ratio": "4:3",
                "resolution": "1K",
                "output_format": "jpeg",
                "safe_mode": false,
            })
        );
        Ok(())
    }

    #[test]
    fn resolutionless_and_fallback_edits_and_empty_edit_replies_work() -> TestResult {
        let raw_jpeg = b"\xFF\xD8\xFF\xE0edited";
        let transport = replying_bytes(
            200,
            raw_jpeg,
            &[
                ("content-type", " ; charset=binary"),
                ("x-inference-request-id", "   "),
                ("x-request-id", " req-2 "),
                ("x-venice-model-id", ""),
            ],
        );
        let image = edit_with(
            &transport,
            "key",
            BASE,
            VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            "4:3",
        )?;
        assert_eq!(
            image.picture,
            Some(Picture {
                content_type: "image/jpeg".to_owned(),
                bytes: raw_jpeg.to_vec(),
            })
        );
        assert_eq!(image.generation_id.as_deref(), Some("req-2"));
        assert_eq!(image.model, "qwen-edit-uncensored");
        assert_eq!(image.usage.get("cost"), Some(&json!("0.040000")));
        let body = serde_json::from_str::<Value>(&transport.sent.borrow()[0].body)?;
        assert!(body.get("resolution").is_none());
        assert_eq!(body["aspect_ratio"], "4:3");

        let qwen_edit = replying_bytes(200, raw_jpeg, &[]);
        let qwen_image = edit_with(&qwen_edit, "key", BASE, VENICE_QWEN_EDIT_MODEL, "4:3")?;
        assert_eq!(qwen_image.usage.get("cost"), Some(&json!("0.030000")));
        let body = serde_json::from_str::<Value>(&qwen_edit.sent.borrow()[0].body)?;
        assert_eq!(body["aspect_ratio"], "3:2");
        assert_eq!(body["resolution"], "1K");

        let empty = edit_with(
            &replying_bytes(200, b"", &[]),
            "key",
            BASE,
            VENICE_SEEDREAM_EDIT_MODEL,
            "1:1",
        )?;
        assert_eq!(empty.picture, None);
        assert_eq!(empty.generation_id, None);
        assert!(empty.usage.is_empty());
        Ok(())
    }

    #[test]
    fn a_reply_without_a_picture_is_free() -> TestResult {
        for images in ["[]", r#"[""]"#, r#"["not base64"]"#, "[7]"] {
            let body = format!(r#"{{"images": {images}}}"#);
            let image = generate(&replying(200, &body), "key", BASE)?;
            assert_eq!(image.picture, None);
            assert_eq!(image.text, "");
            assert_eq!(image.generation_id, None);
            assert!(image.usage.is_empty());
        }
        Ok(())
    }

    #[test]
    fn failures_keep_their_reason() {
        for (status, body, expected) in [
            (200, "{}", OpenRouterChatError::MalformedResponse),
            (
                400,
                r#"{"error": "synthetic reason"}"#,
                OpenRouterChatError::Http {
                    status_code: 400,
                    message: "synthetic reason".to_owned(),
                },
            ),
        ] {
            assert_eq!(
                generate(&replying(status, body), "key", BASE),
                Err(expected)
            );
        }
        assert_eq!(
            edit_with(
                &replying_bytes(422, br#"{"error": "edit rejected"}"#, &[]),
                "key",
                BASE,
                VENICE_SEEDREAM_EDIT_MODEL,
                "1:1",
            ),
            Err(OpenRouterChatError::Http {
                status_code: 422,
                message: "edit rejected".to_owned(),
            })
        );
        let transport_err = OpenRouterChatError::Transport("reset".to_owned());
        assert_eq!(
            generate(&failing(transport_err.clone()), "key", BASE),
            Err(transport_err.clone())
        );
        assert_eq!(
            edit_with(
                &failing(transport_err.clone()),
                "key",
                BASE,
                VENICE_SEEDREAM_EDIT_MODEL,
                "1:1",
            ),
            Err(transport_err)
        );
        let broken = generate(&replying(200, "<html>"), "key", BASE);
        assert!(matches!(broken, Err(OpenRouterChatError::InvalidJson(_))));
        for (key, base, expected) in [
            (" ", BASE, OpenRouterChatError::MissingApiKey),
            ("key", "not a url", OpenRouterChatError::InvalidBaseUrl),
        ] {
            let transport = replying(200, REPLY);
            assert_eq!(generate(&transport, key, base), Err(expected.clone()));
            assert!(transport.sent.borrow().is_empty());
            let edit_transport = replying_bytes(200, b"\xFF\xD8", &[]);
            assert_eq!(
                edit_with(
                    &edit_transport,
                    key,
                    base,
                    VENICE_SEEDREAM_EDIT_MODEL,
                    "1:1",
                ),
                Err(expected)
            );
            assert!(edit_transport.sent.borrow().is_empty());
        }
    }

    #[test]
    fn prices_keep_every_micro_dollar() {
        for (usd_micros, expected) in [
            (1, "0.000001"),
            (10_000, "0.010000"),
            (30_000, "0.030000"),
            (42_000, "0.042000"),
            (2_500_000, "2.500000"),
        ] {
            assert_eq!(dollars(usd_micros), expected);
        }
    }
}
