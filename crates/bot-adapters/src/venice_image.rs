//! Picture generation through Venice's image API. The picture comes back as
//! base64 in `images`. The reply does not say what it cost, so a picture
//! costs the model's published price.

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::{Map, Value, json};

use crate::openrouter_chat::{
    HttpRequest, OpenRouterChatError, OpenRouterTransport, endpoint_url, http_error, invalid_json,
    request_json_error,
};
use crate::openrouter_image::{GeneratedImage, ImageRequest, Picture};

/// Venice answers 200 with a black picture when one breaks its rules, and
/// says so in one of these headers.
const VIOLATION_HEADERS: [&str; 2] = [
    "x-venice-is-content-violation",
    "x-venice-is-adult-model-content-violation",
];

/// Makes a picture from text, without Venice's blur for adult content. It
/// ignores `request.source`: edits stay with the filtered models.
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
    let body = serde_json::to_string(&json!({
        "model": request.model.id,
        "prompt": request.prompt,
        "aspect_ratio": request.aspect_ratio,
        // The published price in `provider_pricing.rs` is for this size.
        "resolution": "1K",
        "format": "jpeg",
        "safe_mode": false,
        "hide_watermark": true,
    }))
    .map_err(request_json_error)?;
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
    let rejected = VIOLATION_HEADERS.iter().any(|name| {
        response
            .headers
            .get(*name)
            .is_some_and(|value| value == "true")
    });
    // Venice made the black picture too, so only a reply without one is free.
    let usage = picture
        .iter()
        .map(|_| {
            (
                "cost".to_owned(),
                json!(dollars(request.model.max_usd_micros)),
            )
        })
        .collect::<Map<_, _>>();
    Ok(GeneratedImage {
        picture: picture.filter(|_| !rejected).map(|bytes| Picture {
            content_type: "image/jpeg".to_owned(),
            bytes,
        }),
        text: if rejected {
            "the picture breaks Venice's content rules".to_owned()
        } else {
            String::new()
        },
        generation_id: envelope
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        model: request.model.id.to_owned(),
        upstream_provider: None,
        usage,
    })
}

/// Micro-dollars as an exact decimal number of dollars.
fn dollars(usd_micros: i128) -> String {
    format!("{}.{:06}", usd_micros / 1_000_000, usd_micros % 1_000_000)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use bot_core::provider_pricing::UNCENSORED_IMAGE_MODEL;

    use super::*;
    use crate::openrouter_chat::HttpResponse;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    struct Transport {
        reply: HttpResponse,
        sent: RefCell<Vec<HttpRequest>>,
    }

    impl OpenRouterTransport for Transport {
        fn post(&self, request: &HttpRequest) -> Result<HttpResponse, OpenRouterChatError> {
            self.sent.borrow_mut().push(request.clone());
            Ok(self.reply.clone())
        }
    }

    fn replying(status_code: u16, body: &str, headers: &[(&str, &str)]) -> Transport {
        Transport {
            reply: HttpResponse {
                status_code,
                body: body.to_owned(),
                headers: headers
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                    .collect::<BTreeMap<_, _>>(),
            },
            sent: RefCell::new(Vec::new()),
        }
    }

    fn generate(
        transport: &Transport,
        api_key: &str,
        base_url: &str,
    ) -> Result<GeneratedImage, OpenRouterChatError> {
        generate_venice_image_with(
            transport,
            api_key,
            base_url,
            &ImageRequest {
                model: UNCENSORED_IMAGE_MODEL,
                prompt: "a red cube on a white table",
                aspect_ratio: "16:9",
                source: None,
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
        let clean = [
            ("x-venice-is-content-violation", "false"),
            ("x-venice-is-adult-model-content-violation", "false"),
        ];
        let transport = replying(200, REPLY, &clean);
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
    fn a_rejected_picture_is_paid_for_but_never_sent() -> TestResult {
        for header in VIOLATION_HEADERS {
            let image = generate(&replying(200, REPLY, &[(header, "true")]), "key", BASE)?;
            assert_eq!(image.picture, None);
            assert_eq!(image.text, "the picture breaks Venice's content rules");
            assert_eq!(image.usage.get("cost"), Some(&json!("0.030000")));
        }
        Ok(())
    }

    #[test]
    fn a_reply_without_a_picture_is_free() -> TestResult {
        for images in ["[]", r#"[""]"#, r#"["not base64"]"#, "[7]"] {
            let body = format!(r#"{{"images": {images}}}"#);
            let image = generate(&replying(200, &body, &[]), "key", BASE)?;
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
                generate(&replying(status, body, &[]), "key", BASE),
                Err(expected)
            );
        }
        let broken = generate(&replying(200, "<html>", &[]), "key", BASE);
        assert!(matches!(broken, Err(OpenRouterChatError::InvalidJson(_))));
        for (key, base, expected) in [
            (" ", BASE, OpenRouterChatError::MissingApiKey),
            ("key", "not a url", OpenRouterChatError::InvalidBaseUrl),
        ] {
            let transport = replying(200, REPLY, &[]);
            assert_eq!(generate(&transport, key, base), Err(expected));
            assert!(transport.sent.borrow().is_empty());
        }
    }

    #[test]
    fn prices_keep_every_micro_dollar() {
        for (usd_micros, expected) in [
            (1, "0.000001"),
            (30_000, "0.030000"),
            (2_500_000, "2.500000"),
        ] {
            assert_eq!(dollars(usd_micros), expected);
        }
    }
}
