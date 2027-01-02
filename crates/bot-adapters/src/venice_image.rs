//! Picture generation and photo editing through Venice's private image models.
//! `/image/generate` returns base64 in `images`; `/image/edit` returns the
//! edited image bytes directly. Neither reply says what it cost, so a verified,
//! decodable picture costs the model's published price. Replies flagged by
//! Venice as a content violation (`x-venice-is-content-violation: true`) or
//! without decodable image bytes are dropped and not charged.

use std::collections::BTreeMap;
use std::io::Cursor;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bot_core::media_reply::classify_media;
use image::ImageFormat;
use serde_json::{Map, Value, json};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::options::DecoderOptions;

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
    let (width, height) = canvas_dimensions(request.aspect_ratio.unwrap_or("1:1"));
    let payload = Map::from_iter([
        ("model".to_owned(), json!(request.model.id)),
        ("prompt".to_owned(), json!(request.prompt)),
        ("width".to_owned(), json!(width)),
        ("height".to_owned(), json!(height)),
        ("format".to_owned(), json!("jpeg")),
        ("safe_mode".to_owned(), json!(false)),
        ("hide_watermark".to_owned(), json!(true)),
    ]);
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
    let content_violation = is_content_violation(&response.headers);
    let picture = if content_violation {
        None
    } else {
        envelope
            .get("images")
            .and_then(Value::as_array)
            .ok_or(OpenRouterChatError::MalformedResponse)?
            .iter()
            .filter_map(Value::as_str)
            .filter_map(|data| BASE64_STANDARD.decode(data.trim()).ok())
            .find_map(verified_picture)
    };
    let usage = published_usage(picture.is_some(), request.model.max_usd_micros);
    Ok(GeneratedImage {
        picture,
        text: String::new(),
        content_violation,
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
        ("output_format".to_owned(), json!("jpeg")),
        ("safe_mode".to_owned(), json!(false)),
    ]);
    if let Some(aspect_ratio) = request.aspect_ratio {
        payload.insert("aspect_ratio".to_owned(), json!(aspect_ratio));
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
    let generation_id = header_value(&response.headers, "x-inference-request-id")
        .or_else(|| header_value(&response.headers, "x-request-id"));
    let model = header_value(&response.headers, "x-venice-model-id")
        .unwrap_or_else(|| request.model.id.to_owned());
    let content_violation = is_content_violation(&response.headers);
    let picture = if content_violation {
        None
    } else {
        verified_picture(response.body)
    };
    let usage = published_usage(picture.is_some(), request.model.max_usd_micros);
    Ok(GeneratedImage {
        picture,
        text: String::new(),
        content_violation,
        generation_id,
        model,
        upstream_provider: None,
        usage,
    })
}

/// Maximum decoded PNG pixel buffer accepted from Venice (64 MiB).
const MAX_PNG_DECODE_BYTES: usize = 64 * 1024 * 1024;

/// Verifies the payload decodes as a valid JPEG (strict mode with EOI), PNG
/// (decoded through the first `IEND` with no trailing bytes), or WebP image so
/// truncated, corrupt, or non-image HTTP 200 responses are never billed or
/// sent to Telegram.
fn verified_picture(bytes: Vec<u8>) -> Option<Picture> {
    let media = classify_media("", &bytes, "").ok()?;
    let valid = match media.content_type.as_str() {
        "image/jpeg" => {
            let options = DecoderOptions::default().set_strict_mode(true);
            bytes.ends_with(b"\xFF\xD9")
                && JpegDecoder::new_with_options(Cursor::new(&bytes), options)
                    .decode()
                    .is_ok()
        }
        "image/png" => valid_png(&bytes),
        "image/webp" => image::load_from_memory_with_format(&bytes, ImageFormat::WebP).is_ok(),
        _ => false,
    };
    valid.then_some(Picture {
        content_type: media.content_type,
        bytes,
    })
}

const fn within_png_decode_limit(size: usize) -> bool {
    size <= MAX_PNG_DECODE_BYTES
}

/// Walks PNG chunk headers to ensure the first `IEND` chunk reaches the exact
/// end of `bytes`, rejecting duplicate `IEND` chunks or appended data.
fn png_ends_at_first_iend(bytes: &[u8]) -> bool {
    let mut offset = 8_usize;
    while let Some(header) = bytes.get(offset..offset.saturating_add(8)) {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let kind = &header[4..8];
        let next = offset.saturating_add(12).saturating_add(len);
        if next > bytes.len() {
            return false;
        }
        offset = next;
        if kind == b"IEND" {
            return offset == bytes.len();
        }
    }
    false
}

fn valid_png(bytes: &[u8]) -> bool {
    let limits = png::Limits {
        bytes: MAX_PNG_DECODE_BYTES,
    };
    let Ok(mut reader) = png::Decoder::new_with_limits(Cursor::new(bytes), limits).read_info()
    else {
        return false;
    };
    reader
        .output_buffer_size()
        .filter(|&size| within_png_decode_limit(size))
        .is_some_and(|size| {
            let mut buffer = vec![0; size];
            reader.next_frame(&mut buffer).is_ok()
                && reader.finish().is_ok()
                && png_ends_at_first_iend(bytes)
        })
}

fn is_content_violation(headers: &BTreeMap<String, String>) -> bool {
    header_value(headers, "x-venice-is-content-violation")
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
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

/// Micro-dollars as an exact decimal number of dollars.
fn dollars(usd_micros: i128) -> String {
    format!("{}.{:06}", usd_micros / 1_000_000, usd_micros % 1_000_000)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::io::Cursor;

    use bot_core::provider_pricing::{
        ImageModel, VENICE_ANIME_IMAGE_MODEL, VENICE_CHROMA_IMAGE_MODEL,
        VENICE_LUSTIFY_IMAGE_MODEL, VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
    };
    use image::{ImageFormat, Rgb, RgbImage};

    use super::*;
    use crate::openrouter_chat::{BinaryHttpResponse, HttpResponse};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn tiny_image(format: ImageFormat) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut out = Cursor::new(Vec::new());
        RgbImage::from_pixel(1, 1, Rgb([255, 0, 0])).write_to(&mut out, format)?;
        Ok(out.into_inner())
    }

    fn valid_reply() -> Result<(Vec<u8>, String), Box<dyn std::error::Error>> {
        let jpeg = tiny_image(ImageFormat::Jpeg)?;
        let body = json!({
            "id": "generate-image-1",
            "images": [BASE64_STANDARD.encode(&jpeg)],
            "request": null,
            "timing": {
                "inferenceDuration": 1,
                "inferencePreprocessingTime": 1,
                "inferenceQueueTime": 1,
                "total": 3,
            },
        })
        .to_string();
        Ok((jpeg, body))
    }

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
        replying_with_headers(status_code, body, &[])
    }

    fn replying_with_headers(status_code: u16, body: &str, headers: &[(&str, &str)]) -> Transport {
        let header_map: BTreeMap<String, String> = headers
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        Transport {
            reply: Ok(HttpResponse {
                status_code,
                body: body.to_owned(),
                headers: header_map.clone(),
            }),
            binary_reply: Ok(BinaryHttpResponse {
                status_code,
                body: body.as_bytes().to_vec(),
                headers: header_map,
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
            VENICE_CHROMA_IMAGE_MODEL,
            Some("16:9"),
        )
    }

    fn generate_with(
        transport: &Transport,
        api_key: &str,
        base_url: &str,
        model: ImageModel,
        aspect_ratio: Option<&str>,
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
        aspect_ratio: Option<&str>,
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

    #[test]
    fn a_picture_comes_back_decoded_at_the_published_price() -> TestResult {
        let (jpeg, reply) = valid_reply()?;
        let transport = replying(200, &reply);
        assert_eq!(
            generate(&transport, " key ", BASE)?,
            GeneratedImage {
                picture: Some(Picture {
                    content_type: "image/jpeg".to_owned(),
                    bytes: jpeg,
                }),
                text: String::new(),
                content_violation: false,
                generation_id: Some("generate-image-1".to_owned()),
                model: "chroma".to_owned(),
                upstream_provider: None,
                usage: Map::from_iter([("cost".to_owned(), json!("0.010000"))]),
            }
        );
        let sent = transport.sent.borrow();
        assert_eq!(sent[0].url, "https://venice.test/api/v1/image/generate");
        assert_eq!(sent[0].bearer_token, "key");
        assert_eq!(
            serde_json::from_str::<Value>(&sent[0].body)?,
            json!({
                "model": "chroma",
                "prompt": "a red cube on a white table",
                "width": 1280,
                "height": 720,
                "format": "jpeg",
                "safe_mode": false,
                "hide_watermark": true,
            })
        );
        Ok(())
    }

    #[test]
    fn private_models_send_exact_canvas_dimensions_and_default_square() -> TestResult {
        let (_, reply) = valid_reply()?;
        for (model, ratio, width, height) in [
            (VENICE_CHROMA_IMAGE_MODEL, None, 1024, 1024),
            (VENICE_CHROMA_IMAGE_MODEL, Some("1:1"), 1024, 1024),
            (VENICE_LUSTIFY_IMAGE_MODEL, Some("4:3"), 1152, 864),
            (VENICE_ANIME_IMAGE_MODEL, Some("3:4"), 864, 1152),
            (VENICE_CHROMA_IMAGE_MODEL, Some("16:9"), 1280, 720),
            (VENICE_LUSTIFY_IMAGE_MODEL, Some("9:16"), 720, 1280),
        ] {
            let transport = replying(200, &reply);
            let image = generate_with(&transport, "key", BASE, model, ratio)?;
            assert_eq!(image.model, model.id);
            assert_eq!(image.usage.get("cost"), Some(&json!("0.010000")));
            let body = serde_json::from_str::<Value>(&transport.sent.borrow()[0].body)?;
            assert_eq!(
                body,
                json!({
                    "model": model.id,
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
        let raw_png = tiny_image(ImageFormat::Png)?;
        let transport = replying_bytes(
            200,
            &raw_png,
            &[
                ("content-type", "IMAGE/JPEG"),
                ("x-inference-request-id", " inf-1 "),
                ("x-request-id", "req-fallback"),
                ("x-venice-model-id", " qwen-edit-uncensored "),
            ],
        );
        assert_eq!(
            edit_with(
                &transport,
                " key ",
                BASE,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                Some("4:3"),
            )?,
            GeneratedImage {
                picture: Some(Picture {
                    content_type: "image/png".to_owned(),
                    bytes: raw_png,
                }),
                text: String::new(),
                content_violation: false,
                generation_id: Some("inf-1".to_owned()),
                model: "qwen-edit-uncensored".to_owned(),
                upstream_provider: None,
                usage: Map::from_iter([("cost".to_owned(), json!("0.040000"))]),
            }
        );
        let sent = transport.sent.borrow();
        assert_eq!(sent[0].url, "https://venice.test/api/v1/image/edit");
        assert_eq!(sent[0].bearer_token, "key");
        assert_eq!(
            serde_json::from_str::<Value>(&sent[0].body)?,
            json!({
                "model": "qwen-edit-uncensored",
                "prompt": "make the cube blue",
                "image": BASE64_STANDARD.encode(b"\xFF\xD8\xFF\xE0src"),
                "aspect_ratio": "4:3",
                "output_format": "jpeg",
                "safe_mode": false,
            })
        );
        Ok(())
    }

    #[test]
    fn edits_without_aspect_ratio_omit_it_and_fall_back_on_request_headers() -> TestResult {
        let raw_webp = tiny_image(ImageFormat::WebP)?;
        let transport = replying_bytes(
            200,
            &raw_webp,
            &[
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
            None,
        )?;
        assert_eq!(
            image.picture,
            Some(Picture {
                content_type: "image/webp".to_owned(),
                bytes: raw_webp,
            })
        );
        assert_eq!(image.generation_id.as_deref(), Some("req-2"));
        assert_eq!(image.model, "qwen-edit-uncensored");
        assert_eq!(image.usage.get("cost"), Some(&json!("0.040000")));
        let body = serde_json::from_str::<Value>(&transport.sent.borrow()[0].body)?;
        assert!(body.get("aspect_ratio").is_none());
        assert!(body.get("resolution").is_none());
        Ok(())
    }

    #[test]
    fn non_image_truncated_and_empty_replies_are_free() -> TestResult {
        // Build a real multi-block 64x64 JPEG so mid-scan truncation, middle
        // corruption, and missing EOI markers are all exercised.
        let mut big_jpeg_out = Cursor::new(Vec::new());
        let big_img = RgbImage::from_fn(64, 64, |x, y| {
            Rgb([
                u8::try_from((x * 7 + y * 3) % 256).unwrap_or(0),
                u8::try_from((x * 11 + y * 5) % 256).unwrap_or(0),
                u8::try_from((x * 13 + y * 17) % 256).unwrap_or(0),
            ])
        });
        big_img.write_to(&mut big_jpeg_out, ImageFormat::Jpeg)?;
        let full_jpeg = big_jpeg_out.into_inner();
        let tiny_cut_jpeg = full_jpeg[..full_jpeg.len() / 20].to_vec();
        let half_jpeg = full_jpeg[..full_jpeg.len() / 2].to_vec();
        let missing_eoi_jpeg = full_jpeg[..full_jpeg.len() - 2].to_vec();
        let mut corrupt_mid_jpeg = full_jpeg.clone();
        let mid = corrupt_mid_jpeg.len() * 3 / 5;
        // Invalid unstuffed marker inside entropy-coded scan data.
        corrupt_mid_jpeg[mid] = 0xFF;
        corrupt_mid_jpeg[mid + 1] = 0xAA;

        let png_crc32 = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFF_u32;
            for &byte in data {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        };
        let rewrite_ihdr_dims = |png: &[u8], width: u32, height: u32| -> Vec<u8> {
            let mut out = png.to_vec();
            out[16..20].copy_from_slice(&width.to_be_bytes());
            out[20..24].copy_from_slice(&height.to_be_bytes());
            let crc = png_crc32(&out[12..29]);
            out[29..33].copy_from_slice(&crc.to_be_bytes());
            out
        };

        assert!(within_png_decode_limit(67_108_864));
        assert!(!within_png_decode_limit(67_108_865));

        let full_png = tiny_image(ImageFormat::Png)?;
        let missing_iend_crc_png = full_png[..full_png.len() - 4].to_vec();
        // Flip a byte in IHDR without updating its CRC while keeping IEND intact.
        let mut corrupt_ihdr_png = full_png.clone();
        corrupt_ihdr_png[16] ^= 0xFF;
        // Flip a byte inside the IDAT payload while keeping the IEND trailer intact.
        let mut corrupt_idat_png = full_png.clone();
        let idat_offset = full_png.len() - 18;
        corrupt_idat_png[idat_offset] ^= 0xFF;
        // Insert a truncated 32-byte tEXt chunk header immediately before IEND.
        let mut trailing_chunk_png = full_png[..full_png.len() - 12].to_vec();
        trailing_chunk_png.extend_from_slice(&[0x00, 0x00, 0x00, 0x20, b't', b'E', b'X', b't']);
        trailing_chunk_png.extend_from_slice(&full_png[full_png.len() - 12..]);
        // Append trailing bytes after a valid PNG's IEND.
        let mut after_iend_png = full_png.clone();
        after_iend_png.extend_from_slice(&[0x00, 0x00, 0x00, 0x20, b't', b'E', b'X', b't']);
        // Append a duplicate 12-byte IEND chunk after the first IEND.
        let mut duplicate_iend_png = full_png.clone();
        duplicate_iend_png.extend_from_slice(&full_png[full_png.len() - 12..]);
        // Append garbage plus a second IEND chunk after the first IEND.
        let mut garbage_then_iend_png = full_png.clone();
        garbage_then_iend_png.extend_from_slice(b"garbage");
        garbage_then_iend_png.extend_from_slice(&full_png[full_png.len() - 12..]);

        // Exercise all png_ends_at_first_iend boundary paths directly too.
        assert!(png_ends_at_first_iend(&full_png));
        assert!(!png_ends_at_first_iend(&full_png[..full_png.len() - 12]));
        assert!(!png_ends_at_first_iend(&missing_iend_crc_png));
        assert!(!png_ends_at_first_iend(&duplicate_iend_png));
        assert!(!png_ends_at_first_iend(&garbage_then_iend_png));
        // Valid CRCs throughout, but IHDR declares height=2 while IDAT has 1 row
        // (only rejected by `next_frame()`, not `finish()`).
        let short_row_png = rewrite_ihdr_dims(&full_png, 1, 2);
        // Valid IHDR CRC declaring 8192x8192 RGB (~192 MiB decoded) and
        // 1_000_000x1_000_000 RGB (3 TB decoded); both must reject before
        // allocating the output buffer.
        let huge_png = rewrite_ihdr_dims(&full_png, 8_192, 8_192);
        let bomb_png = rewrite_ihdr_dims(&full_png, 1_000_000, 1_000_000);

        let full_webp = tiny_image(ImageFormat::WebP)?;
        let truncated_webp = full_webp[..full_webp.len() - 4].to_vec();

        for images in [
            "[]".to_owned(),
            r#"[""]"#.to_owned(),
            r#"["not base64"]"#.to_owned(),
            r#"["SGVsbG8="]"#.to_owned(),
            // Only JPEG magic bytes, not a decodable JPEG.
            r#"["/9j/4A=="]"#.to_owned(),
            json!([BASE64_STANDARD.encode(&tiny_cut_jpeg)]).to_string(),
            json!([BASE64_STANDARD.encode(&half_jpeg)]).to_string(),
            json!([BASE64_STANDARD.encode(&missing_eoi_jpeg)]).to_string(),
            json!([BASE64_STANDARD.encode(&corrupt_mid_jpeg)]).to_string(),
            json!([BASE64_STANDARD.encode(&missing_iend_crc_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&corrupt_ihdr_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&corrupt_idat_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&trailing_chunk_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&after_iend_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&duplicate_iend_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&garbage_then_iend_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&short_row_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&huge_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&bomb_png)]).to_string(),
            json!([BASE64_STANDARD.encode(&truncated_webp)]).to_string(),
            "[7]".to_owned(),
        ] {
            let body = format!(r#"{{"images": {images}}}"#);
            let image = generate(&replying(200, &body), "key", BASE)?;
            assert_eq!(image.picture, None);
            assert_eq!(image.text, "");
            assert!(!image.content_violation);
            assert_eq!(image.generation_id, None);
            assert!(image.usage.is_empty());
        }
        for (body, content_type) in [
            (b"".as_slice(), "image/jpeg"),
            (b"\xFF\xD8\xFF".as_slice(), "image/jpeg"),
            (b"\xFF\xD8\xFF\xE0truncated".as_slice(), "image/jpeg"),
            (tiny_cut_jpeg.as_slice(), "image/jpeg"),
            (half_jpeg.as_slice(), "image/jpeg"),
            (missing_eoi_jpeg.as_slice(), "image/jpeg"),
            (corrupt_mid_jpeg.as_slice(), "image/jpeg"),
            (b"\x89PNG\r\n\x1A\ntruncated".as_slice(), "image/png"),
            (missing_iend_crc_png.as_slice(), "image/png"),
            (corrupt_ihdr_png.as_slice(), "image/png"),
            (corrupt_idat_png.as_slice(), "image/png"),
            (trailing_chunk_png.as_slice(), "image/png"),
            (after_iend_png.as_slice(), "image/png"),
            (duplicate_iend_png.as_slice(), "image/png"),
            (garbage_then_iend_png.as_slice(), "image/png"),
            (short_row_png.as_slice(), "image/png"),
            (huge_png.as_slice(), "image/png"),
            (bomb_png.as_slice(), "image/png"),
            (b"RIFF\0\0\0\0WEBPVP8 ".as_slice(), "image/webp"),
            (truncated_webp.as_slice(), "image/webp"),
            (br#"{"error":"unavailable"}"#.as_slice(), "application/json"),
            (b"<html>error</html>".as_slice(), "text/html"),
            (b"GIF89a....".as_slice(), "image/gif"),
        ] {
            let image = edit_with(
                &replying_bytes(200, body, &[("content-type", content_type)]),
                "key",
                BASE,
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                None,
            )?;
            assert_eq!(image.picture, None);
            assert_eq!(image.text, "");
            assert!(!image.content_violation);
            assert_eq!(image.generation_id, None);
            assert!(image.usage.is_empty());
        }
        Ok(())
    }

    #[test]
    fn content_violation_blackouts_are_dropped_and_free() -> TestResult {
        let (jpeg, reply) = valid_reply()?;
        let gen_blocked = generate(
            &replying_with_headers(200, &reply, &[("x-venice-is-content-violation", "True")]),
            "key",
            BASE,
        )?;
        assert_eq!(gen_blocked.picture, None);
        assert_eq!(gen_blocked.text, "");
        assert!(gen_blocked.content_violation);
        assert_eq!(
            gen_blocked.generation_id.as_deref(),
            Some("generate-image-1")
        );
        assert!(gen_blocked.usage.is_empty());

        let gen_allowed = generate(
            &replying_with_headers(200, &reply, &[("x-venice-is-content-violation", "false")]),
            "key",
            BASE,
        )?;
        assert!(gen_allowed.picture.is_some());
        assert!(!gen_allowed.content_violation);
        assert_eq!(gen_allowed.usage.get("cost"), Some(&json!("0.010000")));

        let edit_blocked = edit_with(
            &replying_bytes(
                200,
                &jpeg,
                &[
                    ("x-venice-is-content-violation", " true "),
                    ("x-request-id", "req-blocked"),
                ],
            ),
            "key",
            BASE,
            VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
            None,
        )?;
        assert_eq!(edit_blocked.picture, None);
        assert_eq!(edit_blocked.text, "");
        assert!(edit_blocked.content_violation);
        assert_eq!(edit_blocked.generation_id.as_deref(), Some("req-blocked"));
        assert!(edit_blocked.usage.is_empty());
        Ok(())
    }

    #[test]
    fn failures_keep_their_reason() -> TestResult {
        let (jpeg, reply) = valid_reply()?;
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
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                Some("1:1"),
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
                VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                Some("1:1"),
            ),
            Err(transport_err)
        );
        let broken = generate(&replying(200, "<html>"), "key", BASE);
        assert!(matches!(broken, Err(OpenRouterChatError::InvalidJson(_))));
        for (key, base, expected) in [
            (" ", BASE, OpenRouterChatError::MissingApiKey),
            ("key", "not a url", OpenRouterChatError::InvalidBaseUrl),
        ] {
            let transport = replying(200, &reply);
            assert_eq!(generate(&transport, key, base), Err(expected.clone()));
            assert!(transport.sent.borrow().is_empty());
            let edit_transport = replying_bytes(200, &jpeg, &[]);
            assert_eq!(
                edit_with(
                    &edit_transport,
                    key,
                    base,
                    VENICE_QWEN_UNRESTRICTED_EDIT_MODEL,
                    Some("1:1"),
                ),
                Err(expected)
            );
            assert!(edit_transport.sent.borrow().is_empty());
        }
        Ok(())
    }

    #[test]
    fn prices_keep_every_micro_dollar() {
        for (usd_micros, expected) in [
            (1, "0.000001"),
            (10_000, "0.010000"),
            (40_000, "0.040000"),
            (2_500_000, "2.500000"),
        ] {
            assert_eq!(dollars(usd_micros), expected);
        }
    }
}
