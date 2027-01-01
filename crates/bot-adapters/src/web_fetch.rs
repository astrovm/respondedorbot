//! Bounded public-web fetcher for AI tools with redirect-level SSRF checks.

use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use bot_core::locale::Locale;
use reqwest::blocking::Client;
use reqwest::header::{CONTENT_TYPE, LOCATION, USER_AGENT};
use reqwest::redirect::Policy;
use serde_json::Value;
use std::sync::OnceLock;
use thiserror::Error;
use url::{Host, Url};

use bot_core::media_reply::UPLOAD_MAX_BYTES;

use crate::browser::{PageRenderer, RenderError};
use crate::http_client::{BROWSER_USER_AGENT, error_chain};
use crate::public_dns::PublicOnlyDns;

/// News pages often put most of a megabyte of inline scripts before the
/// article, so the byte cap has to reach past them; `FETCH_MAX_CHARS` still
/// bounds what the model reads.
pub const FETCH_MAX_BYTES: usize = 2_097_152;
pub const FETCH_MAX_CHARS: usize = 12_000;
pub const FETCH_MAX_REDIRECTS: usize = 5;
const FXTWITTER_API_BASE: &str = "https://api.fxtwitter.com/status";
/// A page with less visible text than this that holds an iframe is a wrapper
/// around the iframe's page.
const IFRAME_WRAPPER_MAX_CHARS: usize = 200;
/// A page with scripts and less visible text than this is probably built by
/// JavaScript, so it is rendered in a browser.
pub const RENDER_BELOW_CHARS: usize = 3_000;
/// How long a file the bot sends on may take to download.
const MEDIA_FETCH_TIMEOUT: Duration = Duration::from_secs(60);
/// Page tags that point at the page's main picture, best first.
const PAGE_IMAGE_TAGS: &[&str] = &["og:image:secure_url", "og:image", "twitter:image"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebFetchResponse {
    pub status_code: u16,
    pub content_type: String,
    pub location: Option<String>,
    pub body: Vec<u8>,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WebFetchTransportError {
    #[error("request timed out")]
    Timeout,
    #[error("connection failed")]
    Connection,
    #[error("request failed: {0}")]
    Other(String),
}

pub trait WebFetchTransport {
    fn get(&self, url: &str) -> Result<WebFetchResponse, WebFetchTransportError>;
}

pub trait HostResolver {
    fn addresses(&self, hostname: &str, port: u16) -> Result<Vec<IpAddr>, String>;
}

pub struct SystemHostResolver;

impl HostResolver for SystemHostResolver {
    fn addresses(&self, hostname: &str, port: u16) -> Result<Vec<IpAddr>, String> {
        (hostname, port)
            .to_socket_addrs()
            .map(|addresses| addresses.map(|address| address.ip()).collect())
            .map_err(|error| error.to_string())
    }
}

pub struct ReqwestWebFetchTransport {
    client: Client,
    max_bytes: usize,
}

impl ReqwestWebFetchTransport {
    pub fn new() -> Result<Self, WebFetchTransportError> {
        static CLIENT: OnceLock<Client> = OnceLock::new();
        crate::http_client::shared_client(&CLIENT, || {
            Client::builder()
                .timeout(Duration::from_secs(8))
                .redirect(Policy::none())
                .dns_resolver(Arc::new(PublicOnlyDns))
                .build()
        })
        .map(|client| Self {
            client,
            max_bytes: FETCH_MAX_BYTES,
        })
        .map_err(classify_error)
    }

    /// A transport whose every request ends within `timeout`, for reads that
    /// are optional context and must not hold up a reply.
    pub fn with_timeout(timeout: Duration) -> Result<Self, WebFetchTransportError> {
        Client::builder()
            .timeout(timeout)
            .redirect(Policy::none())
            .dns_resolver(Arc::new(PublicOnlyDns))
            .build()
            .map(|client| Self {
                client,
                max_bytes: FETCH_MAX_BYTES,
            })
            .map_err(classify_error)
    }

    /// A transport for files the bot sends on: it reads up to the bot's
    /// upload limit and gives a large file time to arrive.
    pub fn for_media() -> Result<Self, WebFetchTransportError> {
        static CLIENT: OnceLock<Client> = OnceLock::new();
        crate::http_client::shared_client(&CLIENT, || {
            Client::builder()
                .connect_timeout(Duration::from_secs(8))
                .timeout(MEDIA_FETCH_TIMEOUT)
                .redirect(Policy::none())
                .dns_resolver(Arc::new(PublicOnlyDns))
                .build()
        })
        .map(|client| Self {
            client,
            max_bytes: UPLOAD_MAX_BYTES,
        })
        .map_err(classify_error)
    }
}

impl WebFetchTransport for ReqwestWebFetchTransport {
    fn get(&self, url: &str) -> Result<WebFetchResponse, WebFetchTransportError> {
        let mut response = self
            .client
            .get(url)
            .header(USER_AGENT, BROWSER_USER_AGENT)
            .send()
            .map_err(classify_error)?;
        let status_code = response.status().as_u16();
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let location = response
            .headers()
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .map(ToOwned::to_owned);
        // Only a successful file needs the large cap. Redirects, errors and
        // pages are read like any page.
        let max_bytes = if (200..300).contains(&status_code)
            && !content_type.to_ascii_lowercase().contains("html")
        {
            self.max_bytes
        } else {
            self.max_bytes.min(FETCH_MAX_BYTES)
        };
        let mut body = Vec::new();
        response
            .by_ref()
            .take(
                u64::try_from(max_bytes)
                    .unwrap_or(u64::MAX)
                    .saturating_add(1),
            )
            .read_to_end(&mut body)
            .map_err(|error| WebFetchTransportError::Other(error_chain(&error)))?;
        let truncated = body.len() > max_bytes;
        body.truncate(max_bytes);
        Ok(WebFetchResponse {
            status_code,
            content_type,
            location,
            body,
            truncated,
        })
    }
}

fn classify_error(error: reqwest::Error) -> WebFetchTransportError {
    if error.is_timeout() {
        WebFetchTransportError::Timeout
    } else if error.is_connect() {
        WebFetchTransportError::Connection
    } else {
        WebFetchTransportError::Other(error_chain(&error))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebFetchContent {
    pub url: String,
    pub status_code: u16,
    pub content_type: String,
    pub title: Option<String>,
    pub canonical_url: Option<String>,
    pub content: String,
    pub truncated: bool,
    pub has_scripts: bool,
    pub rendering: Rendering,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rendering {
    /// The page as the server sent it.
    Static,
    /// The page after a browser ran its scripts.
    Rendered,
    /// The page as the server sent it, because rendering failed.
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PublicFetchError {
    #[error("url no permitida")]
    Blocked { url: String },
    #[error("no se pudo obtener la url")]
    Request { url: String, detail: String },
    /// The host's name did not resolve. The site can still exist: the
    /// server's DNS may filter or not yet know a new domain.
    #[error("el dominio no resolvió")]
    Unresolved { url: String, detail: String },
}

impl PublicFetchError {
    #[must_use]
    pub fn url(&self) -> &str {
        match self {
            Self::Blocked { url } | Self::Request { url, .. } | Self::Unresolved { url, .. } => url,
        }
    }

    #[must_use]
    pub const fn public_message(&self, locale: Locale) -> &'static str {
        match (self, locale) {
            (Self::Blocked { .. }, Locale::Es) => "URL no permitida",
            (Self::Blocked { .. }, Locale::En) => "URL is not allowed",
            (Self::Request { .. }, Locale::Es) => "no se pudo obtener la URL",
            (Self::Request { .. }, Locale::En) => "could not fetch the URL",
            (Self::Unresolved { .. }, Locale::Es) => {
                "el dominio no resolvió desde el servidor del bot (falló el DNS); eso no prueba que el sitio no exista"
            }
            (Self::Unresolved { .. }, Locale::En) => {
                "the domain did not resolve from the bot's server (DNS lookup failed); this does not prove the site does not exist"
            }
        }
    }
}

/// Follows redirects from `url`, checking every hop is public, and returns
/// the first successful response. `url` ends up at the address that answered.
fn fetch_public_response<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    url: &mut Url,
    redirect_count: &mut usize,
) -> Result<WebFetchResponse, PublicFetchError> {
    loop {
        ensure_public(url, resolver)?;
        let response = transport
            .get(url.as_str())
            .map_err(|error| PublicFetchError::Request {
                url: url.to_string(),
                detail: error.to_string(),
            })?;
        if (300..400).contains(&response.status_code) {
            let Some(location) = response.location.as_deref() else {
                return Err(PublicFetchError::Request {
                    url: url.to_string(),
                    detail: "redirect response omitted Location".to_owned(),
                });
            };
            next_hop(url, redirect_count)?;
            *url = url
                .join(location)
                .ok()
                .and_then(|value| normalize_http_url(value.as_str()))
                .ok_or_else(|| PublicFetchError::Blocked {
                    url: location.to_owned(),
                })?;
            continue;
        }
        if !(200..300).contains(&response.status_code) {
            return Err(PublicFetchError::Request {
                url: url.to_string(),
                detail: format!("HTTP {}", response.status_code),
            });
        }
        return Ok(response);
    }
}

/// Downloads a public image whole. A cut-off file would decode to garbage or
/// not at all, so anything over the transport's byte cap is an error.
pub fn fetch_public_image<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    raw_url: &str,
) -> Result<Vec<u8>, PublicFetchError> {
    let mut url = normalize_http_url(raw_url).ok_or_else(|| PublicFetchError::Blocked {
        url: raw_url.trim().to_owned(),
    })?;
    let mut redirect_count = 0;
    let response = fetch_public_response(transport, resolver, &mut url, &mut redirect_count)?;
    let rejection = if response.truncated {
        Some("image is over the size limit")
    } else if !response
        .content_type
        .to_ascii_lowercase()
        .starts_with("image/")
    {
        Some("response is not an image")
    } else if response.body.is_empty() {
        Some("image is empty")
    } else {
        None
    };
    match rejection {
        Some(detail) => Err(PublicFetchError::Request {
            url: url.to_string(),
            detail: detail.to_owned(),
        }),
        None => Ok(response.body),
    }
}

/// A whole file from a public address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicFile {
    /// The address that served the file, after redirects.
    pub url: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

/// Downloads a public file whole, to send it on. A web page stands for its
/// main picture, so a link to an article or a post gives its image.
pub fn fetch_public_media<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    raw_url: &str,
) -> Result<PublicFile, PublicFetchError> {
    let mut url = normalize_http_url(raw_url).ok_or_else(|| PublicFetchError::Blocked {
        url: raw_url.trim().to_owned(),
    })?;
    let mut redirect_count = 0;
    let mut followed_page = false;
    loop {
        let response = fetch_public_response(transport, resolver, &mut url, &mut redirect_count)?;
        let page = response.content_type.to_ascii_lowercase().contains("html");
        if !followed_page && page {
            let html = String::from_utf8_lossy(&response.body);
            if let Some(image) = PAGE_IMAGE_TAGS
                .iter()
                .filter_map(|tag| extract_meta_content(&html, tag))
                .find_map(|source| normalize_http_url(url.join(source.trim()).ok()?.as_str()))
            {
                next_hop(&url, &mut redirect_count)?;
                url = image;
                followed_page = true;
                continue;
            }
        }
        // A page is never sent, so a cut-off one only needs to be recognized.
        if response.truncated && !page {
            return Err(PublicFetchError::Request {
                url: url.to_string(),
                detail: "file is over the upload limit".to_owned(),
            });
        }
        return Ok(PublicFile {
            url: url.to_string(),
            content_type: response.content_type,
            body: response.body,
        });
    }
}

pub fn fetch_public_url<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    raw_url: &str,
) -> Result<WebFetchContent, PublicFetchError> {
    let mut url = normalize_http_url(raw_url).ok_or_else(|| PublicFetchError::Blocked {
        url: raw_url.trim().to_owned(),
    })?;
    let mut redirect_count = 0;
    loop {
        let response = fetch_public_response(transport, resolver, &mut url, &mut redirect_count)?;
        let decoded = String::from_utf8_lossy(&response.body);
        let is_html = response.content_type.to_ascii_lowercase().contains("html")
            || response
                .body
                .get(..response.body.len().min(400))
                .is_some_and(|prefix| {
                    String::from_utf8_lossy(prefix)
                        .to_ascii_lowercase()
                        .contains("<html")
                });
        let mut has_scripts = false;
        let (title, canonical_url, content) = if is_html {
            let page = parse_html(&decoded);
            // Link cloakers answer with an empty page that shows the real
            // one in an iframe; read that page instead, as a browser would.
            if page.text.chars().count() < IFRAME_WRAPPER_MAX_CHARS
                && let Some(frame) = page
                    .frames
                    .iter()
                    .find_map(|source| normalize_http_url(url.join(source).ok()?.as_str()))
            {
                next_hop(&url, &mut redirect_count)?;
                url = frame;
                continue;
            }
            has_scripts = page.has_scripts;
            (
                page.title,
                extract_meta_content(&decoded, "og:url")
                    .and_then(|value| url.join(&value).ok())
                    .map(|value| value.to_string()),
                page.text,
            )
        } else {
            (
                None,
                None,
                collapse_whitespace(&decode_html_entities(&decoded)),
            )
        };
        let (content, text_truncated) = truncate_chars(&content, FETCH_MAX_CHARS);
        return Ok(WebFetchContent {
            url: url.to_string(),
            status_code: response.status_code,
            content_type: response.content_type,
            title,
            canonical_url,
            content,
            truncated: response.truncated || text_truncated,
            has_scripts,
            rendering: Rendering::Static,
        });
    }
}

/// Counts one more hop, redirect or iframe, toward [`FETCH_MAX_REDIRECTS`].
fn next_hop(url: &Url, redirect_count: &mut usize) -> Result<(), PublicFetchError> {
    if *redirect_count == FETCH_MAX_REDIRECTS {
        return Err(PublicFetchError::Request {
            url: url.to_string(),
            detail: "too many redirects".to_owned(),
        });
    }
    *redirect_count += 1;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TweetContent {
    pub url: String,
    pub author: String,
    pub date: String,
    pub text: String,
    pub quote: Option<QuotedTweet>,
    /// Photos of the tweet, or of the tweet it quotes when it has none.
    pub photos: Vec<String>,
    pub video_count: usize,
    /// The tweet has media this read could not get an address for.
    pub media_unavailable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuotedTweet {
    pub author: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiFetchOutcome {
    Page(WebFetchContent),
    Tweet(TweetContent),
    TweetError { url: String },
}

/// Fetches `raw_url` for the model. Pages that look built by JavaScript, or
/// any scripted page when `render` is set, go through `renderer` too.
pub fn fetch_ai_url<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    renderer: Option<&dyn PageRenderer>,
    raw_url: &str,
    render: bool,
) -> Result<AiFetchOutcome, PublicFetchError> {
    if let Some(canonical_url) = canonical_tweet_url(raw_url) {
        return Ok(fetch_tweet(transport, resolver, raw_url).map_or(
            AiFetchOutcome::TweetError { url: canonical_url },
            AiFetchOutcome::Tweet,
        ));
    }
    // Links without a username still name the tweet by its id.
    if let Some(tweet) = fetch_tweet_api(transport, resolver, raw_url) {
        return Ok(AiFetchOutcome::Tweet(tweet));
    }
    let page = fetch_public_url(transport, resolver, raw_url)?;
    if is_twitter_frontend(raw_url)
        && let Some(canonical_url) = page.canonical_url.as_deref().and_then(canonical_tweet_url)
    {
        return Ok(
            fetch_tweet_oembed(transport, resolver, &canonical_url).map_or(
                AiFetchOutcome::TweetError { url: canonical_url },
                AiFetchOutcome::Tweet,
            ),
        );
    }
    Ok(AiFetchOutcome::Page(match renderer {
        Some(renderer)
            if page.has_scripts
                && (render || page.content.chars().count() < RENDER_BELOW_CHARS) =>
        {
            render_page(page, renderer)
        }
        _ => page,
    }))
}

fn render_page(page: WebFetchContent, renderer: &dyn PageRenderer) -> WebFetchContent {
    let rendered = renderer.render(&page.url).and_then(|html| {
        let parsed = parse_html(&html);
        if parsed.text.is_empty() {
            Err(RenderError::Failed("rendered page has no text".to_owned()))
        } else {
            Ok(parsed)
        }
    });
    match rendered {
        Ok(parsed) => {
            let (content, truncated) = truncate_chars(&parsed.text, FETCH_MAX_CHARS);
            WebFetchContent {
                title: parsed.title.or(page.title),
                content,
                truncated,
                rendering: Rendering::Rendered,
                ..page
            }
        }
        Err(error) => WebFetchContent {
            rendering: Rendering::Failed(error.to_string()),
            ..page
        },
    }
}

fn canonical_tweet_url(raw_url: &str) -> Option<String> {
    let url = normalize_http_url(raw_url)?;
    if !is_twitter_frontend(url.as_str()) {
        return None;
    }
    let segments = url.path_segments()?.collect::<Vec<_>>();
    let (username, status_id) = match segments.as_slice() {
        [username, "status", status_id, ..] => (*username, *status_id),
        _ => return None,
    };
    if username.is_empty()
        || !username
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_')
        || status_id.is_empty()
        || !status_id
            .bytes()
            .all(|character| character.is_ascii_digit())
    {
        return None;
    }
    Some(format!("https://x.com/{username}/status/{status_id}"))
}

fn is_twitter_frontend(raw_url: &str) -> bool {
    normalize_http_url(raw_url)
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| {
            matches!(
                host.trim_start_matches("www."),
                "twitter.com" | "x.com" | "fixupx.com" | "fxtwitter.com" | "xcancel.com"
            )
        })
}

/// The id of the tweet a link on a Twitter frontend points at.
fn tweet_status_id(raw_url: &str) -> Option<String> {
    let url = normalize_http_url(raw_url)?;
    if !is_twitter_frontend(url.as_str()) {
        return None;
    }
    let segments = url.path_segments()?.collect::<Vec<_>>();
    let status_id = match segments.as_slice() {
        ["status", id, ..] | ["i", "web", "status", id, ..] | [_, "status", id, ..] => *id,
        _ => return None,
    };
    (!status_id.is_empty() && status_id.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| status_id.to_owned())
}

/// Whether [`fetch_tweet`] can read this link.
#[must_use]
pub fn is_tweet_link(raw_url: &str) -> bool {
    tweet_status_id(raw_url).is_some()
}

/// Reads a tweet from FxTwitter, which also gives its photos. oEmbed only
/// covers the text, so it is the fallback for when FxTwitter is down.
pub fn fetch_tweet<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    raw_url: &str,
) -> Option<TweetContent> {
    fetch_tweet_api(transport, resolver, raw_url).or_else(|| {
        let canonical_url = canonical_tweet_url(raw_url)?;
        fetch_tweet_oembed(transport, resolver, &canonical_url)
    })
}

fn fetch_tweet_api<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    raw_url: &str,
) -> Option<TweetContent> {
    let status_id = tweet_status_id(raw_url)?;
    let mut endpoint = Url::parse(&format!("{FXTWITTER_API_BASE}/{status_id}")).ok()?;
    let mut redirect_count = 0;
    let response =
        fetch_public_response(transport, resolver, &mut endpoint, &mut redirect_count).ok()?;
    let payload: Value = serde_json::from_slice(&response.body).ok()?;
    let tweet = payload
        .get("tweet")
        .filter(|_| payload.get("code").and_then(Value::as_i64) == Some(200))?;
    let (mut photos, mut video_count) = tweet_media(tweet);
    let quote = tweet.get("quote").filter(|quote| quote.is_object());
    if let Some(quote) = quote.filter(|_| photos.is_empty() && video_count == 0) {
        (photos, video_count) = tweet_media(quote);
    }
    Some(TweetContent {
        url: json_text(tweet, "url")
            .or_else(|| canonical_tweet_url(raw_url))
            .unwrap_or_else(|| format!("https://x.com/i/status/{status_id}")),
        author: tweet_author(tweet),
        date: json_text(tweet, "created_at").unwrap_or_default(),
        text: json_text(tweet, "text").unwrap_or_default(),
        quote: quote.map(|quote| QuotedTweet {
            author: tweet_author(quote),
            text: json_text(quote, "text").unwrap_or_default(),
        }),
        photos,
        video_count,
        media_unavailable: false,
    })
}

fn json_text(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToOwned::to_owned)
}

fn tweet_author(tweet: &Value) -> String {
    tweet
        .get("author")
        .and_then(|author| json_text(author, "name"))
        .unwrap_or_default()
}

/// The tweet's photo addresses and how many of its other media it has.
fn tweet_media(tweet: &Value) -> (Vec<String>, usize) {
    let items = tweet
        .pointer("/media/all")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let is_photo = |item: &&Value| item.get("type").and_then(Value::as_str) == Some("photo");
    let photos = items
        .iter()
        .filter(is_photo)
        .filter_map(|item| json_text(item, "url"))
        .map(|url| bounded_photo_url(&url))
        .collect();
    let others = items.iter().filter(|item| !is_photo(item)).count();
    (photos, others)
}

/// FxTwitter links the original upload, which can pass the download cap. The
/// model only gets a small copy, so the "large" size loses nothing.
fn bounded_photo_url(url: &str) -> String {
    url.replace("name=orig", "name=large")
}

/// Drops the `pic.twitter.com` links oEmbed leaves in the text. They open a
/// login wall, and they are the only sign the tweet has media.
fn strip_media_links(text: &str) -> (String, bool) {
    let is_media_link = |word: &&str| {
        word.strip_prefix("https://")
            .unwrap_or(word)
            .starts_with("pic.twitter.com/")
            || word
                .strip_prefix("https://")
                .unwrap_or(word)
                .starts_with("pic.x.com/")
    };
    if !text.split_whitespace().any(|word| is_media_link(&word)) {
        return (text.to_owned(), false);
    }
    let kept = text
        .split_whitespace()
        .filter(|word| !is_media_link(word))
        .collect::<Vec<_>>()
        .join(" ");
    (kept, true)
}

fn fetch_tweet_oembed<T: WebFetchTransport, R: HostResolver>(
    transport: &T,
    resolver: &R,
    canonical_url: &str,
) -> Option<TweetContent> {
    let mut endpoint = Url::parse("https://publish.twitter.com/oembed").ok()?;
    endpoint
        .query_pairs_mut()
        .append_pair("url", canonical_url)
        .append_pair("omit_script", "true");
    let response = fetch_public_url(transport, resolver, endpoint.as_str()).ok()?;
    let payload: Value = serde_json::from_str(&response.content).ok()?;
    let html = payload
        .get("html")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (text, media_unavailable) = strip_media_links(&extract_first_element_text(html, "p"));
    Some(TweetContent {
        url: canonical_url.to_owned(),
        author: payload
            .get("author_name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned(),
        date: extract_tweet_date(html),
        text,
        quote: None,
        photos: Vec::new(),
        video_count: 0,
        media_unavailable,
    })
}

fn extract_first_element_text(html: &str, element: &str) -> String {
    let lowercase = html.to_ascii_lowercase();
    let Some(start) = lowercase.find(&format!("<{element}")) else {
        return String::new();
    };
    let Some(content_start) = lowercase[start..].find('>') else {
        return String::new();
    };
    let content_start = start + content_start + 1;
    let Some(relative_end) = lowercase[content_start..].find(&format!("</{element}>")) else {
        return String::new();
    };
    extract_text_from_html(&html[content_start..content_start + relative_end]).1
}

fn extract_tweet_date(html: &str) -> String {
    let mut remaining = html;
    while let Some(start) = remaining.find('>') {
        remaining = &remaining[start + 1..];
        let Some(end) = remaining.find('<') else {
            break;
        };
        let candidate = collapse_whitespace(&decode_html_entities(&remaining[..end]));
        if candidate.contains(',')
            && candidate
                .chars()
                .any(|character| character.is_ascii_digit())
            && candidate.split_whitespace().count() == 3
        {
            return candidate;
        }
        remaining = &remaining[end..];
    }
    String::new()
}

fn extract_meta_content(html: &str, requested_key: &str) -> Option<String> {
    for tag in html
        .split('<')
        .filter_map(|part| part.split_once('>').map(|(tag, _)| tag))
    {
        let tag = tag.trim();
        if !tag
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("meta"))
        {
            continue;
        }
        let attributes = parse_attributes(tag.get(4..).unwrap_or_default());
        let key = attributes
            .iter()
            .find(|(name, _)| name == "property" || name == "name")
            .map(|(_, value)| value.to_ascii_lowercase());
        if key.as_deref() == Some(requested_key) {
            return attributes
                .iter()
                .find(|(name, _)| name == "content")
                .map(|(_, value)| decode_html_entities(value));
        }
    }
    None
}

fn parse_attributes(input: &str) -> Vec<(String, String)> {
    let mut attributes = Vec::new();
    let mut remaining = input.trim();
    while !remaining.is_empty() {
        remaining = remaining.trim_start();
        let name_end = remaining
            .find(|character: char| character.is_whitespace() || character == '=')
            .unwrap_or(remaining.len());
        let name = remaining[..name_end].trim_matches('/').to_ascii_lowercase();
        remaining = &remaining[name_end..];
        remaining = remaining.trim_start();
        if !remaining.starts_with('=') {
            if !name.is_empty() {
                attributes.push((name, String::new()));
            }
            continue;
        }
        remaining = remaining[1..].trim_start();
        let (value, rest) = if let Some(quote @ ('\'' | '"')) = remaining.chars().next() {
            let after_quote = &remaining[quote.len_utf8()..];
            let end = after_quote.find(quote).unwrap_or(after_quote.len());
            (
                &after_quote[..end],
                after_quote.get(end + 1..).unwrap_or_default(),
            )
        } else {
            let end = remaining
                .find(char::is_whitespace)
                .unwrap_or(remaining.len());
            (&remaining[..end], &remaining[end..])
        };
        if !name.is_empty() {
            attributes.push((name, value.to_owned()));
        }
        remaining = rest;
    }
    attributes
}

pub fn normalize_http_url(raw_url: &str) -> Option<Url> {
    let candidate = raw_url.trim();
    if candidate.is_empty() {
        return None;
    }
    let candidate = if candidate.contains("://") {
        candidate.to_owned()
    } else {
        format!("https://{candidate}")
    };
    let mut url = Url::parse(&candidate).ok()?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str()?.chars().any(char::is_whitespace)
    {
        return None;
    }
    url.set_fragment(None);
    Some(url)
}

/// Whether `raw_url` is an http(s) URL whose host is a public address, the
/// same check [`fetch_public_url`] applies before every hop.
#[must_use]
pub fn is_public_http_url<R: HostResolver>(raw_url: &str, resolver: &R) -> bool {
    normalize_http_url(raw_url).is_some_and(|url| ensure_public(&url, resolver).is_ok())
}

/// Every address `url`'s host resolves to, or `None` when the host is local,
/// does not resolve, or has an address that is not public. Callers connect to
/// exactly these addresses, so a second DNS answer cannot swap in a private
/// one.
pub(crate) fn public_addresses<R: HostResolver>(url: &Url, resolver: &R) -> Option<Vec<IpAddr>> {
    let addresses = match url.host()? {
        Host::Ipv4(address) => vec![IpAddr::V4(address)],
        Host::Ipv6(address) => vec![IpAddr::V6(address)],
        Host::Domain(hostname) if is_local_name(hostname) => return None,
        Host::Domain(hostname) => resolver
            .addresses(hostname, url.port_or_known_default()?)
            .ok()?,
    };
    (!addresses.is_empty() && addresses.iter().all(|address| is_public_ip(*address)))
        .then_some(addresses)
}

fn is_local_name(hostname: &str) -> bool {
    hostname.eq_ignore_ascii_case("localhost")
        || hostname.to_ascii_lowercase().ends_with(".localhost")
}

fn ensure_public<R: HostResolver>(url: &Url, resolver: &R) -> Result<(), PublicFetchError> {
    let hostname = url.host_str().unwrap_or_default();
    if is_local_name(hostname) {
        return Err(PublicFetchError::Blocked {
            url: url.to_string(),
        });
    }
    let literal_address = match url.host() {
        Some(Host::Ipv4(address)) => Some(IpAddr::V4(address)),
        Some(Host::Ipv6(address)) => Some(IpAddr::V6(address)),
        _ => None,
    };
    if let Some(address) = literal_address {
        if !is_public_ip(address) {
            return Err(PublicFetchError::Blocked {
                url: url.to_string(),
            });
        }
        return Ok(());
    }
    let port = url.port_or_known_default().unwrap_or(443);
    let addresses =
        resolver
            .addresses(hostname, port)
            .map_err(|detail| PublicFetchError::Unresolved {
                url: url.to_string(),
                detail,
            })?;
    if addresses.into_iter().any(|address| !is_public_ip(address)) {
        return Err(PublicFetchError::Blocked {
            url: url.to_string(),
        });
    }
    Ok(())
}

pub(crate) fn is_public_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            let [a, b, c, d] = address.octets();
            !(a == 0
                || a == 10
                || a == 127
                || (a == 100 && (64..=127).contains(&b))
                || (a == 169 && b == 254)
                || (a == 172 && (16..=31).contains(&b))
                || (a == 192 && b == 0 && c == 0)
                || (a == 192 && b == 0 && c == 2)
                || (a == 192 && b == 168)
                || (a == 198 && (b == 18 || b == 19))
                || (a == 198 && b == 51 && c == 100)
                || (a == 203 && b == 0 && c == 113)
                || a >= 224
                || (a == 255 && b == 255 && c == 255 && d == 255))
        }
        IpAddr::V6(address) => {
            let segments = address.segments();
            !(address.is_unspecified()
                || address.is_loopback()
                || address.is_multicast()
                || (segments[0] & 0xfe00) == 0xfc00
                || (segments[0] & 0xffc0) == 0xfe80
                || (segments[0] == 0x2001 && segments[1] == 0x0db8)
                // NAT64 (64:ff9b::/96, and the local-use 64:ff9b:1::/48) and
                // 6to4 (2002::/16) reach the IPv4 address inside them.
                || (segments[0] == 0x64
                    && segments[1] == 0xff9b
                    && (segments[2] != 0 || !is_public_ip(embedded_ipv4(segments[6], segments[7]))))
                || (segments[0] == 0x2002 && !is_public_ip(embedded_ipv4(segments[1], segments[2])))
                || address
                    .to_ipv4_mapped()
                    .is_some_and(|mapped| !is_public_ip(IpAddr::V4(mapped))))
        }
    }
}

fn embedded_ipv4(high: u16, low: u16) -> IpAddr {
    IpAddr::V4(Ipv4Addr::from((u32::from(high) << 16) | u32::from(low)))
}

pub fn extract_text_from_html(html: &str) -> (Option<String>, String) {
    let page = parse_html(html);
    (page.title, page.text)
}

struct ParsedHtml {
    title: Option<String>,
    text: String,
    /// `src` of every iframe outside script, style and noscript, in order.
    frames: Vec<String>,
    has_scripts: bool,
}

fn parse_html(html: &str) -> ParsedHtml {
    let mut parser = VisibleTextParser::default();
    parser.feed(html);
    parser.finish()
}

#[derive(Default)]
struct VisibleTextParser {
    lines: Vec<String>,
    current: String,
    title: String,
    in_title: bool,
    /// Set once the first title closes. Later ones, such as icon tooltips in
    /// inline SVGs, are neither the page title nor visible text.
    title_closed: bool,
    frames: Vec<String>,
    has_scripts: bool,
}

impl VisibleTextParser {
    fn feed(&mut self, html: &str) {
        let mut remaining = html;
        while let Some(start) = remaining.find('<') {
            self.text(&remaining[..start]);
            remaining = &remaining[start..];
            if remaining.starts_with("<!--") {
                if let Some(end) = remaining.find("-->") {
                    remaining = &remaining[end + 3..];
                    continue;
                }
                return;
            }
            let Some(end) = tag_end(remaining) else {
                self.text(remaining);
                return;
            };
            let raw_text = self.tag(&remaining[1..end]);
            remaining = &remaining[end + 1..];
            if let Some(name) = raw_text {
                remaining = skip_raw_text(remaining, name);
            }
        }
        self.text(remaining);
    }

    /// Handles one tag and returns the element name when its body is raw text
    /// to skip.
    fn tag(&mut self, raw: &str) -> Option<&'static str> {
        let raw = raw.trim();
        let closing = raw.starts_with('/');
        let name = raw
            .trim_start_matches('/')
            .split(|character: char| character.is_whitespace() || character == '/')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if let Some(raw_text) = ["script", "style", "noscript"]
            .into_iter()
            .find(|raw_text| *raw_text == name)
        {
            self.has_scripts |= raw_text == "script" && !closing;
            return (!closing).then_some(raw_text);
        }
        if name == "title" {
            self.in_title = !closing;
            self.title_closed |= closing;
            return None;
        }
        if name == "iframe"
            && !closing
            && let Some((_, source)) = parse_attributes(&raw[name.len()..])
                .into_iter()
                .find(|(attribute, _)| attribute == "src")
        {
            self.frames.push(decode_html_entities(&source));
        }
        if is_block_tag(&name) {
            self.flush();
        }
        None
    }

    fn text(&mut self, raw: &str) {
        let decoded = decode_html_entities(raw);
        let cleaned = collapse_whitespace(&decoded);
        if cleaned.is_empty() {
            return;
        }
        if self.in_title {
            if !self.title_closed {
                if !self.title.is_empty() {
                    self.title.push(' ');
                }
                self.title.push_str(&cleaned);
            }
            return;
        }
        if !self.current.is_empty() {
            self.current.push(' ');
        }
        self.current.push_str(&cleaned);
    }

    fn flush(&mut self) {
        if !self.current.is_empty() {
            self.lines.push(std::mem::take(&mut self.current));
        }
    }

    fn finish(mut self) -> ParsedHtml {
        self.flush();
        ParsedHtml {
            title: (!self.title.is_empty()).then_some(self.title),
            text: self.lines.join("\n"),
            frames: self.frames,
            has_scripts: self.has_scripts,
        }
    }
}

/// Finds the `>` that ends the tag at the start of `html`, skipping quoted
/// attribute values, which may contain `>` themselves.
fn tag_end(html: &str) -> Option<usize> {
    let bytes = html.as_bytes();
    let mut cursor = 1;
    while let Some(&byte) = bytes.get(cursor) {
        match byte {
            b'>' => return Some(cursor),
            b'"' | b'\'' if bytes[..cursor].trim_ascii_end().ends_with(b"=") => {
                match html[cursor + 1..].find(char::from(byte)) {
                    Some(offset) => cursor += offset + 2,
                    // An unclosed quote is broken markup; end at the next `>`.
                    None => return html[cursor..].find('>').map(|offset| cursor + offset),
                }
            }
            _ => cursor += 1,
        }
    }
    None
}

/// Skips a script, style or noscript body up to its closing tag, the way
/// browsers do. The body is raw text, so markup inside it, such as
/// `document.write('<script src=...>')`, opens nothing.
fn skip_raw_text<'a>(html: &'a str, name: &str) -> &'a str {
    let bytes = html.as_bytes();
    let mut cursor = 0;
    while let Some(offset) = html[cursor..].find("</") {
        let start = cursor + offset;
        let name_end = start + 2 + name.len();
        let closes = bytes
            .get(start + 2..name_end)
            .is_some_and(|candidate| candidate.eq_ignore_ascii_case(name.as_bytes()))
            && bytes
                .get(name_end)
                .is_none_or(|next| next.is_ascii_whitespace() || matches!(next, b'/' | b'>'));
        if closes {
            return html[name_end..]
                .find('>')
                .map_or("", |end| &html[name_end + end + 1..]);
        }
        cursor = start + 2;
    }
    ""
}

fn is_block_tag(name: &str) -> bool {
    matches!(
        name,
        "p" | "div"
            | "section"
            | "article"
            | "header"
            | "footer"
            | "li"
            | "br"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
    )
}

fn collapse_whitespace(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    let mut cursor = 0;
    while let Some(character) = value[cursor..].chars().next() {
        if character == '&'
            && let Some(relative_end) = value[cursor + 1..].find(';')
            && relative_end <= 12
        {
            let end = cursor + 1 + relative_end;
            let entity = &value[cursor + 1..end];
            if let Some(decoded) = decode_entity(entity) {
                output.push(decoded);
                cursor = end + 1;
                continue;
            }
        }
        output.push(character);
        cursor += character.len_utf8();
    }
    output
}

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        value if value.starts_with("#x") || value.starts_with("#X") => {
            char::from_u32(u32::from_str_radix(&value[2..], 16).ok()?)
        }
        value if value.starts_with('#') => char::from_u32(value[1..].parse().ok()?),
        _ => None,
    }
}

fn truncate_chars(value: &str, limit: usize) -> (String, bool) {
    let mut characters = value.chars();
    let truncated = characters.clone().nth(limit).is_some();
    let output = characters.by_ref().take(limit).collect::<String>();
    (output.trim_end().to_owned(), truncated)
}

#[cfg(test)]
mod tests {
    type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

    use std::cell::RefCell;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, Ipv6Addr, TcpListener};
    use std::thread;

    use super::*;

    struct Resolver(Vec<IpAddr>);

    impl HostResolver for Resolver {
        fn addresses(&self, _hostname: &str, _port: u16) -> Result<Vec<IpAddr>, String> {
            Ok(self.0.clone())
        }
    }

    struct Transport {
        responses: RefCell<Vec<Result<WebFetchResponse, WebFetchTransportError>>>,
        urls: RefCell<Vec<String>>,
    }

    impl WebFetchTransport for Transport {
        fn get(&self, url: &str) -> Result<WebFetchResponse, WebFetchTransportError> {
            self.urls.borrow_mut().push(url.to_owned());
            self.responses.borrow_mut().remove(0)
        }
    }

    fn response(status_code: u16, body: &str) -> WebFetchResponse {
        WebFetchResponse {
            status_code,
            content_type: "text/html; charset=utf-8".to_owned(),
            location: None,
            body: body.as_bytes().to_vec(),
            truncated: false,
        }
    }

    fn json_response(body: &str) -> WebFetchResponse {
        WebFetchResponse {
            status_code: 200,
            content_type: "application/json".to_owned(),
            location: None,
            body: body.as_bytes().to_vec(),
            truncated: false,
        }
    }

    #[test]
    fn normalizes_urls_and_rejects_local_or_non_http_targets_before_io() {
        assert_eq!(
            normalize_http_url(" example.com/path#fragment ")
                .map(|url| url.to_string())
                .as_deref(),
            Some("https://example.com/path")
        );
        for url in [
            "file:///etc/passwd",
            "http://127.0.0.1/secret",
            "http://[::1]/secret",
            "http://localhost/secret",
        ] {
            let transport = Transport {
                responses: RefCell::new(Vec::new()),
                urls: RefCell::new(Vec::new()),
            };
            assert!(matches!(
                fetch_public_url(&transport, &Resolver(Vec::new()), url),
                Err(PublicFetchError::Blocked { .. })
            ));
            assert!(transport.urls.borrow().is_empty());
        }
    }

    #[test]
    fn a_host_that_does_not_resolve_is_reported_as_unresolved_without_a_request() {
        struct FilteredDns;
        impl HostResolver for FilteredDns {
            fn addresses(&self, _hostname: &str, _port: u16) -> Result<Vec<IpAddr>, String> {
                Err("failed to lookup address information".to_owned())
            }
        }

        let transport = Transport {
            responses: RefCell::new(Vec::new()),
            urls: RefCell::new(Vec::new()),
        };
        let error = fetch_public_url(&transport, &FilteredDns, "https://new-site.test/page");
        assert!(matches!(
            &error,
            Err(PublicFetchError::Unresolved { url, detail })
                if url == "https://new-site.test/page"
                    && detail == "failed to lookup address information"
        ));
        assert!(transport.urls.borrow().is_empty());
        assert!(!is_public_http_url("https://new-site.test/", &FilteredDns));
        let Err(error) = error else { return };
        assert_eq!(error.url(), "https://new-site.test/page");
        assert!(
            error
                .public_message(Locale::En)
                .contains("does not prove the site does not exist")
        );
        assert!(
            error
                .public_message(Locale::Es)
                .contains("no prueba que el sitio no exista")
        );
    }

    #[test]
    fn a_failed_resolution_provides_no_addresses_for_the_browser_proxy() -> TestResult {
        struct UnavailableDns;
        impl HostResolver for UnavailableDns {
            fn addresses(&self, hostname: &str, port: u16) -> Result<Vec<IpAddr>, String> {
                assert_eq!((hostname, port), ("example.test", 443));
                Err("synthetic DNS failure".to_owned())
            }
        }

        let url = Url::parse("https://example.test/")?;
        assert_eq!(public_addresses(&url, &UnavailableDns), None);
        Ok(())
    }

    #[test]
    fn standalone_tweet_id_survives_a_provider_payload_without_a_url() {
        let transport = Transport {
            responses: RefCell::new(vec![Ok(json_response(
                r#"{"code":200,"tweet":{"text":"A synthetic post"}}"#,
            ))]),
            urls: RefCell::new(Vec::new()),
        };
        let resolver = Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]);
        let result = fetch_tweet(&transport, &resolver, "https://x.com/i/web/status/12345");
        assert_eq!(
            result.map(|tweet| (tweet.url, tweet.text)),
            Some((
                "https://x.com/i/status/12345".to_owned(),
                "A synthetic post".to_owned()
            ))
        );
    }

    #[test]
    fn skips_empty_html_attribute_names_and_keeps_valid_metadata() {
        assert_eq!(
            parse_attributes(
                r#"/ ="ignored" / checked PROPERTY="og:url" content="https://example.test/""#
            ),
            [
                ("checked".to_owned(), String::new()),
                ("property".to_owned(), "og:url".to_owned()),
                ("content".to_owned(), "https://example.test/".to_owned()),
            ]
        );
    }

    #[test]
    fn reqwest_transport_preserves_http_metadata_and_bounds_the_body() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let body = "x".repeat(FETCH_MAX_BYTES + 32);
        let server = thread::spawn(move || -> TestResult {
            let (mut stream, _) = listener.accept()?;
            let mut request = [0_u8; 4_096];
            let _ = stream.read(&mut request);
            let headers = format!(
                "HTTP/1.1 302 Found\r\nContent-Type: text/plain\r\nLocation: /next\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(headers.as_bytes())?;
            stream.write_all(body.as_bytes())?;
            Ok(())
        });
        let transport = ReqwestWebFetchTransport::new()?;
        let response = transport.get(&format!("http://{address}/start"))?;
        assert_eq!(response.status_code, 302);
        assert_eq!(response.content_type, "text/plain");
        assert_eq!(response.location.as_deref(), Some("/next"));
        assert_eq!(response.body.len(), FETCH_MAX_BYTES);
        assert!(response.truncated);
        assert!(matches!(server.join(), Ok(Ok(()))));
        Ok(())
    }

    #[test]
    fn rejects_dns_private_addresses_and_every_private_redirect_target() {
        let transport = Transport {
            responses: RefCell::new(Vec::new()),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))]),
                "https://internal.example.test"
            ),
            Err(PublicFetchError::Blocked { .. })
        ));

        let mut redirect = response(302, "");
        redirect.location = Some("http://169.254.169.254/latest/meta-data".to_owned());
        let transport = Transport {
            responses: RefCell::new(vec![Ok(redirect)]),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
                "https://example.com/start"
            ),
            Err(PublicFetchError::Blocked { .. })
        ));
        assert_eq!(transport.urls.borrow().len(), 1);
    }

    #[test]
    fn follows_relative_public_redirects_and_extracts_visible_html() {
        let mut redirect = response(301, "");
        redirect.location = Some("/final".to_owned());
        let html = r#"<html><head><title> Example &amp; Title </title><style>.x{}</style><script>bad()</script></head><body><main><h1>Hola</h1><p>Este es el contenido&nbsp;principal.</p></main></body></html>"#;
        let transport = Transport {
            responses: RefCell::new(vec![Ok(redirect), Ok(response(200, html))]),
            urls: RefCell::new(Vec::new()),
        };
        let result = fetch_public_url(
            &transport,
            &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
            "https://example.com/start",
        )
        .ok();
        assert_eq!(
            result.as_ref().and_then(|value| value.title.as_deref()),
            Some("Example & Title")
        );
        assert_eq!(
            result.as_ref().map(|value| value.content.as_str()),
            Some("Hola\nEste es el contenido principal.")
        );
        assert_eq!(
            *transport.urls.borrow(),
            ["https://example.com/start", "https://example.com/final"]
        );
    }

    #[test]
    fn near_empty_wrapper_pages_are_read_through_their_iframe() -> TestResult {
        let wrapper = concat!(
            "<html><head><title>Short link</title></head><body>",
            "<noscript><iframe src=\"https://ads.example.net/\"></iframe></noscript>",
            "<iframe src=\"about:blank\"></iframe>",
            "<IFRAME class=\"w-full\" SRC=\"/real?a=1&amp;b=2\"></IFRAME>",
            "</body></html>"
        );
        let transport = Transport {
            responses: RefCell::new(vec![
                Ok(response(200, wrapper)),
                Ok(response(
                    200,
                    "<title>Tracker</title><p>Drained 5 coins</p>",
                )),
            ]),
            urls: RefCell::new(Vec::new()),
        };
        let resolver = Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]);
        let page = fetch_public_url(&transport, &resolver, "https://short.example/link")?;
        assert_eq!(
            *transport.urls.borrow(),
            [
                "https://short.example/link",
                "https://short.example/real?a=1&b=2"
            ]
        );
        assert_eq!(page.url, "https://short.example/real?a=1&b=2");
        assert_eq!(page.title.as_deref(), Some("Tracker"));
        assert_eq!(page.content, "Drained 5 coins");

        let article = format!(
            "<p>{}</p><iframe src=\"https://video.example/embed\"></iframe>",
            "Real article text. ".repeat(20)
        );
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(200, &article))]),
            urls: RefCell::new(Vec::new()),
        };
        let page = fetch_public_url(&transport, &resolver, "https://news.example/story")?;
        assert_eq!(page.url, "https://news.example/story");
        assert_eq!(transport.urls.borrow().len(), 1);

        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(
                200,
                "<iframe src=\"http://169.254.169.254/latest\"></iframe>",
            ))]),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
                "https://short.example/link",
            ),
            Err(PublicFetchError::Blocked { .. })
        ));

        let framed = || Ok(response(200, "<iframe src=\"/again\"></iframe>"));
        let transport = Transport {
            responses: RefCell::new((0..=FETCH_MAX_REDIRECTS).map(|_| framed()).collect()),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
                "https://short.example/link",
            ),
            Err(PublicFetchError::Request { detail, .. }) if detail == "too many redirects"
        ));
        Ok(())
    }

    struct Renderer {
        result: Result<String, RenderError>,
        urls: RefCell<Vec<String>>,
    }

    impl Renderer {
        fn new(result: Result<&str, RenderError>) -> Self {
            Self {
                result: result.map(ToOwned::to_owned),
                urls: RefCell::new(Vec::new()),
            }
        }
    }

    impl PageRenderer for Renderer {
        fn render(&self, url: &str) -> Result<String, RenderError> {
            self.urls.borrow_mut().push(url.to_owned());
            self.result.clone()
        }
    }

    fn fetch_page(
        body: &str,
        renderer: Option<&dyn PageRenderer>,
        render: bool,
    ) -> Option<WebFetchContent> {
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(200, body))]),
            urls: RefCell::new(Vec::new()),
        };
        fetch_ai_url(
            &transport,
            &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
            renderer,
            "https://app.example/",
            render,
        )
        .ok()
        .and_then(page_of)
    }

    fn page_of(outcome: AiFetchOutcome) -> Option<WebFetchContent> {
        match outcome {
            AiFetchOutcome::Page(page) => Some(page),
            _ => None,
        }
    }

    #[test]
    fn script_built_pages_are_rendered_and_fall_back_to_their_static_text() -> TestResult {
        let shell = "<title>App</title><p>Live trace loading</p><script src=\"/app.js\"></script>";
        let renderer = Renderer::new(Ok("<title>Live</title><p>Drained 5 coins</p>"));
        let page = fetch_page(shell, Some(&renderer), false).ok_or("page")?;
        assert_eq!(page.title.as_deref(), Some("Live"));
        assert_eq!(page.content, "Drained 5 coins");
        assert_eq!(page.rendering, Rendering::Rendered);
        assert_eq!(*renderer.urls.borrow(), ["https://app.example/"]);

        let renderer = Renderer::new(Ok(&format!("<p>{}</p>", "a".repeat(FETCH_MAX_CHARS + 1))));
        let page = fetch_page(shell, Some(&renderer), false).ok_or("page")?;
        assert_eq!(page.title.as_deref(), Some("App"));
        assert!(page.truncated);

        let long = format!(
            "<script></script><p>{}</p>",
            "word ".repeat(RENDER_BELOW_CHARS)
        );
        let renderer = Renderer::new(Ok("<p>rendered</p>"));
        let page = fetch_page(&long, Some(&renderer), false).ok_or("page")?;
        assert_eq!(page.rendering, Rendering::Static);
        assert!(renderer.urls.borrow().is_empty());
        let page = fetch_page(&long, Some(&renderer), true).ok_or("page")?;
        assert_eq!(page.content, "rendered");

        let page = fetch_page("<p>No scripts</p>", Some(&renderer), true).ok_or("page")?;
        assert_eq!(page.rendering, Rendering::Static);
        assert_eq!(renderer.urls.borrow().len(), 1);
        let page = fetch_page(shell, None, true).ok_or("page")?;
        assert_eq!(page.rendering, Rendering::Static);
        let tweet = AiFetchOutcome::TweetError {
            url: "https://x.com/user/status/1".to_owned(),
        };
        assert_eq!(page_of(tweet), None);

        for (result, reason) in [
            (
                Err(RenderError::Failed("exit status: 124".to_owned())),
                "browser failed: exit status: 124",
            ),
            (
                Ok("<script>x()</script>"),
                "browser failed: rendered page has no text",
            ),
        ] {
            let page = fetch_page(shell, Some(&Renderer::new(result)), false).ok_or("page")?;
            assert_eq!(page.content, "Live trace loading");
            assert_eq!(page.rendering, Rendering::Failed(reason.to_owned()));
        }
        Ok(())
    }

    #[test]
    fn bounds_unicode_text_and_preserves_transport_diagnostics_in_errors() -> TestResult {
        let body = format!(
            "<html><body><p>{}</p></body></html>",
            "á".repeat(FETCH_MAX_CHARS + 10)
        );
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(200, &body))]),
            urls: RefCell::new(Vec::new()),
        };
        let result = fetch_public_url(
            &transport,
            &Resolver(vec![IpAddr::V6(Ipv6Addr::new(
                0x2606, 0x2800, 0x220, 1, 0, 0, 0, 1,
            ))]),
            "https://example.com",
        )
        .ok();
        assert_eq!(
            result.as_ref().map(|value| value.content.chars().count()),
            Some(FETCH_MAX_CHARS)
        );
        assert_eq!(result.as_ref().map(|value| value.truncated), Some(true));

        let transport = Transport {
            responses: RefCell::new(vec![Err(WebFetchTransportError::Timeout)]),
            urls: RefCell::new(Vec::new()),
        };
        let result = fetch_public_url(
            &transport,
            &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
            "https://example.com",
        );
        let error = result.err().ok_or("unexpected missing value")?;
        assert_eq!(
            error.public_message(Locale::Es),
            "no se pudo obtener la URL"
        );
        assert_eq!(error.public_message(Locale::En), "could not fetch the URL");
        assert!(error.to_string().contains("no se pudo"));
        assert!(
            matches!(error, PublicFetchError::Request { detail, .. } if detail.contains("timed out"))
        );
        Ok(())
    }

    #[test]
    fn private_ip_classification_covers_special_ipv4_and_ipv6_ranges() {
        for address in [
            IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1)),
            IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V6(Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 1)),
            IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1)),
        ] {
            assert!(!is_public_ip(address), "{address}");
        }
        assert!(is_public_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
    }

    #[test]
    fn redirect_http_and_plain_text_boundaries_return_typed_results() -> TestResult {
        let public = Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]);

        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(302, ""))]),
            urls: RefCell::new(Vec::new()),
        };
        let error = fetch_public_url(&transport, &public, "https://example.com")
            .err()
            .ok_or("unexpected missing value")?;
        assert!(error.to_string().contains("no se pudo"));

        let mut invalid_redirect = response(302, "");
        invalid_redirect.location = Some("file:///synthetic".to_owned());
        let transport = Transport {
            responses: RefCell::new(vec![Ok(invalid_redirect)]),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(&transport, &public, "https://example.com"),
            Err(PublicFetchError::Blocked { .. })
        ));

        let mut redirects = Vec::new();
        for index in 0..=FETCH_MAX_REDIRECTS {
            let mut redirect = response(302, "");
            redirect.location = Some(format!("/next-{index}"));
            redirects.push(Ok(redirect));
        }
        let transport = Transport {
            responses: RefCell::new(redirects),
            urls: RefCell::new(Vec::new()),
        };
        let error = fetch_public_url(&transport, &public, "https://example.com")
            .err()
            .ok_or("unexpected missing value")?;
        assert_eq!(error.url(), "https://example.com/next-4");

        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(418, "synthetic failure"))]),
            urls: RefCell::new(Vec::new()),
        };
        let error = fetch_public_url(&transport, &public, "https://example.com")
            .err()
            .ok_or("unexpected missing value")?;
        assert!(matches!(error, PublicFetchError::Request { detail, .. } if detail == "HTTP 418"));

        let mut plain = response(200, "one&nbsp; two");
        plain.content_type = "text/plain".to_owned();
        let transport = Transport {
            responses: RefCell::new(vec![Ok(plain)]),
            urls: RefCell::new(Vec::new()),
        };
        let page = fetch_public_url(&transport, &public, "https://example.com")?;
        assert_eq!(page.content, "one two");
        assert_eq!(page.title, None);
        Ok(())
    }

    #[test]
    fn markup_inside_scripts_does_not_hide_the_rest_of_the_page() {
        let html = concat!(
            "<script>if(!window.fetch){document.write('<script src=\"polyfill.js\"><\\/script>')}</script>",
            "<SCRIPT type=\"module\">for (i = 0; i<n; i++) x('</scriptx>')</SCRIPT >",
            "<style>p > a { color: red }</style>",
            "<noscript><iframe src=\"tracker\"></iframe></noscript>",
            "<script src=\"self-closing.js\" /></script>",
            "<article><p>Article body</p></article>"
        );
        let (_, text) = extract_text_from_html(html);
        assert_eq!(text, "Article body");

        let (_, text) = extract_text_from_html("<p>before</p><script>never closed <p>hidden</p>");
        assert_eq!(text, "before");
        let (_, text) = extract_text_from_html("<p>kept</p></script><p>still kept</p>");
        assert_eq!(text, "kept\nstill kept");
        let (_, text) = extract_text_from_html("<style>a{}</style");
        assert_eq!(text, "");
        let (_, text) = extract_text_from_html(
            "<nav data-settings='{\"icon\":\"<i>\"}' title = \"a > b\">menu</nav><p alt='x>y>Broken</p>",
        );
        assert_eq!(text, "menu\ny>Broken");
    }

    #[test]
    fn html_parser_handles_unclosed_markup_and_all_supported_entities() {
        let (title, text) = extract_text_from_html(
            "<title>one <b>two</title><p>a&amp;b &#65; &#x42; &unknown;</p><!-- open",
        );
        assert_eq!(title.as_deref(), Some("one two"));
        assert_eq!(text, "a&b A B &unknown;");

        let (_, text) = extract_text_from_html("before <broken");
        assert_eq!(text, "before <broken");
        let (_, text) = extract_text_from_html("<p>one<br>two</p>");
        assert_eq!(text, "one\ntwo");

        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::new(0, 1, 2, 3))));
        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::new(172, 16, 0, 1))));
        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 1))));
        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::new(224, 0, 0, 1))));
        assert!(!is_public_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED)));
        assert!(!is_public_ip(IpAddr::V6(Ipv6Addr::new(
            0xfe80, 0, 0, 0, 0, 0, 0, 1,
        ))));
    }

    #[test]
    fn fetches_direct_tweets_through_oembed_and_preserves_author_date_and_text() {
        let payload = serde_json::json!({
            "author_name": "Example User",
            "html": "<blockquote><p>This is an example &amp; safe status.</p><a href='https://x.com/user/status/123'>Jan 1, 2020</a></blockquote>"
        })
        .to_string();
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(503, "")), Ok(json_response(&payload))]),
            urls: RefCell::new(Vec::new()),
        };
        let result = fetch_ai_url(
            &transport,
            &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
            None,
            "https://twitter.com/user/status/123",
            false,
        );
        assert_eq!(
            result,
            Ok(AiFetchOutcome::Tweet(TweetContent {
                url: "https://x.com/user/status/123".to_owned(),
                author: "Example User".to_owned(),
                date: "Jan 1, 2020".to_owned(),
                text: "This is an example & safe status.".to_owned(),
                quote: None,
                photos: Vec::new(),
                video_count: 0,
                media_unavailable: false,
            }))
        );
        assert_eq!(
            transport.urls.borrow()[0],
            "https://api.fxtwitter.com/status/123"
        );
        assert!(transport.urls.borrow()[1].starts_with("https://publish.twitter.com/oembed?"));
    }

    fn synthetic_tweet_payload() -> String {
        serde_json::json!({
            "code": 200,
            "message": "OK",
            "tweet": {
                "url": "https://x.com/example_user/status/42",
                "text": "A synthetic status.",
                "created_at": "Thu Nov 05 16:38:53 +0000 2026",
                "author": {"name": "Example User", "screen_name": "example_user"},
                "media": {"all": [
                    {"type": "photo", "url": "https://pbs.twimg.com/media/one.jpg?name=orig"},
                    {"type": "video", "url": "https://video.twimg.com/one.mp4"},
                    {"type": "photo", "url": "https://pbs.twimg.com/media/two.jpg?name=orig"}
                ]}
            }
        })
        .to_string()
    }

    fn public_resolver() -> Resolver {
        Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))])
    }

    fn scripted(responses: Vec<Result<WebFetchResponse, WebFetchTransportError>>) -> Transport {
        Transport {
            responses: RefCell::new(responses),
            urls: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn tweets_come_from_fxtwitter_with_their_photos_at_a_bounded_size() {
        let transport = scripted(vec![Ok(json_response(&synthetic_tweet_payload()))]);
        assert_eq!(
            fetch_tweet(
                &transport,
                &public_resolver(),
                "https://fixupx.com/example_user/status/42?s=20"
            ),
            Some(TweetContent {
                url: "https://x.com/example_user/status/42".to_owned(),
                author: "Example User".to_owned(),
                date: "Thu Nov 05 16:38:53 +0000 2026".to_owned(),
                text: "A synthetic status.".to_owned(),
                quote: None,
                photos: vec![
                    "https://pbs.twimg.com/media/one.jpg?name=large".to_owned(),
                    "https://pbs.twimg.com/media/two.jpg?name=large".to_owned(),
                ],
                video_count: 1,
                media_unavailable: false,
            })
        );
        assert_eq!(
            *transport.urls.borrow(),
            vec!["https://api.fxtwitter.com/status/42".to_owned()]
        );
    }

    #[test]
    fn a_quote_tweet_borrows_the_photo_of_the_tweet_it_quotes() {
        let payload = |own_media: Value| {
            serde_json::json!({
                "code": 200,
                "tweet": {
                    "text": "Look at this.",
                    "author": {"name": "Quoter"},
                    "media": own_media,
                    "quote": {
                        "text": "The original.",
                        "author": {"name": "Original"},
                        "media": {"all": [
                            {"type": "photo", "url": "https://pbs.twimg.com/media/q.jpg"}
                        ]}
                    }
                }
            })
            .to_string()
        };
        let read = |body: String| {
            fetch_tweet(
                &scripted(vec![Ok(json_response(&body))]),
                &public_resolver(),
                "https://x.com/quoter/status/7",
            )
        };
        let borrowed = read(payload(Value::Null));
        assert_eq!(
            borrowed.as_ref().map(|tweet| tweet.photos.clone()),
            Some(vec!["https://pbs.twimg.com/media/q.jpg".to_owned()])
        );
        assert_eq!(
            borrowed.and_then(|tweet| tweet.quote),
            Some(QuotedTweet {
                author: "Original".to_owned(),
                text: "The original.".to_owned(),
            })
        );
        // Its own photo wins, even over a video-only quote or a richer one.
        let own = read(payload(serde_json::json!({"all": [
            {"type": "photo", "url": "https://pbs.twimg.com/media/own.jpg"}
        ]})));
        assert_eq!(
            own.map(|tweet| tweet.photos),
            Some(vec!["https://pbs.twimg.com/media/own.jpg".to_owned()])
        );
    }

    #[test]
    fn unusable_fxtwitter_answers_fall_back_to_oembed_and_flag_its_media_link() {
        let oembed = serde_json::json!({
            "author_name": "Example User",
            "html": "<blockquote><p>A status. <a href='https://t.co/a'>pic.twitter.com/abc</a></p><a>Jan 1, 2020</a></blockquote>"
        })
        .to_string();
        for bad_answer in [
            "<html>not json</html>",
            r#"{"code": 404, "message": "NOT_FOUND"}"#,
            r#"{"code": 200}"#,
        ] {
            let transport = scripted(vec![
                Ok(json_response(bad_answer)),
                Ok(json_response(&oembed)),
            ]);
            let tweet = fetch_tweet(
                &transport,
                &public_resolver(),
                "https://x.com/example_user/status/42",
            );
            assert_eq!(
                tweet.as_ref().map(|tweet| tweet.text.as_str()),
                Some("A status.")
            );
            assert_eq!(tweet.map(|tweet| tweet.media_unavailable), Some(true));
        }
        // Without a username, oEmbed has no address to ask for.
        assert_eq!(
            fetch_tweet(
                &scripted(vec![Ok(response(503, ""))]),
                &public_resolver(),
                "https://fixupx.com/status/42"
            ),
            None
        );
    }

    #[test]
    fn plain_tweet_text_is_not_flagged_as_having_media() {
        assert_eq!(
            strip_media_links("read pic.twitter.comet/abc here"),
            ("read pic.twitter.comet/abc here".to_owned(), false)
        );
        assert_eq!(
            strip_media_links("a https://pic.x.com/b c pic.twitter.com/d"),
            ("a c".to_owned(), true)
        );
    }

    #[test]
    fn tweet_links_are_recognized_on_frontends_only() {
        for tweet in [
            "https://x.com/a/status/1",
            "https://www.twitter.com/a/status/1/photo/1",
            "https://fixupx.com/status/1",
            "https://fxtwitter.com/i/web/status/1",
            "https://xcancel.com/a/status/1#m",
        ] {
            assert!(is_tweet_link(tweet), "{tweet}");
        }
        for other in [
            "https://x.com/a",
            "https://x.com/a/status/12a",
            "https://x.com/a/status/",
            "https://x.com/a/b/status/1",
            "https://example.com/a/status/1",
            "not a url",
        ] {
            assert!(!is_tweet_link(other), "{other}");
        }
    }

    fn image_response(body: &[u8], truncated: bool, content_type: &str) -> WebFetchResponse {
        WebFetchResponse {
            status_code: 200,
            content_type: content_type.to_owned(),
            location: None,
            body: body.to_vec(),
            truncated,
        }
    }

    #[test]
    fn public_images_download_whole_or_not_at_all() {
        let get = |response: WebFetchResponse| {
            fetch_public_image(
                &scripted(vec![Ok(response)]),
                &public_resolver(),
                "https://example.com/a.jpg",
            )
        };
        assert_eq!(
            get(image_response(b"pixels", false, "IMAGE/JPEG")),
            Ok(b"pixels".to_vec())
        );
        for (rejected, detail) in [
            (
                image_response(b"pix", true, "image/jpeg"),
                "image is over the size limit",
            ),
            (
                image_response(b"<html>", false, "text/html"),
                "response is not an image",
            ),
            (image_response(b"", false, "image/jpeg"), "image is empty"),
        ] {
            assert_eq!(
                get(rejected),
                Err(PublicFetchError::Request {
                    url: "https://example.com/a.jpg".to_owned(),
                    detail: detail.to_owned(),
                })
            );
        }
    }

    #[test]
    fn media_downloads_follow_a_page_to_its_main_picture_once() {
        let page = |html: &str| image_response(html.as_bytes(), false, "text/html; charset=utf-8");
        let transport = scripted(vec![
            Ok(page(
                r#"<html><head><meta property="og:image" content=" /img/cover.png "><meta name="twitter:image" content="https://other.example/t.png"></head></html>"#,
            )),
            Ok(image_response(b"pixels", false, "image/png")),
        ]);
        assert_eq!(
            fetch_public_media(&transport, &public_resolver(), "example.com/post"),
            Ok(PublicFile {
                url: "https://example.com/img/cover.png".to_owned(),
                content_type: "image/png".to_owned(),
                body: b"pixels".to_vec(),
            })
        );
        assert_eq!(
            transport.urls.borrow().as_slice(),
            [
                "https://example.com/post",
                "https://example.com/img/cover.png"
            ]
        );

        // A picture tag that leads to another page is not followed again,
        // and a page without a usable picture comes back as it is.
        let looping = scripted(vec![
            Ok(page(
                r#"<meta property="og:image" content="https://example.com/b">"#,
            )),
            Ok(page(
                r#"<meta property="og:image" content="https://example.com/c">"#,
            )),
        ]);
        assert_eq!(
            fetch_public_media(&looping, &public_resolver(), "https://example.com/a")
                .map(|file| file.url),
            Ok("https://example.com/b".to_owned())
        );
        let without = scripted(vec![Ok(page(
            r#"<meta property="og:image" content="javascript:alert(1)"><p>text</p>"#,
        ))]);
        assert_eq!(
            fetch_public_media(&without, &public_resolver(), "https://example.com/a")
                .map(|file| file.content_type),
            Ok("text/html; charset=utf-8".to_owned())
        );
    }

    #[test]
    fn media_downloads_are_whole_public_and_web_only() {
        assert_eq!(
            fetch_public_media(
                &scripted(vec![Ok(image_response(b"part", true, "video/mp4"))]),
                &public_resolver(),
                "https://example.com/big.mp4"
            ),
            Err(PublicFetchError::Request {
                url: "https://example.com/big.mp4".to_owned(),
                detail: "file is over the upload limit".to_owned(),
            })
        );
        assert_eq!(
            fetch_public_media(&scripted(Vec::new()), &public_resolver(), "ftp://x/a"),
            Err(PublicFetchError::Blocked {
                url: "ftp://x/a".to_owned(),
            })
        );
        // A long page with no picture comes back cut, to be turned down as a page.
        assert_eq!(
            fetch_public_media(
                &scripted(vec![Ok(image_response(b"<html>", true, "text/html"))]),
                &public_resolver(),
                "https://example.com/long"
            ),
            Ok(PublicFile {
                url: "https://example.com/long".to_owned(),
                content_type: "text/html".to_owned(),
                body: b"<html>".to_vec(),
            })
        );
        let to_private = scripted(vec![Ok(image_response(
            br#"<meta property="og:image" content="http://127.0.0.1/secret.png">"#,
            false,
            "text/html",
        ))]);
        assert_eq!(
            fetch_public_media(&to_private, &public_resolver(), "https://example.com/"),
            Err(PublicFetchError::Blocked {
                url: "http://127.0.0.1/secret.png".to_owned(),
            })
        );
    }

    #[test]
    fn the_media_transport_reads_pages_and_errors_only_up_to_the_page_limit() -> TestResult {
        for status in ["200 OK", "404 Not Found"] {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let address = listener.local_addr()?;
            let content_type = if status.starts_with("200") {
                "text/html"
            } else {
                "video/mp4"
            };
            let length = FETCH_MAX_BYTES + 32;
            let server = thread::spawn(move || -> TestResult {
                let (mut stream, _) = listener.accept()?;
                let mut request = [0_u8; 4_096];
                let _ = stream.read(&mut request);
                let headers = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
                );
                stream.write_all(headers.as_bytes())?;
                // The client stops reading at the limit and may close first.
                let _ = stream.write_all(&vec![b'p'; length]);
                Ok(())
            });
            let response =
                ReqwestWebFetchTransport::for_media()?.get(&format!("http://{address}/page"))?;
            assert_eq!(response.body.len(), FETCH_MAX_BYTES, "{status}");
            assert!(response.truncated);
            assert!(matches!(server.join(), Ok(Ok(()))));
        }
        Ok(())
    }

    #[test]
    fn the_media_transport_reads_past_the_page_limit() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let body = vec![b'v'; FETCH_MAX_BYTES + 32];
        let length = body.len();
        let server = thread::spawn(move || -> TestResult {
            let (mut stream, _) = listener.accept()?;
            let mut request = [0_u8; 4_096];
            let _ = stream.read(&mut request);
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(headers.as_bytes())?;
            stream.write_all(&body)?;
            Ok(())
        });
        let response =
            ReqwestWebFetchTransport::for_media()?.get(&format!("http://{address}/clip"))?;
        assert_eq!(response.body.len(), length);
        assert!(!response.truncated);
        assert!(matches!(server.join(), Ok(Ok(()))));
        Ok(())
    }

    #[test]
    fn id_only_tweet_links_read_straight_from_fxtwitter() {
        let transport = scripted(vec![Ok(json_response(&synthetic_tweet_payload()))]);
        let result = fetch_ai_url(
            &transport,
            &public_resolver(),
            None,
            "https://fixupx.com/status/42",
            false,
        );
        assert!(matches!(
            result,
            Ok(AiFetchOutcome::Tweet(ref tweet)) if tweet.text == "A synthetic status."
        ));
        assert_eq!(transport.urls.borrow().len(), 1);
    }

    #[test]
    fn image_downloads_refuse_addresses_that_are_not_web_urls() {
        assert_eq!(
            fetch_public_image(
                &scripted(Vec::new()),
                &public_resolver(),
                " file:///etc/passwd "
            ),
            Err(PublicFetchError::Blocked {
                url: "file:///etc/passwd".to_owned(),
            })
        );
    }

    #[test]
    fn image_downloads_check_every_redirect_hop_is_public() {
        let hop_to = |location: &str| WebFetchResponse {
            status_code: 302,
            content_type: String::new(),
            location: Some(location.to_owned()),
            body: Vec::new(),
            truncated: false,
        };
        let redirected = scripted(vec![
            Ok(hop_to("https://cdn.example.com/b.jpg")),
            Ok(image_response(b"pixels", false, "image/png")),
        ]);
        assert_eq!(
            fetch_public_image(&redirected, &public_resolver(), "https://example.com/a.jpg"),
            Ok(b"pixels".to_vec())
        );
        assert_eq!(
            fetch_public_image(
                &scripted(vec![Ok(hop_to("http://127.0.0.1/secret.png"))]),
                &public_resolver(),
                "https://example.com/a.jpg"
            ),
            Err(PublicFetchError::Blocked {
                url: "http://127.0.0.1/secret.png".to_owned(),
            })
        );
        let private = Resolver(vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))]);
        assert!(matches!(
            fetch_public_image(&scripted(Vec::new()), &private, "https://example.com/a.jpg"),
            Err(PublicFetchError::Blocked { .. })
        ));
    }

    #[test]
    fn id_only_links_use_the_canonical_tweet_when_oembed_succeeds() {
        let page = r#"<html><head><meta content='https://x.com/example_user/status/456' property='og:url'></head><body>preview</body></html>"#;
        let transport = scripted(vec![
            Ok(response(503, "")),
            Ok(response(200, page)),
            Ok(json_response(r#"{"html":"<p>Recovered status</p>"}"#)),
        ]);
        let result = fetch_ai_url(
            &transport,
            &public_resolver(),
            None,
            "https://fixupx.com/status/456",
            false,
        );
        assert!(matches!(
            result,
            Ok(AiFetchOutcome::Tweet(tweet))
                if tweet.url == "https://x.com/example_user/status/456"
                    && tweet.text == "Recovered status"
        ));
    }

    #[test]
    fn resolves_id_only_frontend_urls_from_og_metadata_and_reports_oembed_failure() {
        let page = r#"<html><head><meta content='https://x.com/example_user/status/456' property='og:url'></head><body>preview</body></html>"#;
        let transport = Transport {
            responses: RefCell::new(vec![
                Ok(response(503, "")),
                Ok(response(200, page)),
                Ok(WebFetchResponse {
                    status_code: 503,
                    content_type: "application/json".to_owned(),
                    location: None,
                    body: Vec::new(),
                    truncated: false,
                }),
            ]),
            urls: RefCell::new(Vec::new()),
        };
        assert_eq!(
            fetch_ai_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
                None,
                "https://fixupx.com/status/456",
                false,
            ),
            Ok(AiFetchOutcome::TweetError {
                url: "https://x.com/example_user/status/456".to_owned(),
            })
        );
        assert_eq!(transport.urls.borrow().len(), 3);
    }

    #[test]
    fn embedded_twitter_text_on_an_unrelated_host_remains_a_regular_page() {
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(
                200,
                "<html><body>read fixupx.com/status/123 here</body></html>",
            ))]),
            urls: RefCell::new(Vec::new()),
        };
        let result = fetch_ai_url(
            &transport,
            &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
            None,
            "https://example.com/read/fixupx.com/status/123",
            false,
        );
        assert!(matches!(result, Ok(AiFetchOutcome::Page(_))));
        assert_eq!(transport.urls.borrow().len(), 1);
    }

    #[test]
    fn redirect_and_http_failures_preserve_the_effective_url() -> TestResult {
        let public = Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]);
        let missing_location = Transport {
            responses: RefCell::new(vec![Ok(response(302, ""))]),
            urls: RefCell::new(Vec::new()),
        };
        let error = fetch_public_url(&missing_location, &public, "https://example.com/synthetic")
            .err()
            .ok_or("unexpected missing value")?;
        assert_eq!(error.url(), "https://example.com/synthetic");
        assert!(error.to_string().contains("no se pudo"));

        let mut redirects = Vec::new();
        for _ in 0..=FETCH_MAX_REDIRECTS {
            let mut redirect = response(307, "");
            redirect.location = Some("/synthetic".to_owned());
            redirects.push(Ok(redirect));
        }
        let transport = Transport {
            responses: RefCell::new(redirects),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(&transport, &public, "https://example.com/synthetic"),
            Err(PublicFetchError::Request { detail, .. }) if detail == "too many redirects"
        ));

        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(503, "synthetic unavailable"))]),
            urls: RefCell::new(Vec::new()),
        };
        assert!(matches!(
            fetch_public_url(&transport, &public, "https://example.com/synthetic"),
            Err(PublicFetchError::Request { detail, .. }) if detail == "HTTP 503"
        ));

        let blocked = PublicFetchError::Blocked {
            url: "http://localhost/synthetic".to_owned(),
        };
        assert_eq!(blocked.url(), "http://localhost/synthetic");
        assert_eq!(blocked.public_message(Locale::Es), "URL no permitida");
        assert_eq!(blocked.public_message(Locale::En), "URL is not allowed");
        Ok(())
    }

    #[test]
    fn html_parser_handles_comments_attributes_entities_and_incomplete_markup() {
        let attributes =
            parse_attributes("disabled data-name=synthetic quoted='two words' empty= trailing/");
        assert!(attributes.contains(&("disabled".to_owned(), String::new())));
        assert!(attributes.contains(&("data-name".to_owned(), "synthetic".to_owned())));
        assert!(attributes.contains(&("quoted".to_owned(), "two words".to_owned())));
        assert_eq!(
            parse_attributes("src=\"unclosed"),
            [("src".to_owned(), "unclosed".to_owned())]
        );
        let page = parse_html("<iframe src=\"abc>visible");
        assert_eq!(
            (page.frames, page.text),
            (vec!["abc".to_owned()], "visible".to_owned())
        );

        let html = concat!(
            "<!-- synthetic comment -->",
            "<title>First</title><svg><title>Icon tooltip</title></svg><title>Second</title>",
            "<p>A &lt; B &gt; C &quot;quoted&quot; &apos;single&apos; ",
            "&#65; &#x42; &#X43; &unknown;</p>",
            "<script>ignored</script><style>ignored</style><noscript>ignored</noscript>",
            "<div>tail"
        );
        let (title, text) = extract_text_from_html(html);
        assert_eq!(title.as_deref(), Some("First"));
        assert!(!text.contains("Icon") && !text.contains("Second"));
        assert!(text.contains("A < B > C \"quoted\" 'single' A B C &unknown;"));
        assert!(text.contains("tail"));

        assert_eq!(extract_first_element_text("<p synthetic", "p"), "");
        assert_eq!(extract_first_element_text("<p>synthetic", "p"), "");
        assert_eq!(extract_tweet_date("<span>synthetic"), "");
        assert_eq!(decode_entity("synthetic"), None);
        assert_eq!(decode_entity("#x110000"), None);
        assert_eq!(normalize_http_url(""), None);
    }

    #[test]
    fn reqwest_failures_are_classified_by_cause() {
        use crate::web_fetch::reqwest_error_fixtures as fixtures;
        assert_eq!(
            fixtures::timeout().map(classify_error),
            Some(WebFetchTransportError::Timeout)
        );
        assert_eq!(
            fixtures::connection().map(classify_error),
            Some(WebFetchTransportError::Connection)
        );
        assert!(matches!(
            fixtures::request().map(classify_error),
            Some(WebFetchTransportError::Other(detail)) if detail.contains("builder error")
        ));
    }

    #[test]
    fn public_literal_ips_are_fetched_without_dns_and_unrelated_meta_tags_are_skipped() -> TestResult
    {
        let transport = Transport {
            responses: RefCell::new(vec![Ok(response(
                200,
                concat!(
                    "<html><head><meta name=\"description\" content=\"ignored\">",
                    "<meta property=\"og:url\" content=\"/canonical\"></head>",
                    "<body>synthetic</body></html>"
                ),
            ))]),
            urls: RefCell::new(Vec::new()),
        };
        let page = fetch_public_url(
            &transport,
            &Resolver(Vec::new()),
            "http://93.184.216.34/page",
        );
        let page = page?;
        assert_eq!(
            page.canonical_url.as_deref(),
            Some("http://93.184.216.34/canonical")
        );
        assert_eq!(page.content, "synthetic");
        assert_eq!(*transport.urls.borrow(), ["http://93.184.216.34/page"]);
        assert!(is_public_http_url(
            "http://93.184.216.34/",
            &Resolver(Vec::new())
        ));
        assert!(!is_public_http_url(
            "http://10.0.0.1/",
            &Resolver(Vec::new())
        ));
        Ok(())
    }

    #[test]
    fn direct_tweets_whose_oembed_fails_report_the_canonical_url() {
        let transport = Transport {
            responses: RefCell::new(vec![
                Ok(response(404, "gone")),
                Ok(response(404, "missing")),
            ]),
            urls: RefCell::new(Vec::new()),
        };
        assert_eq!(
            fetch_ai_url(
                &transport,
                &Resolver(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))]),
                None,
                "https://twitter.com/example_user/status/789?s=20",
                false,
            ),
            Ok(AiFetchOutcome::TweetError {
                url: "https://x.com/example_user/status/789".to_owned(),
            })
        );
        assert!(transport.urls.borrow()[1].starts_with("https://publish.twitter.com/oembed?"));
        assert_eq!(
            extract_first_element_text("<div>no paragraph</div>", "p"),
            ""
        );
    }

    #[test]
    fn ipv6_addresses_with_an_ipv4_inside_follow_the_ipv4_policy() -> TestResult {
        assert!(!is_public_ip(IpAddr::V6(
            Ipv4Addr::new(10, 0, 0, 1).to_ipv6_mapped()
        )));
        assert!(is_public_ip(IpAddr::V6(
            Ipv4Addr::new(93, 184, 216, 34).to_ipv6_mapped()
        )));
        let cases = [
            ("64:ff9b::a00:1", false),
            ("64:ff9b::7f00:1", false),
            ("64:ff9b::5db8:d822", true),
            ("64:ff9b:1::5db8:d822", false),
            ("2002:a9fe:a9fe::1", false),
            ("2002:5db8:d822::1", true),
        ];
        for (address, public) in cases {
            assert_eq!(
                is_public_ip(IpAddr::V6(address.parse()?)),
                public,
                "{address}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_clients_connect_only_to_public_addresses() -> TestResult {
        // A name that resolves to a private address passes no check of its
        // own here, so only the clients' resolver can stop the request.
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let url = format!("http://localhost:{}/", listener.local_addr()?.port());
        let transports = [
            ReqwestWebFetchTransport::new()?,
            ReqwestWebFetchTransport::for_media()?,
            ReqwestWebFetchTransport::with_timeout(Duration::from_secs(5))?,
        ];
        for transport in transports {
            assert!(transport.get(&url).is_err());
        }
        assert!(
            listener
                .accept()
                .is_err_and(|error| error.kind() == std::io::ErrorKind::WouldBlock)
        );
        Ok(())
    }

    #[test]
    fn system_resolver_and_truncated_bodies_surface_errors() -> TestResult {
        assert!(SystemHostResolver.addresses("", 443).is_err());
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let server = thread::spawn(move || -> TestResult {
            let (mut stream, _) = listener.accept()?;
            let mut request = [0_u8; 4_096];
            let _ = stream.read(&mut request)?;
            let truncated = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 100\r\nConnection: close\r\n\r\n<html>";
            stream.write_all(truncated)?;
            Ok(())
        });
        let transport = ReqwestWebFetchTransport::new()?;
        assert!(matches!(
            transport.get(&format!("http://{address}/partial")),
            Err(WebFetchTransportError::Other(detail)) if !detail.is_empty()
        ));
        assert!(matches!(server.join(), Ok(Ok(()))));
        Ok(())
    }

    #[test]
    fn tweet_urls_with_invalid_usernames_or_ids_are_regular_pages() {
        assert_eq!(
            canonical_tweet_url("https://x.com/bad-name/status/123"),
            None
        );
        assert_eq!(canonical_tweet_url("https://x.com/user/status/12a"), None);
        assert_eq!(canonical_tweet_url("https://x.com/user/likes"), None);
        assert_eq!(
            canonical_tweet_url("https://twitter.com/good_name/status/123?s=20"),
            Some("https://x.com/good_name/status/123".to_owned())
        );
    }
}

/// Real `reqwest` errors for exercising adapter error classification without
/// external network access.
#[cfg(test)]
pub(crate) mod reqwest_error_fixtures {
    use std::net::TcpListener;
    use std::time::Duration;

    use reqwest::blocking::Client;

    fn client(timeout: Duration) -> Option<Client> {
        Client::builder().no_proxy().timeout(timeout).build().ok()
    }

    /// A request to a listener that accepts the TCP handshake but never answers.
    pub(crate) fn timeout() -> Option<reqwest::Error> {
        let listener = TcpListener::bind("127.0.0.1:0").ok()?;
        let address = listener.local_addr().ok()?;
        let error = client(Duration::from_millis(100))?
            .get(format!("http://{address}/silent"))
            .send()
            .err();
        drop(listener);
        error
    }

    /// A request to a local port with no listener.
    pub(crate) fn connection() -> Option<reqwest::Error> {
        let listener = TcpListener::bind("127.0.0.1:0").ok()?;
        let address = listener.local_addr().ok()?;
        drop(listener);
        client(Duration::from_secs(5))?
            .get(format!("http://{address}/closed"))
            .send()
            .err()
    }

    /// A request that fails while building because the URL is invalid.
    pub(crate) fn request() -> Option<reqwest::Error> {
        client(Duration::from_secs(5))?.get("https://").send().err()
    }
}
